"""Locating and fetching local inference models.

Shared by the transcriber and the LLM engine — both pull pre-converted
OpenVINO models from the same cache. The only network traffic the
application ever makes lives here, and ``offline`` turns it off.
"""

from __future__ import annotations

import logging
import os
from functools import cache
from pathlib import Path

log = logging.getLogger(__name__)


@cache
def ensure_tls_trust() -> None:
    """Make HTTPS model downloads trust the OS certificate store so a
    corporate TLS-interception proxy doesn't fail first-run fetches. A no-op
    when already applied or when truststore isn't available."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception as error:
        log.warning("could not enable OS certificate trust: %s", error)


def _openvino_model_dir(source: str) -> Path:
    return (
        Path(os.environ["LOCALAPPDATA"])
        / "oat-notes"
        / "models"
        / source.replace("/", "--")
    )


_COMPLETE_MARKER = ".download-complete"
_LOAD_FAILED_MARKER = ".load-failed"


def _is_complete(target: Path) -> bool:
    """A finished download is marked. Installs that predate the marker count
    as finished when nothing is half fetched, the model graph is there, and every
    graph has its weights."""
    if not (target / "config.json").exists():
        return False
    if (target / _COMPLETE_MARKER).exists():
        return True
    if any((target / ".cache").rglob("*.incomplete")):
        return False
    return _has_every_graph(target)


def _has_every_graph(target: Path) -> bool:
    graphs = {path.stem for path in target.glob("*.xml")}
    has_network = "openvino_model" in graphs or {
        "openvino_encoder_model",
        "openvino_decoder_model",
    } <= graphs
    has_tokenizers = {"openvino_tokenizer", "openvino_detokenizer"} <= graphs
    return has_network and has_tokenizers and all(
        (target / f"{graph}.bin").is_file() and (target / f"{graph}.bin").stat().st_size
        for graph in graphs
    )


def openvino_model_cached(source: str) -> bool:
    """True if the model is a local dir or already downloaded — i.e. loading
    it will not hit the network."""
    if Path(source).is_dir():
        return True
    target = _openvino_model_dir(source)
    return _is_complete(target) and not (target / _LOAD_FAILED_MARKER).exists()


def resolve_openvino_model(source: str, offline: bool) -> str:
    """Local directory or HF repo id; repos land as plain files under
    %LOCALAPPDATA% because the HF cache's symlinks need Developer Mode."""
    if Path(source).is_dir():
        return source
    target = _openvino_model_dir(source)
    if _is_complete(target) and (
        offline or not (target / _LOAD_FAILED_MARKER).exists()
    ):
        return str(target)
    if offline:
        state = "incomplete" if target.exists() else "not cached locally"
        raise RuntimeError(
            f"model {source!r} is {state} and --offline forbids downloading it"
        )
    log.info("downloading %s", source)
    ensure_tls_trust()
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(source, local_dir=target)
    # huggingface_hub returns an existing folder untouched when the Hub is
    # unreachable, and never removes the .incomplete files of a killed download.
    if not (target / "config.json").exists() or not _has_every_graph(target):
        raise RuntimeError(f"model {source!r} did not finish downloading")
    (target / _LOAD_FAILED_MARKER).unlink(missing_ok=True)
    (target / _COMPLETE_MARKER).touch()
    return downloaded


def _fetch_again_next_start(model_dir: str) -> None:
    """A model that will not load may be missing files no check knows of. Only
    downloads of ours are marked; a user's own folder is left alone."""
    target = Path(model_dir)
    if target.parent != _openvino_model_dir("any").parent:
        return
    try:
        (target / _LOAD_FAILED_MARKER).touch()
    except OSError as error:
        log.warning("could not mark the model for download: %s", type(error).__name__)


def load_on_device_or_fall_back(
    build, device: str, what: str, model_dir: str | None = None
):
    """Build a pipeline on ``device``, dropping to CPU if it refuses.

    An NPU or GPU can reject a model for reasons that only surface at load
    time — an unsupported op, a driver that is too old, another process
    already holding the device. CPU always works, so a refusal costs speed
    rather than the feature. Returns the pipeline and the device that took it.
    When CPU refuses too, a downloaded ``model_dir`` is fetched again on the
    next online start.
    """
    try:
        return build(device), device
    except Exception as error:
        if device != "CPU":
            log.warning(
                "%s rejected the %s (%s); falling back to CPU", device, what, error
            )
            try:
                return build("CPU"), "CPU"
            except Exception:
                if model_dir is not None:
                    _fetch_again_next_start(model_dir)
                raise
        if model_dir is not None:
            _fetch_again_next_start(model_dir)
        raise


def openvino_cache_dir() -> Path:
    """Where OpenVINO drops compiled device blobs. Keeping these means an NPU
    load is seconds rather than minutes on every launch."""
    return Path(os.environ["LOCALAPPDATA"]) / "oat-notes" / "openvino-cache"
