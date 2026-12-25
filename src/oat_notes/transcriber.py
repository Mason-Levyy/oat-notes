"""Transcription backends behind ``create_transcriber``: faster-whisper on
CPU, or OpenVINO GenAI offloading to the Intel NPU/GPU."""

from __future__ import annotations

import logging
import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .config import Config
from .log import error_kind
from .models import (
    ensure_tls_trust,
    load_on_device_or_fall_back,
    openvino_cache_dir,
    resolve_openvino_model,
)
from .repetition import collapse_repeated_runs
from .types import AudioChunk, TranscriptSegment

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptionHints:
    """Text Whisper sees before the audio. ``prompt`` is what was just said,
    so a fragment continues the sentence instead of starting a new one;
    ``hotwords`` are spellings worth biasing towards for every chunk."""

    prompt: str | None = None
    hotwords: str | None = None


NO_HINTS = TranscriptionHints()

_TEMPERATURES = (0.0, 0.2, 0.4)
_TOKENS_PER_SECOND = 12
_MIN_NEW_TOKENS = 16
_MAX_NEW_TOKENS = 224
_GUARD_FAILURE_LIMIT = 3


class Transcriber(ABC):
    """Implementations wrap a single model handle and are called from more
    than one thread — the meeting worker and dictation can overlap — so each
    serializes ``transcribe`` on its own lock."""

    @abstractmethod
    def transcribe(
        self, chunk: AudioChunk, hints: TranscriptionHints = NO_HINTS
    ) -> TranscriptSegment: ...


class FasterWhisperTranscriber(Transcriber):
    def __init__(self, config: Config) -> None:
        from faster_whisper import WhisperModel

        self._config = config
        self._lock = threading.Lock()
        try:
            self._model = WhisperModel(
                config.model_name,
                device="cpu",
                compute_type=config.compute_type,
                local_files_only=True,
            )
        except Exception:
            if config.offline:
                raise RuntimeError(
                    f"model {config.model_name!r} is not cached locally and"
                    " --offline forbids downloading it"
                ) from None
            log.info("downloading %s", config.model_name)
            ensure_tls_trust()
            self._model = WhisperModel(
                config.model_name, device="cpu", compute_type=config.compute_type
            )

    def transcribe(
        self, chunk: AudioChunk, hints: TranscriptionHints = NO_HINTS
    ) -> TranscriptSegment:
        with self._lock:
            segments, _ = self._model.transcribe(
                chunk.samples,
                language=self._config.language,
                beam_size=1,
                condition_on_previous_text=False,
                without_timestamps=True,
                vad_filter=False,
                temperature=list(_TEMPERATURES),
                repetition_penalty=self._config.repetition_penalty,
                compression_ratio_threshold=self._config.compression_ratio_threshold,
                initial_prompt=hints.prompt,
                hotwords=hints.hotwords,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        text = collapse_repeated_runs(text)
        return TranscriptSegment(
            text=text, channel=chunk.channel, start=chunk.start, end=chunk.end
        )


class OpenVinoTranscriber(Transcriber):
    """WhisperPipeline on NPU/GPU using pre-converted int8 models (no torch
    toolchain); a device that rejects the model falls back to CPU."""

    _guard_failures = 0

    def __init__(self, config: Config) -> None:
        try:
            import openvino_genai
        except ImportError as error:
            raise RuntimeError(
                "The openvino backend is an optional extra — install it with:"
                " uv sync --extra openvino"
            ) from error

        model_dir = resolve_openvino_model(config.openvino_model, config.offline)
        self._lock = threading.Lock()
        cache_dir = str(openvino_cache_dir())
        self._pipeline, self.device = load_on_device_or_fall_back(
            lambda device: openvino_genai.WhisperPipeline(
                model_dir, device=device, CACHE_DIR=cache_dir
            ),
            config.openvino_device,
            "transcription model",
            model_dir,
        )

    def transcribe(
        self, chunk: AudioChunk, hints: TranscriptionHints = NO_HINTS
    ) -> TranscriptSegment:
        with self._lock:
            result = self._generate(chunk, _openvino_hint_kwargs(hints, self.device))
        text = collapse_repeated_runs(
            " ".join(piece.strip() for piece in result.texts).strip()
        )
        return TranscriptSegment(
            text=text, channel=chunk.channel, start=chunk.start, end=chunk.end
        )

    def _generate(self, chunk: AudioChunk, hints: dict[str, str]):
        """A device that refuses the cap still has to transcribe. One that
        refuses it every time running is not asked again."""
        refused = False
        if self._guard_failures < _GUARD_FAILURE_LIMIT:
            guards = _openvino_guard_kwargs(chunk.duration)
            try:
                result = self._pipeline.generate(chunk.samples, **guards, **hints)
                self._guard_failures = 0
                return result
            except Exception as error:
                refused = True
                log.warning("decoding with a token cap failed: %s", error_kind(error))
        result = self._pipeline.generate(chunk.samples, **hints)
        if refused:
            self._guard_failures += 1
            if self._guard_failures == _GUARD_FAILURE_LIMIT:
                log.warning("this device refuses the token cap: decodes are no longer capping")
        return result


def _openvino_guard_kwargs(seconds: float) -> dict[str, int]:
    """Bound a runaway decode to the tokens the audio could hold."""
    tokens = _MIN_NEW_TOKENS + math.ceil(seconds * _TOKENS_PER_SECOND)
    return {"max_new_tokens": min(tokens, _MAX_NEW_TOKENS)}


def _openvino_hint_kwargs(
    hints: TranscriptionHints, device: str = "CPU"
) -> dict[str, str]:
    """Pass only set hints on devices that support them.

    OpenVINO's static NPU Whisper pipeline rejects both initial_prompt and
    hotwords. Dictation adds a prompt after its first chunk, so passing it
    there loses every subsequent chunk. CPU/GPU (including a load-time CPU
    fallback) can still use hints; vocabulary replacements also run later.
    """
    if device.upper().split(".", maxsplit=1)[0] == "NPU":
        return {}
    kwargs = {}
    if hints.prompt:
        kwargs["initial_prompt"] = hints.prompt
    if hints.hotwords:
        kwargs["hotwords"] = hints.hotwords
    return kwargs


def create_transcriber(config: Config) -> Transcriber:
    if config.backend == "faster_whisper":
        return FasterWhisperTranscriber(config)
    if config.backend == "openvino":
        return OpenVinoTranscriber(config)
    raise ValueError(f"Unknown transcription backend: {config.backend!r}")
