import sys
import types

import pytest

from oat_notes import models
from oat_notes.models import (
    ensure_tls_trust,
    load_on_device_or_fall_back,
    openvino_model_cached,
    resolve_openvino_model,
)


def test_openvino_model_cached_for_a_local_directory(tmp_path):
    assert openvino_model_cached(str(tmp_path)) is True


def test_openvino_model_cached_tracks_the_download_target(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert openvino_model_cached("Org/Some-Model") is False

    write_model(model_target(tmp_path), "openvino_model")
    assert openvino_model_cached("Org/Some-Model") is True


def model_target(local_app_data):
    return local_app_data / "oat-notes" / "models" / "Org--Some-Model"


def write_model(target, *stems):
    target.mkdir(parents=True, exist_ok=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    for stem in (*stems, "openvino_tokenizer", "openvino_detokenizer"):
        (target / f"{stem}.xml").write_text("<net/>", encoding="utf-8")
        (target / f"{stem}.bin").write_bytes(b"weights")


@pytest.mark.parametrize(
    "stems",
    [("openvino_model",), ("openvino_encoder_model", "openvino_decoder_model")],
)
def test_a_complete_download_from_before_the_marker_is_not_fetched_again(
    tmp_path, monkeypatch, stems
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    write_model(model_target(tmp_path), *stems)
    assert resolve_openvino_model("Org/Some-Model", offline=True) == str(
        model_target(tmp_path)
    )


@pytest.mark.parametrize("damage", ["config_only", "no_weights", "half_weights", "no_decoder"])
def test_a_partial_download_is_not_cached(tmp_path, monkeypatch, damage):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    target = model_target(tmp_path)
    if damage == "config_only":
        write_model(target)
    elif damage == "no_weights":
        write_model(target, "openvino_model")
        (target / "openvino_model.bin").unlink()
    elif damage == "half_weights":
        write_model(target, "openvino_model")
        unfinished = target / ".cache" / "huggingface" / "download"
        unfinished.mkdir(parents=True)
        (unfinished / "abc.incomplete").write_bytes(b"half")
    else:
        write_model(target, "openvino_encoder_model")

    assert openvino_model_cached("Org/Some-Model") is False
    with pytest.raises(RuntimeError, match="incomplete"):
        resolve_openvino_model("Org/Some-Model", offline=True)


def test_a_finished_download_is_marked_and_trusted(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    fetched = []

    def snapshot_download(source, local_dir):
        fetched.append(source)
        write_model(local_dir, "openvino_model")
        return str(local_dir)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.setattr(models, "ensure_tls_trust", lambda: None)
    write_model(model_target(tmp_path))

    resolve_openvino_model("Org/Some-Model", offline=False)
    resolve_openvino_model("Org/Some-Model", offline=False)
    assert fetched == ["Org/Some-Model"]
    assert openvino_model_cached("Org/Some-Model") is True


def test_ensure_tls_trust_is_idempotent_and_never_raises():
    ensure_tls_trust()
    ensure_tls_trust()


def test_a_device_that_takes_the_model_is_used_as_is():
    pipeline, device = load_on_device_or_fall_back(
        lambda chosen: f"pipeline-on-{chosen}", "NPU", "test model"
    )
    assert (pipeline, device) == ("pipeline-on-NPU", "NPU")


def test_a_refusing_device_falls_back_to_cpu(caplog):
    attempts = []

    def build(chosen: str) -> str:
        attempts.append(chosen)
        if chosen != "CPU":
            raise RuntimeError("unsupported op")
        return "pipeline-on-CPU"

    pipeline, device = load_on_device_or_fall_back(build, "NPU", "test model")
    assert (pipeline, device) == ("pipeline-on-CPU", "CPU")
    assert attempts == ["NPU", "CPU"]
    assert "NPU rejected the test model" in caplog.text


def test_cpu_refusing_the_model_is_not_survivable():
    def build(_chosen: str) -> str:
        raise RuntimeError("no room")

    with pytest.raises(RuntimeError, match="no room"):
        load_on_device_or_fall_back(build, "CPU", "test model")


def fake_hub(monkeypatch, fetch):
    def snapshot_download(source, local_dir):
        fetch(local_dir)
        return str(local_dir)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.setattr(models, "ensure_tls_trust", lambda: None)


def leave_a_killed_download(target):
    unfinished = target / ".cache" / "huggingface" / "download"
    unfinished.mkdir(parents=True)
    (unfinished / "abc.etag.1234.incomplete").write_bytes(b"half")


def test_a_partial_folder_returned_by_an_unreachable_hub_is_not_marked(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    target = model_target(tmp_path)
    write_model(target)
    (target / "openvino_encoder_model.xml").write_text("<net/>", encoding="utf-8")
    leave_a_killed_download(target)
    fake_hub(monkeypatch, lambda local_dir: None)

    with pytest.raises(RuntimeError, match="did not finish"):
        resolve_openvino_model("Org/Some-Model", offline=False)
    assert openvino_model_cached("Org/Some-Model") is False


def test_the_leftovers_of_a_killed_download_do_not_condemn_a_finished_one(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    target = model_target(tmp_path)
    write_model(target)
    leave_a_killed_download(target)
    fake_hub(monkeypatch, lambda local_dir: write_model(local_dir, "openvino_model"))

    assert resolve_openvino_model("Org/Some-Model", offline=False) == str(target)
    assert openvino_model_cached("Org/Some-Model") is True


@pytest.mark.parametrize("missing", ["openvino_tokenizer", "openvino_detokenizer"])
def test_a_download_cut_off_before_the_tokenizer_is_not_marked_complete(
    tmp_path, monkeypatch, missing
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    target = model_target(tmp_path)
    write_model(target, "openvino_model")
    (target / f"{missing}.xml").unlink()
    (target / f"{missing}.bin").unlink()
    fake_hub(monkeypatch, lambda local_dir: None)

    with pytest.raises(RuntimeError, match="did not finish"):
        resolve_openvino_model("Org/Some-Model", offline=False)
    assert openvino_model_cached("Org/Some-Model") is False


def refuse(_device):
    raise RuntimeError("missing file")


def test_a_model_that_will_not_load_is_fetched_again_next_start(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    target = model_target(tmp_path)
    write_model(target, "openvino_model")
    fetched = []
    fake_hub(monkeypatch, fetched.append)
    model_dir = resolve_openvino_model("Org/Some-Model", offline=False)

    with pytest.raises(RuntimeError, match="missing file"):
        load_on_device_or_fall_back(refuse, "NPU", "test model", model_dir)

    assert openvino_model_cached("Org/Some-Model") is False
    assert resolve_openvino_model("Org/Some-Model", offline=True) == model_dir
    assert fetched == []
    resolve_openvino_model("Org/Some-Model", offline=False)
    resolve_openvino_model("Org/Some-Model", offline=False)
    assert fetched == [target]
    assert openvino_model_cached("Org/Some-Model") is True


def test_a_users_own_model_folder_is_left_alone_when_it_will_not_load(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "app"))
    own = tmp_path / "own"
    write_model(own, "openvino_model")
    before = sorted(own.iterdir())

    with pytest.raises(RuntimeError):
        load_on_device_or_fall_back(refuse, "CPU", "test model", str(own))
    assert sorted(own.iterdir()) == before
