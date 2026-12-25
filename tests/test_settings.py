import json

import pytest

from oat_notes.settings import (
    WHISPER_MODELS,
    AppSettings,
    SettingsStore,
    normalize_modifiers,
)


def test_default_settings_use_ctrl_alt():
    settings = AppSettings()
    assert settings.hotkey_modifiers == ("ctrl", "alt")
    assert settings.hotkey_label == "Ctrl+Alt+1–9"


def test_modifiers_are_deduplicated_and_canonically_ordered():
    assert normalize_modifiers(["SHIFT", "ctrl", "shift"]) == ("ctrl", "shift")


@pytest.mark.parametrize(
    "value",
    [[], ["ctrl", "hyper"], "ctrl", [1]],
)
def test_invalid_modifiers_are_rejected(value):
    with pytest.raises(ValueError):
        normalize_modifiers(value)


def test_settings_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    settings = AppSettings(("alt", "shift"))

    store.save(settings)

    assert store.load() == settings
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["hotkey_modifiers"] == ["alt", "shift"]


def test_missing_or_corrupt_settings_use_defaults(tmp_path):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    assert store.load() == AppSettings()

    path.write_text("not json", encoding="utf-8")
    assert store.load() == AppSettings()


def test_dictation_defaults():
    settings = AppSettings()
    assert settings.dictation_modifiers == ("ctrl", "win")
    assert settings.dictation_label == "Ctrl+Win"
    assert settings.dictation_email_label == "Ctrl+Shift+Win"
    assert settings.dictation_replay_label == "Ctrl+Alt+Z"


def test_every_default_survives_a_round_trip(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    store.save(AppSettings())
    assert store.load() == AppSettings()


def test_full_dictation_round_trip(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    settings = AppSettings(
        dictation_modifiers=("alt", "win"),
        dictation_email_modifiers=(),
        dictation_replay_modifiers=("alt", "shift"),
        dictation_tap_ms=250,
        dictation_restore_clipboard=False,
        dictation_spoken_punctuation=True,
        dictation_vocabulary=(("ada", "Ada"), ("oat notes", "Oat Notes")),
        overlay_enabled=False,
    )
    store.save(settings)
    assert store.load() == settings


def test_merge_leaves_untouched_fields_alone():
    settings = AppSettings(
        hotkey_modifiers=("alt", "shift"), dictation_spoken_punctuation=True
    )
    merged = settings.merged({"dictation_tap_ms": 250})
    assert merged.dictation_tap_ms == 250
    assert merged.hotkey_modifiers == ("alt", "shift")
    assert merged.dictation_spoken_punctuation is True


def test_merge_validates_the_result():
    with pytest.raises(ValueError):
        AppSettings().merged({"dictation_tap_ms": 99999})


def test_merge_rejects_a_non_object():
    with pytest.raises(ValueError):
        AppSettings().merged(["nope"])


def test_colliding_chords_are_rejected():
    with pytest.raises(ValueError, match="choose different modifiers"):
        AppSettings.from_dict(
            {"hotkey_modifiers": ["ctrl", "win"], "dictation_modifiers": ["ctrl", "win"]}
        )


def test_dictation_and_email_chords_may_not_collide():
    with pytest.raises(ValueError, match="choose different modifiers"):
        AppSettings.from_dict(
            {
                "dictation_modifiers": ["ctrl", "win"],
                "dictation_email_modifiers": ["win", "ctrl"],
            }
        )


def test_an_empty_email_chord_disables_it():
    settings = AppSettings.from_dict({"dictation_email_modifiers": []})
    assert settings.dictation_email_modifiers == ()
    assert settings.dictation_email_label == "off"


@pytest.mark.parametrize(
    "payload",
    [
        {"dictation_tap_ms": 5},
        {"dictation_tap_ms": 99999},
        {"dictation_tap_ms": "fast"},
        {"dictation_tap_ms": True},
        {"dictation_enabled": "yes"},
        {"dictation_spoken_punctuation": "sure"},
        {"dictation_vocabulary": "ada=Ada"},
        {"dictation_vocabulary": [["only-one-item"]]},
        {"dictation_vocabulary": [[1, 2]]},
    ],
)
def test_invalid_dictation_settings_are_rejected(payload):
    with pytest.raises(ValueError):
        AppSettings.from_dict(payload)


def test_vocabulary_accepts_the_ui_shape_and_drops_blanks():
    settings = AppSettings.from_dict(
        {"dictation_vocabulary": [["ada", "Ada"], ["  ", "ignored"], ["x", " y "]]}
    )
    assert settings.dictation_vocabulary == (("ada", "Ada"), ("x", "y"))


def test_vocabulary_accepts_objects():
    settings = AppSettings.from_dict(
        {"dictation_vocabulary": [{"heard": "ada", "written": "Ada"}]}
    )
    assert settings.dictation_vocabulary == (("ada", "Ada"),)


def test_unknown_keys_are_ignored():
    settings = AppSettings.from_dict(AppSettings().to_dict())
    assert settings == AppSettings()


def test_a_letter_chord_may_share_modifiers_with_a_digit_chord():
    settings = AppSettings.from_dict(
        {
            "hotkey_modifiers": ["ctrl", "alt"],
            "dictation_replay_modifiers": ["ctrl", "alt"],
        }
    )
    assert settings.dictation_replay_label == "Ctrl+Alt+Z"


def test_two_modifier_only_chords_still_collide():
    with pytest.raises(ValueError, match="choose different modifiers"):
        AppSettings.from_dict(
            {
                "dictation_modifiers": ["ctrl", "win"],
                "dictation_email_modifiers": ["ctrl", "win"],
            }
        )


def test_a_letter_chord_may_not_shadow_a_modifier_only_chord():
    with pytest.raises(ValueError, match="choose different modifiers"):
        AppSettings.from_dict(
            {
                "dictation_modifiers": ["ctrl", "alt"],
                "hotkey_modifiers": ["ctrl", "shift"],
                "dictation_replay_modifiers": ["ctrl", "alt"],
            }
        )


def test_an_empty_replay_chord_disables_it():
    settings = AppSettings.from_dict({"dictation_replay_modifiers": []})
    assert settings.dictation_replay_modifiers == ()
    assert settings.dictation_replay_label == "off"


def test_whisper_model_defaults_to_small_en_and_round_trips():
    assert AppSettings().whisper_model == "small.en"
    settings = AppSettings.from_dict({"whisper_model": "medium.en"})
    assert settings.whisper_model == "medium.en"
    assert AppSettings.from_dict(settings.to_dict()) == settings


def test_the_model_list_travels_to_the_browser_fastest_first():
    names = [entry["name"] for entry in AppSettings().to_dict()["whisper_models"]]
    assert names == list(WHISPER_MODELS)
    assert names[0] == "distil-small.en"


def test_an_unknown_whisper_model_is_refused():
    with pytest.raises(ValueError, match="whisper_model must be one of"):
        AppSettings.from_dict({"whisper_model": "large-v3"})


def test_one_invalid_field_keeps_every_other_setting(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"dictation_tap_ms": 99999, "dictation_vocabulary": [["ada", "Ada"]]}),
        encoding="utf-8",
    )
    store = SettingsStore(path)
    loaded = store.load()
    assert loaded.dictation_tap_ms == AppSettings().dictation_tap_ms
    assert loaded.dictation_vocabulary == (("ada", "Ada"),)


def test_a_chord_clash_in_the_file_resets_only_the_chords(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "dictation_modifiers": ["ctrl", "win"],
                "hotkey_modifiers": ["ctrl", "win"],
                "dictation_vocabulary": [["ada", "Ada"]],
            }
        ),
        encoding="utf-8",
    )
    loaded = SettingsStore(path).load()
    assert loaded.hotkey_modifiers == AppSettings().hotkey_modifiers
    assert loaded.dictation_modifiers == AppSettings().dictation_modifiers
    assert loaded.dictation_vocabulary == (("ada", "Ada"),)


def test_a_utf8_byte_order_mark_is_accepted(tmp_path):
    path = tmp_path / "settings.json"
    body = json.dumps({"dictation_vocabulary": [["ada", "Ada"]]}).encode("utf-8")
    path.write_bytes(b"\xef\xbb\xbf" + body)
    assert SettingsStore(path).load().dictation_vocabulary == (("ada", "Ada"),)


def test_a_file_with_a_rejected_field_is_copied_aside(tmp_path):
    path = tmp_path / "settings.json"
    original = json.dumps({"dictation_tap_ms": "fast", "dictation_vocabulary": [["ada", "Ada"]]})
    path.write_text(original, encoding="utf-8")
    SettingsStore(path).load()
    assert (tmp_path / "settings.invalid.json").read_text(encoding="utf-8") == original


def test_an_unreadable_file_is_copied_aside_before_a_save(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"dictation_vocabulary": [["ada", "Ada"]]}), encoding="utf-8")
    store = SettingsStore(path)

    def refuse(self, *args, **kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr(type(path), "read_bytes", refuse)
    assert store.load() == AppSettings()
    monkeypatch.undo()
    assert (tmp_path / "settings.invalid.json").exists()


def test_a_file_that_cannot_be_copied_is_never_overwritten(tmp_path, monkeypatch):
    import shutil

    path = tmp_path / "settings.json"
    original = json.dumps({"dictation_vocabulary": [["ada", "Ada"]]})
    path.write_text(original, encoding="utf-8")
    store = SettingsStore(path)

    def refuse(*args, **kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr(type(path), "read_bytes", refuse)
    monkeypatch.setattr(shutil, "copyfile", refuse)
    loaded = store.load()
    monkeypatch.undo()
    monkeypatch.setattr(shutil, "copyfile", refuse)
    with pytest.raises(OSError):
        store.save(loaded)
    assert path.read_text(encoding="utf-8") == original

    monkeypatch.undo()
    store.save(loaded)
    assert (tmp_path / "settings.invalid.json").read_text(encoding="utf-8") == original
    assert store.load() == loaded


def test_a_chord_clash_keeps_the_chords_that_are_not_part_of_it(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "dictation_modifiers": ["alt", "win"],
                "dictation_email_modifiers": ["alt", "win"],
                "hotkey_modifiers": ["alt", "shift"],
                "dictation_replay_modifiers": ["ctrl", "shift"],
            }
        ),
        encoding="utf-8",
    )
    loaded = SettingsStore(path).load()
    assert loaded.hotkey_modifiers == ("alt", "shift")
    assert loaded.dictation_replay_modifiers == ("ctrl", "shift")
    assert loaded.dictation_modifiers == AppSettings().dictation_modifiers
    assert loaded.dictation_email_modifiers == AppSettings().dictation_email_modifiers


def test_a_save_is_flushed_to_disk_before_it_replaces_the_file(tmp_path, monkeypatch):
    import os

    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = type(path).replace

    def record_fsync(fd):
        events.append("fsync")
        real_fsync(fd)

    def record_replace(self, target):
        events.append("replace")
        return real_replace(self, target)

    monkeypatch.setattr(os, "fsync", record_fsync)
    monkeypatch.setattr(type(path), "replace", record_replace)
    store.save(AppSettings())
    assert events == ["fsync", "replace"]
    assert store.load() == AppSettings()
