import sys
from pathlib import Path

import pytest

import oat_notes.app as app
from oat_notes import cli


def test_windowed_logging_never_persists_stdout_transcripts(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    app._configure_windowed_logging()
    stdout_sink, log_file = sys.stdout, sys.stderr
    print("private captured transcript", file=stdout_sink, flush=True)
    print("sanitized diagnostic", file=log_file, flush=True)

    log_path = next(tmp_path.glob("oat-notes_*.log"))
    logged = log_path.read_text(encoding="utf-8")
    assert "sanitized diagnostic" in logged
    assert "private captured transcript" not in logged
    stdout_sink.close()
    log_file.close()


def test_bare_launch_runs_the_ui_on_the_npu():
    argv = app.default_argv(["oat-notes.exe"])
    assert "--ui" in argv and "--backend" in argv and "openvino" in argv


def test_startup_shortcut_still_gets_the_ui_defaults():
    argv = app.default_argv(["oat-notes.exe", "--background"])
    assert argv[1] == "--background"
    assert "--ui" in argv and "openvino" in argv


def test_launch_flags_combine():
    argv = app.default_argv(["oat-notes.exe", "--background", "--no-overlay"])
    assert "--ui" in argv


def test_explicit_commands_are_left_alone():
    for command in (
        ["--list-devices"],
        ["--list-d"],
        ["--wav", "a.mp3"],
        ["--wav=a.mp3"],
        ["--ui", "--port", "9000"],
    ):
        argv = ["oat-notes.exe", *command]
        assert app.default_argv(argv) == argv


@pytest.mark.parametrize(
    "flags",
    [
        ["--port", "9000"],
        ["--port=9000"],
        ["--out-dir", "notes"],
        ["--out-d=notes"],
        ["--offline"],
        ["--debug"],
        ["--device-index", "5"],
        ["--loopback-index", "10"],
        ["--no-loopback"],
        ["--model", "medium.en"],
        ["--backend", "faster_whisper"],
        ["--ov-device", "GPU"],
        ["--ov-model", "dir"],
        ["--cleanup-model", "dir"],
        ["--llm-device", "GPU"],
        ["--cleanup-device", "GPU"],
        ["--no-cleanup"],
        ["--no-browser"],
        ["--seconds", "30"],
        ["--speakers", "A,B"],
        ["--name", "standup"],
        ["--no-file"],
    ],
)
def test_a_flag_that_is_not_a_console_command_never_drops_the_ui(flags):
    args = cli.build_parser().parse_args(app.default_argv(["oat-notes.exe", *flags])[1:])
    typed = cli.build_parser().parse_args(flags)

    assert args.ui
    for name, value in vars(typed).items():
        if value != cli.build_parser().get_default(name):
            assert getattr(args, name) == value, name


def test_a_given_folder_is_not_overridden_even_when_it_is_the_console_default():
    argv = app.default_argv(["oat-notes.exe", "--out-dir", "transcripts"])
    assert cli.build_parser().parse_args(argv[1:]).out_dir == Path("transcripts")
