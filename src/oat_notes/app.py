"""Entry point for the installed app: double-click opens the web UI on the NPU.

Unless a flag asks for a console command (``--wav``, ``--list-devices``),
``--ui --backend openvino --ov-device NPU`` is added to what was typed: a
windowless process must never start recording with no page to stop it from.
"""

import atexit
import os
import sys
from datetime import datetime
from pathlib import Path

from .paths import default_transcript_dir, log_dir


def _configure_windowed_logging() -> None:
    """A windowed build has no console: transcript-bearing stdout is discarded
    rather than persisted, while stderr diagnostics go to a dated log file."""
    if sys.stdout is None:
        sys.stdout = Path(os.devnull).open("w", encoding="utf-8")
        atexit.register(sys.stdout.close)
    if sys.stderr is None:
        directory = log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"oat-notes_{datetime.now():%Y-%m-%d}.log"
        sys.stderr = path.open("a", encoding="utf-8", buffering=1)
        atexit.register(sys.stderr.close)


def default_argv(argv: list[str]) -> list[str]:
    """Anything but a console command means 'run the app'. An explicit ``--ui``
    is left exactly as typed, and a default never overrides a given flag."""
    from .cli import build_parser

    parser = build_parser()
    parser.set_defaults(out_dir=None)
    args = parser.parse_args(argv[1:])
    if args.ui or args.list_devices or args.wav:
        return argv
    defaults = ["--ui"]
    if args.backend is None:
        defaults += ["--backend", "openvino"]
    if args.ov_device is None:
        defaults += ["--ov-device", "NPU"]
    if args.out_dir is None:
        defaults += ["--out-dir", str(default_transcript_dir())]
    return [*argv, *defaults]


def run() -> None:
    _configure_windowed_logging()
    sys.argv = default_argv(sys.argv)
    from .cli import main

    main()
