"""Command-line entry point: ``gesture-controller`` or ``python -m gesture_controller``."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys

from gesture_controller import __version__
from gesture_controller.actions import ACTIONS
from gesture_controller.config import ConfigError, config_from_dict, load_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gesture-controller",
        description="Control your computer with hand gestures from a webcam (CPU only).",
    )
    p.add_argument("--config", help="TOML file with your settings (see config/default.toml)")
    p.add_argument("--camera", type=int, help="camera index (default 0)")
    p.add_argument("--backend", choices=("rules", "mediapipe"), help="gesture classifier backend")
    p.add_argument("--sensitivity", type=float, help="cursor sensitivity (higher = less hand movement)")
    p.add_argument("--dry-run", action="store_true", help="log actions instead of performing them")
    p.add_argument("--no-overlay", action="store_true", help="run without the preview window")
    p.add_argument("--show-timings", action="store_true", help="show per-stage latency in the overlay")
    p.add_argument("--calibrate", action="store_true", help="record your comfortable hand area and exit")
    p.add_argument("--print-config", action="store_true", help="print the effective configuration and exit")
    p.add_argument("--list-actions", action="store_true", help="list the actions gestures can be bound to")
    p.add_argument("--verbose", "-v", action="store_true", help="log every action")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if (args.verbose or args.dry_run) else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        config = load_config(args.config)
        overrides: dict = {}
        if args.camera is not None:
            overrides.setdefault("camera", {})["index"] = args.camera
        if args.backend:
            overrides.setdefault("classifier", {})["backend"] = args.backend
        if args.sensitivity is not None:
            overrides.setdefault("cursor", {})["sensitivity"] = args.sensitivity
        if args.no_overlay:
            overrides.setdefault("overlay", {})["enabled"] = False
        if args.show_timings:
            overrides.setdefault("overlay", {})["show_timings"] = True
        if overrides:
            config = config_from_dict(overrides, base=config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.list_actions:
        for name, spec in ACTIONS.items():
            print(f"{name:16} {spec.description}")
        return 0
    if args.print_config:
        for section, value in dataclasses.asdict(config).items():
            print(f"{section}: {value}")
        return 0

    from gesture_controller.app import calibrate, run

    if args.calibrate:
        return calibrate(config)
    return run(config, dry_run=args.dry_run)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
