"""Command-line entry point. Wiring only: parse args, call runner, map errors to exit codes.

Usage::

    python -m src.cli run --input <bonds.csv> --out outputs [--mode both|evaluate|predict]
                          [--set conformal.levels=[0.5,0.9,0.99] --set model.max_iter=80 ...]
    python -m src.cli generate-sample --out data/sample

``--set KEY=VALUE`` overrides any config value for one run (VALUE is parsed as YAML), so a
changed constraint can be tried live without editing ``config/default.yaml``.

Exit codes: 0 success, 2 invalid input/config (one-line message, no traceback).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.config import AppConfig, load_config
from src.data.schema import DataValidationError


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="config/default.yaml")
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value (YAML-parsed), e.g. conformal.shift_inflation=1.2")
    p = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", parents=[common], help="evaluate and/or price bonds")
    r.add_argument("--input", required=True)
    r.add_argument("--out", default="outputs")
    r.add_argument("--mode", choices=["both", "evaluate", "predict"], default="both")
    g = sub.add_parser("generate-sample", parents=[common], help="write the SYNTHETIC sample dataset")
    g.add_argument("--out", default="data/sample")
    return p


def parse_overrides(items: list[str]) -> dict[str, object]:
    """``["a.b=1", "c=[0.5, 0.9]"]`` -> ``{"a.b": 1, "c": [0.5, 0.9]}`` (values parsed as YAML)."""
    out: dict[str, object] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set expects KEY=VALUE, got '{item}'")
        out[key.strip()] = yaml.safe_load(value)
    return out


def _fail(exc: BaseException) -> int:
    msg = " | ".join(line.strip() for line in str(exc).splitlines() if line.strip())
    print(f"error: {msg}", file=sys.stderr)
    return 2


def _load(args: argparse.Namespace) -> AppConfig:
    return load_config(args.config, parse_overrides(args.set))


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        cfg = _load(args)
    except (ValidationError, KeyError, TypeError, ValueError, yaml.YAMLError, FileNotFoundError) as exc:
        return _fail(exc)
    try:
        if args.cmd == "generate-sample":
            from src.data.sample import write_sample

            path = write_sample(cfg, Path(args.out))
            print(f"wrote SYNTHETIC sample: {path}")
            return 0
        from src.runner import run
        from src.summary import print_summary

        metrics = run(cfg, args.input, args.out, args.mode)
        print_summary(metrics, args.out)
        return 0
    except (DataValidationError, FileNotFoundError) as exc:
        return _fail(exc)


if __name__ == "__main__":
    sys.exit(main())
