"""CLI for M4 automated robustness testing.

    python -m wheat_mlops.robustness_suite run              run M1-M3, aggregate, gate, report
    python -m wheat_mlops.robustness_suite run --only stability --skip-mlflow
    python -m wheat_mlops.robustness_suite report           rebuild from outputs already on disk
    python -m wheat_mlops.robustness_suite demo             full chain on synthetic data (CI)

Exit codes: 0 ok, 1 the run failed (a step or the aggregation crashed),
            2 the deployment gate said FAIL (only with --fail-on fail|warn), 3 gate said WARN
            (only with --fail-on warn).
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from wheat_mlops.robustness_suite import synthetic
from wheat_mlops.robustness_suite.suite import load_config, run_suite


def exit_code(summary: dict, fail_on: str) -> int:
    if summary["status"] != "success":
        return 1
    if fail_on in ("fail", "warn") and summary["verdict"] == "FAIL":
        return 2
    if fail_on == "warn" and summary["verdict"] == "WARN":
        return 3
    return 0


def print_summary(summary: dict) -> None:
    print(
        f"\nRobustness run {summary['run_id']}: status {summary['status']}, "
        f"verdict {summary['verdict']} ({summary['duration_seconds']:.1f} s)"
    )
    for step in summary["steps"]:
        print(f"  step  {step['name']:<14} {step['status']:<8} {step['seconds']:>8.1f} s")
    for check in summary["checks"]:
        print(f"  check {check['name']:<22} {check['status']}")
    if summary.get("error"):
        print(f"  error: {summary['error']}")
    print(f"  report: {Path(summary['run_dir']) / 'robustness_report.html'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "report", "demo"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", default="robustness_suite.yaml")
        cmd.add_argument("--skip-mlflow", action="store_true", help="do not log to MLflow")
        cmd.add_argument(
            "--fail-on",
            choices=["never", "fail", "warn"],
            default="never",
            help="non-zero exit when the gate verdict is FAIL (or WARN); use in CI",
        )
        cmd.add_argument("--out-dir", help="override out_dir from the config")
        if name == "run":
            cmd.add_argument("--only", nargs="+", help="run only these steps")
            cmd.add_argument("--skip", nargs="+", default=[], help="do not run these steps")
            cmd.add_argument("--checkpoint", help="model under test (default: from config)")
        if name == "demo":
            cmd.add_argument("--quality", choices=["good", "poor"], default="good")
    args = parser.parse_args(argv)

    config = copy.deepcopy(load_config(args.config))
    if args.out_dir:
        config["out_dir"] = args.out_dir
    kwargs: dict = {"log_mlflow": not args.skip_mlflow}
    if args.command == "run":
        kwargs.update(only=args.only, skip=args.skip, checkpoint=args.checkpoint)
    elif args.command == "report":
        kwargs["reuse_outputs"] = True
    else:  # demo: synthetic M1-M3 outputs, nothing is run
        out_dir = Path(config.get("out_dir", "data/robustness_suite"))
        config["inputs"] = synthetic.write_inputs(out_dir / "synthetic_inputs", args.quality)
        kwargs["reuse_outputs"] = True

    summary = run_suite(config, **kwargs)
    print_summary(summary)
    return exit_code(summary, args.fail_on)


if __name__ == "__main__":
    sys.exit(main())
