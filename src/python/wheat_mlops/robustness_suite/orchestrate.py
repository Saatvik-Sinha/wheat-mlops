"""Run the M1-M3 evaluation steps as separate processes, timing each one.

Every step is a list of commands from ``robustness_suite.yaml``. A step fails at its first
command with a non-zero exit code; the remaining steps still run, so the suite can always
report what worked and what did not.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

SUCCESS, FAILED, SKIPPED = "success", "failed", "skipped"


@dataclass
class StepResult:
    name: str
    status: str  # success | failed | skipped
    seconds: float = 0.0
    returncode: int | None = None
    detail: str = ""  # why it was skipped / which command failed
    log: str | None = None  # path of the combined stdout/stderr log

    def to_dict(self) -> dict:
        return asdict(self)


def render_command(command: list, checkpoint: str | Path) -> list[str]:
    """Fill in ``{checkpoint}`` and run ``python`` with the current interpreter (the venv)."""
    parts = [str(part).replace("{checkpoint}", str(checkpoint)) for part in command]
    if parts and parts[0] == "python":
        parts[0] = sys.executable
    return parts


def select_steps(
    steps: dict, only: Iterable[str] | None = None, skip: Iterable[str] = ()
) -> dict[str, str]:
    """Map each configured step to '' (run it) or the reason it is skipped."""
    unknown = (set(only or ()) | set(skip)) - set(steps)
    if unknown:
        raise ValueError(f"unknown step(s): {', '.join(sorted(unknown))}; known: {list(steps)}")
    selected: dict[str, str] = {}
    for name in steps:
        if only is not None and name not in set(only):
            selected[name] = "not selected (--only)"
        elif name in set(skip):
            selected[name] = "skipped (--skip)"
        else:
            selected[name] = ""
    return selected


def run_steps(
    steps: dict,
    *,
    checkpoint: str | Path,
    log_dir: str | Path,
    only: Iterable[str] | None = None,
    skip: Iterable[str] = (),
    runner: Callable = subprocess.run,
    cwd: str | Path | None = None,
) -> list[StepResult]:
    """Run the selected steps in config order and return one result per configured step."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    results: list[StepResult] = []
    for name, reason in select_steps(steps, only, skip).items():
        spec = steps[name] or {}
        if reason:
            results.append(StepResult(name, SKIPPED, detail=reason))
            continue
        marker = spec.get("skip_if_exists")
        if marker and Path(cwd or ".", marker).exists():
            results.append(StepResult(name, SKIPPED, detail=f"output exists: {marker}"))
            continue
        log_path = log_dir / f"{name}.log"
        start = time.perf_counter()
        result = StepResult(name, SUCCESS, returncode=0, log=str(log_path))
        with log_path.open("w", encoding="utf-8") as log:
            for command in spec.get("commands", []):
                parts = render_command(command, checkpoint)
                log.write(f"$ {' '.join(parts)}\n")
                log.flush()
                try:
                    completed = runner(parts, stdout=log, stderr=subprocess.STDOUT, cwd=cwd)
                    code = completed.returncode
                except OSError as exc:  # e.g. executable not found
                    log.write(f"could not start: {exc}\n")
                    code = 127
                if code != 0:
                    result.status, result.returncode = FAILED, code
                    result.detail = f"exit code {code}: {' '.join(parts[1:4])} ..."
                    break
        result.seconds = round(time.perf_counter() - start, 3)
        results.append(result)
    return results
