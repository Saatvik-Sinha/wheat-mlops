"""Deployment gate: compare robustness scores with the thresholds in robustness_suite.yaml.

Each check is pass, fail or missing (its metric could not be computed). The verdict is
    FAIL  a check with level "fail" failed (or is missing and missing_level is "fail")
    WARN  a check with level "warn" failed, or a check is missing and missing_level is "warn"
    PASS  otherwise
"""

from __future__ import annotations

import operator
from dataclasses import asdict, dataclass

OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt}
VERDICT_CODES = {"PASS": 0, "WARN": 1, "FAIL": 2}
PASS, FAIL, MISSING = "pass", "fail", "missing"


@dataclass
class CheckResult:
    name: str
    metric: str
    op: str
    threshold: float
    level: str  # fail | warn
    status: str  # pass | fail | missing
    value: float | None = None
    why: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def run_checks(scores: dict, checks: list[dict]) -> list[CheckResult]:
    results = []
    for check in checks:
        op = check["op"]
        if op not in OPS:
            raise ValueError(f"check {check['name']}: unknown operator {op!r}")
        level = check.get("level", "fail")
        if level not in ("fail", "warn"):
            raise ValueError(f"check {check['name']}: level must be 'fail' or 'warn'")
        value = scores.get(check["metric"])
        if value is None:
            status = MISSING
        else:
            status = PASS if OPS[op](float(value), float(check["threshold"])) else FAIL
        results.append(
            CheckResult(
                name=check["name"],
                metric=check["metric"],
                op=op,
                threshold=float(check["threshold"]),
                level=level,
                status=status,
                value=None if value is None else float(value),
                why=check.get("why", ""),
            )
        )
    return results


def verdict(results: list[CheckResult], missing_level: str = "warn") -> str:
    def effective_level(result: CheckResult) -> str | None:
        if result.status == FAIL:
            return result.level
        if result.status == MISSING:
            return missing_level
        return None

    levels = {effective_level(r) for r in results}
    if "fail" in levels:
        return "FAIL"
    if "warn" in levels:
        return "WARN"
    return "PASS"


def evaluate_gate(scores: dict, gate_config: dict) -> tuple[str, list[CheckResult]]:
    results = run_checks(scores, gate_config.get("checks", []))
    return verdict(results, gate_config.get("missing_level", "warn")), results
