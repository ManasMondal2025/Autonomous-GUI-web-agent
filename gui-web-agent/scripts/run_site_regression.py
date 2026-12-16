#!/usr/bin/env python3
"""Run repeatable GUI-agent scenarios against local or real target sites.

The suite is data-only JSON, so the same scenarios can run on a Mac with a
small shared model and on a GPU server with split planner/grounder models.
Each case gets isolated outcome, stdout, stderr, and trajectory locations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _slug(value: str) -> str:
    cleaned = "".join(c.lower() if c.isalnum() else "-" for c in value)
    return "-".join(part for part in cleaned.split("-") if part)[:80] or "case"


def _match_expectation(outcome: Dict[str, Any], expect: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    if "success" in expect and bool(outcome.get("success")) != bool(expect["success"]):
        failures.append(
            f"success expected {expect['success']!r}, got {outcome.get('success')!r}")
    if "termination" in expect and outcome.get("termination") != expect["termination"]:
        failures.append(
            f"termination expected {expect['termination']!r}, got "
            f"{outcome.get('termination')!r}")
    serialized = json.dumps(outcome, default=str).lower()
    for text in expect.get("outcome_contains", []):
        if str(text).lower() not in serialized:
            failures.append(f"outcome does not contain {text!r}")
    return failures


def run_suite(suite_path: Path, output_dir: Path, timeout: float,
              python: str, stop_on_failure: bool = False) -> Dict[str, Any]:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    if not isinstance(suite, dict) or not isinstance(suite.get("scenarios"), list):
        raise ValueError("suite must be an object with a scenarios array")
    common_args = [str(v) for v in suite.get("common_args", [])]
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    started = datetime.now(timezone.utc).isoformat()

    for index, scenario in enumerate(suite["scenarios"], 1):
        if not isinstance(scenario, dict):
            raise ValueError(f"scenario {index} must be an object")
        name = str(scenario.get("name") or f"scenario-{index}")
        task = str(scenario.get("task") or "").strip()
        url = str(scenario.get("url") or "").strip()
        if not task or not url:
            raise ValueError(f"scenario {name!r} requires task and url")
        case_dir = output_dir / f"{index:03d}-{_slug(name)}"
        case_dir.mkdir(parents=True, exist_ok=True)
        result_path = case_dir / "outcome.json"
        cmd = [
            python, str(PROJECT_ROOT / "scripts" / "run_agent.py"),
            "--task", task, "--url", url,
            "--result-json", str(result_path),
            "--trajectory-dir", str(case_dir / "trajectories"),
            *common_args, *[str(v) for v in scenario.get("args", [])],
        ]
        command_path = case_dir / "command.json"
        command_path.write_text(json.dumps(cmd, indent=2) + "\n",
                                encoding="utf-8")
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd, cwd=PROJECT_ROOT, capture_output=True, text=True,
                timeout=float(scenario.get("timeout", timeout)), check=False)
            returncode = proc.returncode
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = None
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
        duration = round(time.monotonic() - t0, 3)
        (case_dir / "stdout.log").write_text(stdout, encoding="utf-8")
        (case_dir / "stderr.log").write_text(stderr, encoding="utf-8")

        outcome: Dict[str, Any] = {}
        errors: List[str] = []
        if timed_out:
            errors.append("timeout")
        elif returncode != 0:
            errors.append(f"process exited with code {returncode}")
        if result_path.exists():
            try:
                outcome = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"invalid outcome JSON: {exc}")
        else:
            errors.append("run_agent did not produce outcome.json")
        errors.extend(_match_expectation(outcome, scenario.get("expect", {})))
        case = {
            "name": name, "passed": not errors, "duration_s": duration,
            "returncode": returncode, "timed_out": timed_out,
            "errors": errors, "outcome": outcome,
            "artifacts": str(case_dir),
        }
        cases.append(case)
        print(f"[{'PASS' if case['passed'] else 'FAIL'}] {name} ({duration:.1f}s)")
        for error in errors:
            print(f"  - {error}")
        if errors and stop_on_failure:
            break

    report = {
        "suite": str(suite_path), "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "passed": sum(1 for c in cases if c["passed"]),
        "failed": sum(1 for c in cases if not c["passed"]),
        "cases": cases,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run real-site GUI-agent regressions")
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("reports/site-regression"))
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args(argv)
    report = run_suite(args.suite.resolve(), args.output_dir.resolve(),
                       args.timeout, args.python, args.stop_on_failure)
    print(f"Report: {args.output_dir.resolve() / 'report.json'}")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
