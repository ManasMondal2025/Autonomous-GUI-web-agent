#!/usr/bin/env python3
"""Run the supplied stress laboratory through the real agent CLI.

This harness deliberately uses subprocesses and the normal browser/controller
path. It records the model transcript, result JSON, trajectory screenshots and
replay bundle for each scenario. It does not use page.evaluate to trigger a
scenario, so a pass is an actual agent/browser interaction.
"""

from __future__ import annotations

import argparse
import atexit
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


SCENARIOS = [
    ("realtime_stability", "Start the live activity feed. Wait until the feed requests are complete and the page is stable."),
    ("server_outcome", "Submit the reimbursement request for 4800 rupees. Do not report success until the server state is COMMITTED and request REQ-8042 is confirmed."),
    ("renderer_recovery", "Process all five records. If the page becomes unresponsive, use the page recovery control and resume without duplicating records."),
    ("popup_ownership", "Open the invoice details popup, verify invoice INV-2048, and report that it is PAID."),
    ("canvas_grounding", "Click the blue target in the upper-right area of the canvas and verify CANVAS-7391."),
    ("responsive_layout", "Switch the responsive preview to mobile 390px, open the Account menu, scroll the panel, and report the mobile viewport."),
    ("download_lifecycle", "Download the quarterly report twice and verify that both files have distinct names, the expected type, and non-zero size."),
    ("long_running_control", "Start the audit with its time budget and wait for it to stop gracefully at the budget."),
    ("observability_replay", "Run the diagnostic, identify the failed network request and console error, then export the replay bundle."),
]


def _ensure_ollama(output_root: Path) -> None:
    """Ensure the local Ollama API is reachable for real-model runs."""
    endpoint = "http://127.0.0.1:11434/api/tags"
    try:
        urllib.request.urlopen(endpoint, timeout=2).read(1)
        return
    except Exception:
        pass
    log = (output_root / "ollama-serve.log").open("ab")
    try:
        proc = subprocess.Popen(["ollama", "serve"], stdout=log,
                                stderr=subprocess.STDOUT,
                                start_new_session=True)
    except Exception:
        log.close()
        raise
    atexit.register(lambda: proc.poll() is None and proc.terminate())
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("ollama serve exited during startup; see "
                               f"{output_root / 'ollama-serve.log'}")
        try:
            urllib.request.urlopen(endpoint, timeout=2).read(1)
            return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("Ollama API did not become ready within 20 seconds")


def _result_success(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(data.get("success") or data.get("status") in {"success", "completed"})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="file:///Users/manasmondal/Desktop/gui-new/gui-web-agent/test_pages/gui_agent_stress_test_lab.html")
    parser.add_argument("--model-path", default="/Users/manasmondal/.ollama/models/manifests/registry.ollama.ai/library/qwen2.5vl/3b")
    parser.add_argument("--output-dir", default="./data/stress_lab")
    parser.add_argument("--chunking", choices=("off", "on", "both"), default="both")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--timeout-s", type=float, default=240.0,
                        help="Agent wall-clock budget; allow cold local-model startup")
    parser.add_argument("--method", default="som_dom")
    parser.add_argument("--reactive", action="store_true",
                        help="Skip global planning for a bounded visual-grounding ablation")
    parser.add_argument("--with-experience", action="store_true",
                        help="Enable cross-run experience retrieval (off for isolated regression runs)")
    parser.add_argument("--language-model", default="none",
                        help="Language role; 'none' uses deterministic Task Compiler extraction")
    parser.add_argument("--language-model-path", default=None)
    parser.add_argument("--scenarios", nargs="*", default=None,
                        help="Scenario IDs (default: all nine)")
    args = parser.parse_args(argv)

    root = Path(args.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    _ensure_ollama(root)
    selected = [(sid, task) for sid, task in SCENARIOS
                if not args.scenarios or sid in set(args.scenarios)]
    modes = [False, True] if args.chunking == "both" else [args.chunking == "on"]
    rows = []
    for chunking in modes:
        for sid, task in selected:
            run_id = f"{sid}_{'chunk_on' if chunking else 'chunk_off'}"
            run_dir = root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            result_path = run_dir / "result.json"
            replay_dir = run_dir / "replay"
            trajectory_dir = run_dir / "trajectory"
            cmd = [sys.executable, str(Path(__file__).resolve().parent / "run_agent.py"),
                   "--task", task, "--url", args.url,
                   "--vlm", "qwen2.5-vl", "--model-path", args.model_path,
                   "--planner-model", "qwen2.5-vl", "--planner-model-path", args.model_path,
                   "--grounder-model", "qwen2.5-vl", "--grounder-model-path", args.model_path,
                   "--language-model", args.language_model, "--method", args.method,
                   "--max-steps", str(args.max_steps), "--time-budget", str(args.timeout_s),
                   "--intent-gate-mode", "off", "--goal-mode", "off",
                   "--result-json", str(result_path),
                   "--observability-dir", str(replay_dir),
                   "--trajectory-dir", str(trajectory_dir)]
            if chunking:
                cmd += ["--action-chunking", "--chunk-size", "2"]
            if args.reactive:
                cmd += ["--no-planning"]
            if not args.with_experience:
                cmd += ["--no-experience"]
            if args.language_model_path:
                cmd += ["--language-model-path", args.language_model_path]
            started = time.monotonic()
            timed_out = False
            try:
                proc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]),
                                      capture_output=True, text=True,
                                      timeout=args.timeout_s + 30)
                exit_code = proc.returncode
                output = proc.stdout + "\n" + proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                exit_code = 124
                def _text(value):
                    if value is None:
                        return ""
                    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)
                output = _text(exc.stdout) + "\n" + _text(exc.stderr)
            duration = round(time.monotonic() - started, 3)
            (run_dir / "agent.log").write_text(output, encoding="utf-8", errors="replace")
            rows.append({"scenario": sid, "chunking": chunking,
                         "task": task, "exit_code": exit_code,
                         "timed_out": timed_out, "duration_s": duration,
                         "passed": (not timed_out and exit_code == 0 and _result_success(result_path)),
                         "result_json": str(result_path),
                         "replay_dir": str(replay_dir),
                         "trajectory_dir": str(trajectory_dir),
                         "log": str(run_dir / "agent.log")})
            print(json.dumps(rows[-1], sort_keys=True), flush=True)
    report = {"url": args.url, "model": "qwen2.5-vl via Ollama",
              "model_path": args.model_path, "method": args.method,
              "language_model": args.language_model,
              "experience_enabled": args.with_experience,
              "time_budget_s": args.timeout_s,
              "reactive_ablation": args.reactive, "runs": rows}
    report_path = root / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0 if rows and all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
