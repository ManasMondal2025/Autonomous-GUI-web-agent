#!/usr/bin/env python3
"""CLI runner for the Unified vs Split LFM3 GUI Agent Benchmark.

Evaluates whether LiquidAI/LFM3-VL-2B can act as both Planner and Visual Grounder:
- A. Unified LFM3: Single model (Thinking ON for planning, OFF for visual grounding)
- B. Hybrid Qwen + LFM3: Qwen2.5-7B for planning, LFM3-VL (Thinking OFF) for grounding
- C. Split LFM3: LFM3-VL (Thinking ON) for planning, LFM3-VL (Thinking OFF) for grounding

Usage:
  python scripts/run_lfm3_benchmark.py --gui-architecture all --mock
  python scripts/run_lfm3_benchmark.py --gui-architecture unified_lfm3 --device mps
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Add src to python path
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from browser.browser_manager import BrowserManager
from browser.observer import Observer
from browser.proposers import DOMProposer
from actions.action_executor import ActionExecutor
from verification.goal_verifier import GoalVerifier

from agent.lfm3_experiment.benchmark_tasks import get_all_benchmark_tasks, BenchmarkTask
from agent.lfm3_experiment.architectures import (
    ArchitectureConfig,
    build_architecture,
    SUPPORTED_ARCHITECTURES,
)
from agent.lfm3_experiment.telemetry import ExperimentTracker
from agent.lfm3_experiment.runner import ExperimentRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("lfm3_benchmark")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Unified vs Split LFM3 GUI Agent Benchmark"
    )
    parser.add_argument(
        "--gui-architecture",
        choices=("unified_lfm3", "hybrid", "split_lfm3", "all"),
        default="all",
        help="Architecture configuration to benchmark (default: all)",
    )
    parser.add_argument(
        "--lfm3-model-path",
        default="LiquidAI/LFM3-VL-2B",
        help="Model path or HuggingFace ID for LFM3-VL-2B (default: LiquidAI/LFM3-VL-2B)",
    )
    parser.add_argument(
        "--qwen-model-path",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model path or HuggingFace ID for Qwen in hybrid mode (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto | mps | cuda | cpu (default: auto)",
    )
    parser.add_argument(
        "--tasks",
        default="all",
        help="Tasks to run: 'all' or comma-separated indices e.g. '1,2,3' (default: all)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode using deterministic responses (fast offline validation)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Run browser headless (default: True)",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/lfm3_gui_experiment",
        help="Directory to save experiment artifacts and report",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            torch.ones(1).to("mps")
            return "mps"
        except Exception:
            return "cpu"
    return "cpu"


def build_mock_responses_for_task(task: BenchmarkTask) -> list:
    """Generate deterministic schema-valid responses tailored to a task for testing."""
    responses = []
    for exp_act in task.expected_actions:
        planner_resp = (
            f"<think>Analyzing page for task: {task.instruction}. Target action: {exp_act}.</think>\n"
            + json.dumps({
                "subgoal": f"Execute {exp_act} for {task.task_id}",
                "reasoning_summary": f"Target element identified for {exp_act}.",
                "action": exp_act,
                "target": task.metadata.get("target_text") or task.metadata.get("target_selector") or "page element",
                "expected_state": "Element interacts as expected",
                "verification_condition": task.verification_rule,
                "risk_level": "low",
            })
        )
        grounder_resp = json.dumps({
            "action": exp_act if exp_act in ("click", "type", "scroll", "press") else "click",
            "target": task.metadata.get("target_text") or "element",
            "coordinates": {"x": 300, "y": 250},
            "confidence": 0.95,
            "reason": f"Visual detection confirmed at coordinates (300, 250) for {exp_act}",
        })
        responses.extend([planner_resp, grounder_resp])

    # Terminal done step
    terminal_planner = json.dumps({
        "subgoal": "Task verification and completion",
        "reasoning_summary": "All required interactions executed; verifying final goal state.",
        "action": "done",
        "target": "page",
        "expected_state": "Goal achieved",
        "verification_condition": "verified",
        "risk_level": "low",
    })
    responses.append(terminal_planner)
    return responses


def main():
    args = parse_args()
    device = resolve_device(args.device)
    logger.info(f"Starting LFM3 Benchmark Suite (device={device}, mock={args.mock})")

    base_pages = Path(__file__).resolve().parents[1] / "test_pages"
    all_tasks = get_all_benchmark_tasks(base_pages)

    if args.tasks == "all":
        tasks_to_run = all_tasks
    else:
        indices = [int(i.strip()) - 1 for i in args.tasks.split(",") if i.strip().isdigit()]
        tasks_to_run = [all_tasks[i] for i in indices if 0 <= i < len(all_tasks)]

    logger.info(f"Selected {len(tasks_to_run)} tasks to evaluate.")

    tracker = ExperimentTracker(root_dir=Path(args.output_dir))
    runner = ExperimentRunner(tracker=tracker, base_pages_dir=base_pages)

    architectures = (
        SUPPORTED_ARCHITECTURES
        if args.gui_architecture == "all"
        else (args.gui_architecture,)
    )

    results_matrix = {}

    # Setup browser manager for live DOM evaluation
    browser_mgr = BrowserManager(headless=args.headless, viewport_width=1280, viewport_height=720)
    browser_mgr.launch()

    try:
        page = browser_mgr.new_page()
        proposer = DOMProposer()
        observer = Observer(browser_mgr, proposer=proposer)
        executor = ActionExecutor(browser_mgr, viewport_width=1280, viewport_height=720)
        goal_verifier = GoalVerifier()

        for arch_name in architectures:
            logger.info(f"\n==========================================")
            logger.info(f"  EVALUATING ARCHITECTURE: {arch_name.upper()}")
            logger.info(f"==========================================")

            load_start = time.time()
            arch_cfg = ArchitectureConfig(
                name=arch_name,
                lfm3_model_path=args.lfm3_model_path,
                qwen_model_path=args.qwen_model_path,
                device=device,
                planner_thinking=True,
                grounder_thinking=False,
                mock_mode=args.mock,
                mock_responses=None,  # dynamically tailored per task if mock
            )

            try:
                comps = build_architecture(arch_cfg)
                tracker.log_model_loading(
                    architecture=arch_name,
                    model_id=args.lfm3_model_path,
                    device=device,
                    duration_s=time.time() - load_start,
                    success=True,
                )
            except Exception as e:
                logger.error(f"Failed to build architecture {arch_name}: {e}")
                tracker.log_model_loading(
                    architecture=arch_name,
                    model_id=args.lfm3_model_path,
                    device=device,
                    duration_s=time.time() - load_start,
                    success=False,
                    error=str(e),
                )
                continue

            arch_results = []
            for t_idx, task in enumerate(tasks_to_run, 1):
                logger.info(f"\n--- [{arch_name}] Task {t_idx}/{len(tasks_to_run)}: {task.task_id} ({task.category}) ---")
                if args.mock:
                    comps.planner.vlm.responses = build_mock_responses_for_task(task)
                    comps.planner.vlm.reset()
                    if comps.grounder.vlm != comps.planner.vlm:
                        comps.grounder.vlm.responses = build_mock_responses_for_task(task)
                        comps.grounder.vlm.reset()

                res = runner.run_task(
                    task=task,
                    components=comps,
                    browser=browser_mgr,
                    observer=observer,
                    executor=executor,
                    goal_verifier=goal_verifier,
                )
                arch_results.append(res)
                logger.info(
                    f"Result: {'PASS' if res['success'] else 'FAIL'} "
                    f"(duration={res['duration_s']:.2f}s, actions={res['executed_actions']})"
                )

            results_matrix[arch_name] = arch_results

    finally:
        browser_mgr.close()

    # Generate final comparison report
    run_meta = {
        "hardware": f"Mac local environment ({device.upper()} acceleration)",
        "model_id": args.lfm3_model_path,
    }
    report_path = tracker.generate_final_report(run_metadata=run_meta)
    logger.info(f"\n==========================================")
    logger.info(f"Benchmark execution complete!")
    logger.info(f"Artifacts saved in: {tracker.root_dir}")
    logger.info(f"Comparison report: {report_path}")
    logger.info(f"==========================================\n")

    # Print summary table
    print("\n" + "=" * 70)
    print("      LFM3 BENCHMARK EVALUATION SUMMARY")
    print("=" * 70)
    print(f"{'Architecture':<18} | {'Completed':<10} | {'Pass Rate':<10} | {'Avg Latency':<12}")
    print("-" * 70)
    for arch_name in architectures:
        metrics = tracker.compute_metrics(arch_name)
        comp = f"{metrics.get('tasks_completed', 0)}/{metrics.get('runs_count', 0)}"
        rate = f"{metrics.get('task_completion_rate', 0.0)*100:.1f}%"
        lat = f"{metrics.get('avg_total_duration_s', 0.0):.2f}s"
        print(f"{arch_name:<18} | {comp:<10} | {rate:<10} | {lat:<12}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
