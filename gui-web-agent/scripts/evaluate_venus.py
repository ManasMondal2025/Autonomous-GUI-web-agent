#!/usr/bin/env python3
"""Evaluate UI-Venus-2-9B on five public benchmark formats.

The --validate-only path checks local inputs without contacting the model or
browser. Browser benchmarks never use the agent's Finished claim as a score.
"""

from __future__ import annotations

import argparse
import json
import logging  # Load stdlib logging before putting src/logging on sys.path.
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.venus_browser import VenusClient
from agent.venus_androidworld import VenusTransformersClient
from evaluation.venus_benchmark_runner import preflight_webarena, run_browser, run_grounding
from evaluation.venus_datasets import browser_tasks, grounding_samples
from evaluation.venus_reference_browser import HISTORY_IMAGES, REFERENCE_PROFILE
from grounding.methods import VENUS_METHODS


DATASETS = ("webarena", "online-mind2web", "webvoyager", "screenspot-pro", "screenspot-v2")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="Official JSON/JSONL file, WebArena generated config directory, or ScreenSpot-Pro annotations directory")
    parser.add_argument("--image-root", type=Path,
                        help="Root for screenshot paths (typically ScreenSpot-Pro/images)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--method", choices=VENUS_METHODS, default="coordinate",
                        help="Opt-in SoM for browser datasets (default: plain screenshots)")
    parser.add_argument("--venus-api-url", default=os.getenv("VENUS_API_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm",
                        help="Use the API server or load Venus locally in this process")
    parser.add_argument("--model-path", type=Path,
                        help="Local Venus weights; required with --backend transformers")
    parser.add_argument("--venus-model", default=os.getenv("VENUS_MODEL", "UI-Venus-2-9B"))
    parser.add_argument("--venus-temperature", type=float, default=None,
                        help="Browser default: 1.0. ScreenSpot uses 0 for direct grounding.")
    parser.add_argument("--venus-max-tokens", type=int, default=4096)
    parser.add_argument("--venus-thinking", action=argparse.BooleanOptionalAction, default=None,
                        help="Enabled by default for browser tasks and disabled for ScreenSpot")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Browser step limit (WebVoyager: 100, other browser suites: 50)")
    parser.add_argument("--viewport-width", type=int, default=1280)
    parser.add_argument("--viewport-height", type=int, default=720)
    parser.add_argument("--no-headless", action="store_true")
    parser.add_argument("--storage-state", type=Path,
                        help="Optional browser login state for Online-Mind2Web or WebVoyager")
    parser.add_argument("--webarena-root", type=Path,
                        help="Official WebArena repository checkout; required for its evaluator")
    parser.add_argument("--reset-confirmed", action="store_true",
                        help="Run WebArena tasks marked require_reset after an external site reset")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    is_grounding = args.dataset.startswith("screenspot-")
    if args.max_steps is None:
        args.max_steps = 100 if args.dataset == "webvoyager" else 50
    temperature = 0.0 if is_grounding else (
        1.0 if args.venus_temperature is None else args.venus_temperature)
    thinking = False if is_grounding else args.venus_thinking is not False
    profile = "venus_direct_grounding" if is_grounding else REFERENCE_PROFILE
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_steps < 1 or args.viewport_width < 1 or args.viewport_height < 1:
        parser.error("step and viewport limits must be positive")
    if args.venus_max_tokens < 1:
        parser.error("--venus-max-tokens must be positive")
    if args.backend == "transformers" and (args.model_path is None or not args.model_path.is_dir()):
        parser.error("--backend transformers requires an existing --model-path directory")
    if is_grounding and args.method != "coordinate":
        parser.error("ScreenSpot datasets use static screenshots; choose --method coordinate")
    if is_grounding and args.image_root is None:
        parser.error("--image-root is required for ScreenSpot datasets")
    if args.dataset == "webarena" and not args.webarena_root:
        parser.error("--webarena-root is required for official WebArena scoring")
    if args.dataset == "webarena" and not (args.webarena_root / "evaluation_harness" / "evaluators.py").is_file():
        parser.error("--webarena-root must point at the official WebArena checkout")
    if args.storage_state and not args.storage_state.is_file():
        parser.error("--storage-state file does not exist")
    try:
        rows = (grounding_samples(args.dataset, args.data, args.image_root) if is_grounding
                else browser_tasks(args.dataset, args.data))
        if args.limit is not None:
            rows = rows[:args.limit]
        if args.dataset == "webarena" and args.data.is_file() and len(rows) != 1:
            raise ValueError("WebArena file input must be one generated task config; pass the config_files directory for a batch")
        if args.dataset == "webarena":
            reset_tasks = [row["task_id"] for row in rows if row["source"].get("require_reset")]
            if reset_tasks and not args.reset_confirmed:
                raise ValueError("WebArena tasks require an external site reset before running: " +
                                 ", ".join(reset_tasks[:5]) + "; pass --reset-confirmed after reset")
            if reset_tasks and len(rows) != 1:
                raise ValueError("run each require_reset WebArena task separately after resetting the site")
            preflight_webarena(args.webarena_root, rows)
        if args.validate_only:
            print(json.dumps({"dataset": args.dataset, "profile": profile, "valid_tasks": len(rows),
                              "model_called": False, "browser_opened": False}, indent=2))
            return 0
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("output directory must be empty for a fresh benchmark run")
        if args.backend == "transformers":
            client = VenusTransformersClient(
                str(args.model_path.resolve()), temperature=temperature,
                max_tokens=min(args.venus_max_tokens, 128) if is_grounding else args.venus_max_tokens,
                enable_thinking=thinking)
        else:
            client = VenusClient(args.venus_api_url, args.venus_model,
                                 os.getenv("VENUS_API_KEY", "empty"), temperature,
                                 max_tokens=args.venus_max_tokens, enable_thinking=thinking)
        args.output.mkdir(parents=True, exist_ok=True)
        config = {"dataset": args.dataset, "data": str(args.data.resolve()),
                  "profile": profile,
                  "backend": args.backend,
                  "model_path": str(args.model_path.resolve()) if args.model_path else None,
                  "method": args.method,
                  "model": args.venus_model, "api_url": args.venus_api_url,
                  "temperature": temperature, "thinking": thinking,
                  "max_tokens": min(args.venus_max_tokens, 128) if is_grounding else args.venus_max_tokens,
                  "history_images": None if is_grounding else HISTORY_IMAGES,
                  "limit": args.limit, "max_steps": args.max_steps,
                  "viewport": [args.viewport_width, args.viewport_height],
                  "reset_confirmed": args.reset_confirmed}
        (args.output / "config.json").write_text(json.dumps(config, indent=2))
        if is_grounding:
            report = run_grounding(args.dataset, args.data, args.image_root, client,
                                   args.output, args.limit)
        else:
            report = run_browser(args.dataset, args.data, client, args.output,
                                 limit=args.limit, max_steps=args.max_steps,
                                 headless=not args.no_headless,
                                 viewport=(args.viewport_width, args.viewport_height),
                                 webarena_root=args.webarena_root,
                                 storage_state=args.storage_state,
                                 reset_confirmed=args.reset_confirmed,
                                 method=args.method)
        print(json.dumps(report, indent=2))
        return 0 if not report.get("errors") else 1
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
