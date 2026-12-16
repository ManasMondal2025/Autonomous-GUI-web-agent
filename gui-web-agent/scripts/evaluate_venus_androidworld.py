#!/usr/bin/env python3
"""Run UI-Venus-2 against the official AndroidWorld evaluator."""

from __future__ import annotations

import argparse
import json
import logging  # Load stdlib logging before adding the repository's src directory.
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--android-world-root", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", default=["ClockStopWatchRunning"])
    parser.add_argument("--suite-family", default="android_world",
                        choices=("android_world", "android", "information_retrieval"))
    parser.add_argument("--n-task-combinations", type=int, default=1)
    parser.add_argument("--task-random-seed", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("runs/androidworld_venus"))
    parser.add_argument("--adb-path", type=Path,
                        default=Path.home() / "Android/Sdk/platform-tools/adb")
    parser.add_argument("--console-port", type=int, default=5554)
    parser.add_argument("--grpc-port", type=int, default=8554)
    parser.add_argument("--perform-emulator-setup", action="store_true")
    parser.add_argument("--no-freeze-datetime", action="store_true")
    parser.add_argument("--venus-api-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--model-path", type=Path,
                        help="Local Venus weights; required for --backend transformers")
    parser.add_argument("--venus-model", default="UI-Venus-2-9B")
    parser.add_argument("--venus-api-key", default="EMPTY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--history-images", type=int, default=2)
    parser.add_argument("--interactive-hitl", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--list-tasks", action="store_true")
    return parser.parse_args()


def add_import_paths(android_world_root: Path) -> None:
    root = android_world_root.expanduser().resolve()
    if not (root / "android_world" / "registry.py").is_file():
        raise SystemExit(f"Not an AndroidWorld checkout: {root}")
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    # Append rather than prepend: this repository has a ``src/logging`` package
    # which must never shadow Python's standard-library ``logging`` module.
    sys.path.append(str(repo_root / "src"))


def endpoint_check(url: str, model: str, api_key: str) -> dict[str, Any]:
    import httpx
    endpoint = url.rstrip("/") + "/models"
    response = httpx.get(endpoint, headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
    response.raise_for_status()
    payload = response.json()
    ids = [item.get("id") for item in payload.get("data", [])]
    if model not in ids:
        raise RuntimeError(f"Model {model!r} is not served by {endpoint}; available={ids}")
    return {"endpoint": endpoint, "models": ids}


def adb_check(adb_path: Path, console_port: int) -> dict[str, Any]:
    if not adb_path.is_file():
        raise RuntimeError(f"adb was not found at {adb_path}")
    result = subprocess.run([str(adb_path), "devices"], check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    devices = [line.split()[0] for line in result.stdout.splitlines()[1:] if "\tdevice" in line]
    expected = f"emulator-{console_port}"
    if expected not in devices:
        raise RuntimeError(f"{expected} is not ready; adb devices reported {devices}")
    return {"adb": str(adb_path), "devices": devices}


def main() -> int:
    args = parse_args()
    add_import_paths(args.android_world_root)

    from android_world import checkpointer as checkpointer_lib
    from android_world import constants, registry, suite_utils
    from android_world.env import env_launcher
    from agent.venus_androidworld import (
        VenusAndroidWorldAgent, VenusMobileClient, VenusTransformersClient,
    )

    task_registry = registry.TaskRegistry().get_registry(family=args.suite_family)
    if args.list_tasks:
        print("\n".join(sorted(task_registry)))
        return 0

    if args.backend == "transformers":
        if args.model_path is None or not args.model_path.is_dir():
            raise SystemExit("--backend transformers requires an existing --model-path directory")
        model_info = {"backend": "transformers", "path": str(args.model_path.resolve())}
    else:
        model_info = {"backend": "vllm", **endpoint_check(
            args.venus_api_url, args.venus_model, args.venus_api_key)}
    preflight = {
        "python": sys.version.split()[0],
        "android_world_root": str(args.android_world_root.resolve()),
        "model": model_info,
        "device": adb_check(args.adb_path.expanduser(), args.console_port),
    }
    print(json.dumps(preflight, indent=2))
    if args.preflight_only:
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    env = env_launcher.load_and_setup_env(
        console_port=args.console_port,
        emulator_setup=args.perform_emulator_setup,
        freeze_datetime=not args.no_freeze_datetime,
        adb_path=str(args.adb_path.expanduser()),
        grpc_port=args.grpc_port,
    )
    try:
        suite = suite_utils.create_suite(
            task_registry,
            n_task_combinations=args.n_task_combinations,
            seed=args.task_random_seed,
            tasks=args.tasks,
            env=env,
        )
        suite.suite_family = args.suite_family

        def ask(question: str) -> str | None:
            if not args.interactive_hitl or not sys.stdin.isatty():
                return None
            answer = input(f"\nVenus asks: {question}\nYour answer (blank cancels): ").strip()
            return answer or None

        if args.backend == "transformers":
            client = VenusTransformersClient(
                str(args.model_path), temperature=args.temperature,
                max_tokens=args.max_tokens, thinking=args.thinking,
            )
        else:
            client = VenusMobileClient(
                args.venus_api_url, args.venus_model, args.venus_api_key,
                temperature=args.temperature, max_tokens=args.max_tokens,
                thinking=args.thinking,
            )
        agent = VenusAndroidWorldAgent(
            env,
            client,
            history_images=args.history_images,
            ask_handler=ask,
            transition_pause=None,
        )
        results = suite_utils.run(
            suite,
            agent,
            checkpointer=checkpointer_lib.IncrementalCheckpointer(str(args.output)),
            demo_mode=False,
        )
    finally:
        env.close()

    successes = [float(r[constants.EpisodeConstants.IS_SUCCESSFUL]) for r in results
                 if r.get(constants.EpisodeConstants.EXCEPTION_INFO) is None]
    report = {
        "suite_family": args.suite_family,
        "tasks": args.tasks,
        "episodes": len(results),
        "scored": len(successes),
        "successful": sum(value > 0.5 for value in successes),
        "success_rate": (sum(successes) / len(successes)) if successes else None,
        "errors": sum(r.get(constants.EpisodeConstants.EXCEPTION_INFO) is not None for r in results),
        "results": results,
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"AndroidWorld report: {report_path}")
    print(f"Success rate: {report['success_rate']} ({report['successful']}/{report['scored']})")
    return 0 if report["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

