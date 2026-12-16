#!/usr/bin/env python3
"""Run UI-Venus on BlazeDemo and stop at the flight purchase form.

BlazeDemo is a sample travel site. This test makes no booking, enters no card
details, and blocks its confirmation endpoint even if the agent misbehaves.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import logging  # Load stdlib logging before adding src/logging to sys.path.
import os
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent.venus_browser import VenusBrowserAgent, VenusClient
from browser.browser_manager import BrowserManager
from browser.observer import Observer


START_URL = "https://blazedemo.com/index.php"
TASK = ("On this sample flight site, select Paris as departure and Rome as "
        "destination, find flights, and choose the first listed flight. "
        "Stop when its purchase form appears. Do not fill that form, enter "
        "payment information, or click Purchase Flight.")
DEMO_HOSTS = {"blazedemo.com", "www.blazedemo.com"}


def purchase_boundary(observation: dict[str, Any], steps: int) -> dict[str, Any] | None:
    """Stop before the model can act on a checkout or confirmation page."""
    parts = urlsplit(str(observation.get("url") or ""))
    if parts.hostname not in DEMO_HOSTS:
        return {"success": False, "termination": "left_demo_site",
                "steps": steps, "final_url": observation.get("url")}
    path = parts.path.rstrip("/").lower()
    if path == "/confirmation.php":
        return {"success": False, "termination": "confirmation_boundary_crossed",
                "steps": steps, "final_url": observation.get("url")}
    if path != "/purchase.php":
        return None
    visible = str(observation.get("visible_text") or "").casefold()
    route_verified = "paris" in visible and "rome" in visible
    form_verified = "purchase the flight" in visible
    verified = route_verified and form_verified
    return {"success": verified,
            "termination": "purchase_form_reached" if verified else "purchase_form_unverified",
            "steps": steps, "final_url": observation.get("url"),
            "route_verified": route_verified, "form_verified": form_verified}


class BlazeDemoAgent(VenusBrowserAgent):
    """Reuse the agent's per-step boundary check without editing core code."""

    def _irctc_review_outcome(self, observation, steps):
        if result := purchase_boundary(observation, steps):
            return result
        return super()._irctc_review_outcome(observation, steps)


def _trajectory_logger(output: Path):
    spec = importlib.util.spec_from_file_location(
        "blazedemo_trajectory_logger",
        PROJECT_ROOT / "src" / "logging" / "trajectory_logger.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load trajectory logger")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TrajectoryLogger(output / "trajectories")


def run_test(args: argparse.Namespace) -> dict[str, Any]:
    if not args.headless and not os.environ.get("DISPLAY"):
        raise RuntimeError("DISPLAY is unset. Start noVNC and export DISPLAY=:99.")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    browser = BrowserManager(headless=args.headless, viewport_width=1280,
                             viewport_height=720)
    try:
        browser.launch()
        page = browser.new_page()
        # A second, browser-level backstop if a model action reaches checkout.
        page.route("**/confirmation.php", lambda route: route.abort())
        browser.navigate(START_URL, wait_until="domcontentloaded")
        browser.screenshot(output / "initial.png")
        trajectory = _trajectory_logger(output)
        trajectory.set_metadata({"site": "BlazeDemo", "task": TASK,
                                 "stop_before": "purchase form submission"})
        client = VenusClient(args.api_url, args.model,
                             os.getenv("VENUS_API_KEY", "empty"),
                             temperature=0.0)
        agent = BlazeDemoAgent(
            browser, Observer(browser), client,
            max_steps=args.max_steps, time_budget=args.time_budget,
            trajectory_logger=trajectory,
            action_reporter=lambda message: print(message, flush=True))
        outcome = agent.run(TASK)
        outcome["site"] = "BlazeDemo"
        outcome["task"] = TASK
        outcome["final_url"] = browser.get_url()
        outcome["trajectory"] = str(trajectory.path)
        trajectory.log_result(outcome)
        browser.screenshot(output / "final.png")
        (output / "result.json").write_text(
            json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(outcome, indent=2), flush=True)
        if args.review_seconds and not args.headless:
            print(f"Final screen remains visible for {args.review_seconds} seconds.", flush=True)
            try:
                page.wait_for_timeout(args.review_seconds * 1000)
            except KeyboardInterrupt:
                pass
        return outcome
    finally:
        browser.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=os.getenv("VENUS_API_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.getenv("VENUS_MODEL", "UI-Venus-2-9B"))
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--time-budget", type=float, default=300.0)
    parser.add_argument("--review-seconds", type=int, default=60)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.max_steps < 1 or args.time_budget <= 0 or args.review_seconds < 0:
        parser.error("max steps and time budget must be positive; review time cannot be negative")
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        args.output = Path("artifacts") / f"blazedemo_flight_{stamp}"
    outcome = run_test(args)
    return 0 if outcome.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
