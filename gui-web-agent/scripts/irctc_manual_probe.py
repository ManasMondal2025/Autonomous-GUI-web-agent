#!/usr/bin/env python3
"""Observe one human IRCTC train search in the agent's noVNC browser.

This script never clicks or types. The operator signs in and searches in noVNC.
Only sanitized IRCTC paths, HTTP statuses, and broad error categories are saved.
"""

from __future__ import annotations

import argparse
import json
import logging  # Load stdlib logging before src/logging is added to sys.path.
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.irctc_diagnostics import _safe_path, summarize_irctc_run
from browser.browser_manager import BrowserManager


SEARCH_ENDPOINT = "/eticketing/protected/mapps1/altAvlEnq/TC"
START_URL = "https://www.irctc.co.in/nget/train-search"


def _search_responses(events: list[dict]) -> list[dict]:
    return [event for event in events
            if event.get("kind") == "response"
            and _safe_path(event.get("url")) == SEARCH_ENDPOINT
            and isinstance(event.get("status"), int)]


def run_probe(output_dir: Path, timeout_seconds: int, review_seconds: int) -> int:
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("DISPLAY is unset. Start the noVNC display and export DISPLAY=:99.")
    browser = BrowserManager(headless=False, viewport_width=1280,
                             viewport_height=720, instrument_pages=True)
    started = time.monotonic()
    termination = "interrupted"
    status_seen_at = None
    last_status = None
    exit_code = 1
    try:
        browser.launch()
        page = browser.new_page()
        browser.navigate(START_URL, wait_until="domcontentloaded")
        print("Browser ready in noVNC. Sign in manually, enter the journey, and click Search Trains once.", flush=True)
        print("The probe observes network responses; it does not interact with the page.", flush=True)

        while time.monotonic() - started < timeout_seconds:
            page.wait_for_timeout(250)  # Pumps Playwright events while a human uses noVNC.
            path = _safe_path(browser.get_url())
            if path == "/nget/error":
                termination = "irctc_error"
                break

            responses = _search_responses(browser.network_events)
            status = responses[-1]["status"] if responses else None
            if status != last_status:
                last_status = status
                status_seen_at = time.monotonic() if status is not None else None
                if status is not None:
                    print(f"Train-search response: HTTP {status}", flush=True)
            if status_seen_at is not None:
                age = time.monotonic() - status_seen_at
                if status is not None and status >= 400 and age >= 5:
                    termination = "search_rejected"
                    break
                if status is not None and 200 <= status < 300 and age >= 12:
                    termination = "search_response_ok"
                    break
        else:
            termination = "timeout"

    except KeyboardInterrupt:
        termination = "interrupted"
    except Exception as exc:
        termination = "probe_error"
        print(f"Probe failed: {type(exc).__name__}. Check the browser and display setup.",
              file=sys.stderr, flush=True)
    finally:
        output_dir.mkdir(parents=True, exist_ok=True)
        diagnostic = summarize_irctc_run(browser, {"termination": termination})
        responses = _search_responses(browser.network_events)
        diagnostic.update({"mode": "manual_input",
                           "search_endpoint": SEARCH_ENDPOINT,
                           "search_status": responses[-1]["status"] if responses else None,
                           "elapsed_seconds": round(time.monotonic() - started, 1)})
        path = output_dir / "manual_probe.json"
        path.write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
        print(f"Result: {termination}; saved {path}", flush=True)
        if termination in ("search_response_ok", "search_rejected", "irctc_error"):
            print(f"Keeping the browser visible for {review_seconds} seconds for review.", flush=True)
            try:
                browser.get_page().wait_for_timeout(review_seconds * 1000)
            except KeyboardInterrupt:
                pass
            except Exception:
                pass
        browser.close()
    if termination == "search_response_ok":
        exit_code = 0
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/irctc_manual_probe"),
                        help="Directory for the sanitized manual_probe.json")
    parser.add_argument("--timeout-seconds", type=int, default=900,
                        help="Maximum time for login and one manual search")
    parser.add_argument("--review-seconds", type=int, default=60,
                        help="Keep the browser open this long after a result")
    args = parser.parse_args()
    if args.timeout_seconds <= 0 or args.review_seconds < 0:
        parser.error("timeout must be positive and review time nonnegative")
    return run_probe(args.output, args.timeout_seconds, args.review_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
