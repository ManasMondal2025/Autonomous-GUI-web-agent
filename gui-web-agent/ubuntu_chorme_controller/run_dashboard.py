#!/usr/bin/env python3
"""Ubuntu Chrome side-panel task dashboard for the existing UI-Venus project."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if not (PROJECT / "src" / "dashboard").is_dir():
    PROJECT = HERE.parent / "gui-web-agent"
if not (PROJECT / "src" / "dashboard").is_dir():
    raise RuntimeError(f"Cannot find the GUI web agent source at {PROJECT / 'src'}")
sys.path.insert(0, str(PROJECT / "src"))

from dashboard.hitl_bridge import DashboardHITLBridge
import dashboard.server as dashboard_server
from dashboard.server import DashboardServer
from dashboard.task_runner import DashboardTaskRunner
from venus_linux import run_ubuntu_venus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venus-api-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--venus-model", default="UI-Venus-2-9B")
    parser.add_argument("--dashboard-port", type=int, default=3001)
    parser.add_argument("--venus-max-steps", type=int, default=120)
    parser.add_argument("--ubuntu-window-id", type=int)
    parser.add_argument("--ubuntu-new-tab", action="store_true", default=True)
    parser.add_argument("--venus-history-images", type=int, default=2)
    parser.add_argument("--venus-temperature", type=float, default=0)
    parser.add_argument("--venus-thinking", action="store_true")
    parser.add_argument("--venus-success-selector")
    parser.add_argument("--venus-success-text")
    parser.add_argument("--venus-success-download")
    parser.add_argument("--time-budget", type=float)
    parser.add_argument("--cancel-file")
    options = parser.parse_args(argv)
    if options.venus_max_steps < 1 or options.venus_history_images < 0:
        parser.error("Max steps must be positive and history length nonnegative")
    if options.venus_success_text and not options.venus_success_selector:
        parser.error("--venus-success-text requires --venus-success-selector")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    dashboard_server.STATIC_DIR = HERE / "static"
    bridge = DashboardHITLBridge(input_fallback=False)
    server = DashboardServer(bridge, host="127.0.0.1", port=options.dashboard_port,
                             browser_on_laptop=True, novnc_base="")
    tasks = DashboardTaskRunner(bridge)
    server.task_submitter = tasks.submit
    thread = server.serve_in_background()
    deadline = time.monotonic() + 5
    while server._httpd is None and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(.01)
    if server._httpd is None:
        raise RuntimeError("Dashboard could not start; check whether the port is in use")
    bridge.set_status("IDLE", "Enter a website and task in Agent Chat.")
    print(f"Ubuntu Chrome task dashboard: http://127.0.0.1:{options.dashboard_port}")
    print("Keep this terminal open; enter the website and task in the Chrome side panel.")

    def execute(job):
        args = SimpleNamespace(**vars(options), url=job["url"], task=job["task"])
        try:
            outcome = run_ubuntu_venus(args, ask_handler=bridge)
        except Exception as error:
            logging.getLogger(__name__).exception("Ubuntu controller stopped")
            outcome = {"success": False, "termination": "ubuntu_controller_error",
                       "reason": str(error), "steps": 0}
        print(json.dumps(outcome, indent=2, ensure_ascii=False))
        return outcome

    try:
        while True:
            tasks.run_next(execute)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
