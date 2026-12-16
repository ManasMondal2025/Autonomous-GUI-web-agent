#!/usr/bin/env python3
"""Start a persistent Venus dashboard; enter website and tasks in Agent Chat."""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_agent
from dashboard.task_runner import DashboardLease, DashboardTaskRunner


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = run_agent.build_parser(require_task=False)
    args = parser.parse_args(argv)
    if not args.venus2:
        parser.error("Task chat currently requires --venus2")
    if args.task or args.url:
        parser.error("Enter the task and website in Agent Chat, rather than --task or --url")
    if args.venus_irctc_review_only or args.venus_irctc_manual_continue:
        parser.error("IRCTC review mode is not supported in the persistent task dashboard")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    args.dashboard = True
    bridge, server = run_agent.maybe_start_dashboard(args)
    bridge.input_fallback = False
    tasks = DashboardTaskRunner(bridge)
    server.task_submitter = tasks.submit
    shared = (bridge, DashboardLease(server))
    # All Playwright work stays on this foreground thread; HTTP/WS handling
    # runs separately, so questions remain answerable while the agent waits.
    thread = server.serve_in_background()
    deadline = time.monotonic() + 5
    while server._httpd is None and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    if server._httpd is None:
        raise RuntimeError("Dashboard could not start. Check whether its port is already in use.")
    bridge.set_status("IDLE", "Enter a website and task in Agent Chat.")
    print("Task dashboard ready. Keep this terminal open; press Ctrl+C to stop.")
    try:
        while True:
            tasks.run_next(lambda job: run_agent.main(
                argv + ["--dashboard", "--task", job["task"], "--url", job["url"]],
                dashboard_override=shared))
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
