"""Accept one dashboard task at a time; run browser work on the caller thread."""

import queue
import threading
from urllib.parse import urlsplit


class DashboardLease:
    """Let an individual run reuse a dashboard owned by the outer task loop."""

    def __init__(self, server):
        self.server = server

    def serve_in_background(self):
        pass

    def shutdown(self):
        pass

    def __getattr__(self, name):
        return getattr(self.server, name)


class DashboardTaskRunner:
    def __init__(self, bridge):
        self.bridge = bridge
        self.pending = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.busy = False

    def submit(self, task, url):
        if not isinstance(task, str) or not task.strip() or len(task) > 16000:
            raise ValueError("Enter a task between 1 and 16000 characters.")
        if not isinstance(url, str) or len(url) > 2048:
            raise ValueError("Enter a valid website URL.")
        url = url.strip()
        try:
            parsed = urlsplit(url)
            valid = (parsed.scheme in ("https", "http") and parsed.hostname and
                     parsed.username is None and parsed.password is None)
            parsed.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Enter a complete http:// or https:// website URL.")
        with self.lock:
            if self.busy:
                raise RuntimeError("A task is already running. Answer its questions or wait for it to finish.")
            self.busy = True
            self.bridge.set_status("RUNNING", "Starting your task…")
            self.pending.put_nowait({"task": task.strip(), "url": url})

    def run_next(self, execute, *, timeout=0.5):
        try:
            job = self.pending.get(timeout=timeout)
        except queue.Empty:
            return False
        try:
            outcome = execute(job) or {}
            answer = outcome.get("answer") or outcome.get("reason") or outcome.get("termination") or "Run ended"
            self.bridge.publish_event("task_result", str(answer))
            self.bridge.set_status("COMPLETED" if outcome.get("success") else "ERROR",
                                   str(outcome.get("termination") or "Run ended")[:200])
        except Exception as error:
            self.bridge.publish_event("task_result", f"Task stopped: {error}")
            self.bridge.set_status("ERROR", "Task stopped. You can submit another task.")
        finally:
            with self.lock:
                self.busy = False
                self.pending.task_done()
                self.bridge.hub.broadcast({"type": "TASK_READY"})
        return True
