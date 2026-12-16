#!/usr/bin/env python3
"""Verify the Ubuntu extension and native X11 input against a local test tab."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import browser_bridge
import controller


HTML = b"""<!doctype html><html><head><title>Ubuntu Controller Ready</title>
<style>body{font:24px Arial;max-width:900px;margin:80px auto;background:#e9f3fa}
button,input{font:24px Arial;padding:18px;margin:14px;background:#fff}
#result{background:#164a72;color:white;padding:24px}</style></head><body>
<h1>Ubuntu native input fixture</h1><button id=click>Click test</button>
<input id=name aria-label="Typing test"><p id=result>Waiting for input</p>
<script>let clicked=false;const update=()=>{document.querySelector('#result').textContent=
clicked&&document.querySelector('#name').value==='ubuntu-input-42'?'PASS':'Waiting for input'};
document.querySelector('#click').onclick=()=>{clicked=true;update()};
document.querySelector('#name').oninput=update;</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(HTML)))
        self.end_headers()
        self.wfile.write(HTML)

    def log_message(self, *args):
        pass


def main():
    controller.prerequisites()
    tabs = browser_bridge.request("tabs")
    if tabs.get("active") is None:
        raise RuntimeError("Attach the Ubuntu extension to an ordinary Chrome website first")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opened = None
    try:
        opened = browser_bridge.request("open", {"tab": tabs["active"],
                    "url": f"http://127.0.0.1:{server.server_port}/"})
        tab_id = opened["id"]
        browser_bridge.request("focus", {"tab": tab_id})
        for _ in range(50):
            inspected = browser_bridge.request("inspect", {"tab": tab_id})
            top = next((f for f in inspected.get("frames", []) if f.get("frame") == 0), {})
            if top.get("title") == "Ubuntu Controller Ready":
                break
            time.sleep(.1)
        else:
            raise RuntimeError("The local test tab did not load")
        visible = [item for item in controller.windows() if item["front"]]
        if len(visible) != 1:
            raise RuntimeError("Could not identify one front Chrome window")
        window_id = visible[0]["id"]
        with tempfile.TemporaryDirectory(prefix="venus-ubuntu-smoke-") as directory:
            snapshot = controller.capture(window_id, Path(directory) / "before.png")
            viewport = top["viewport"]

            def click(selector):
                result = browser_bridge.request("query", {"tab":tab_id,"selector":selector})
                if result["count"] != 1:
                    raise RuntimeError(f"Expected one {selector} fixture control")
                box = result["elements"][0]["rect"]
                factor_x = snapshot["width"] / viewport["width"]
                factor_y = snapshot["height"] / viewport["height"]
                controller.rpc({"command":"click", "window_id":window_id,
                                "x":(box["x"]+box["width"]/2)*factor_x,
                                "y":(box["y"]+box["height"]/2)*factor_y,
                                "snapshot":snapshot})

            click("#click")
            click("#name")
            controller.rpc({"command":"type","window_id":window_id,"text":"ubuntu-input-42"})
            for _ in range(20):
                status = browser_bridge.request("query", {"tab":tab_id,"selector":"#result"})
                if status["elements"][0]["text"] == "PASS":
                    print("PASS: Ubuntu screenshot alignment, native click, and paced typing reached ordinary Chrome")
                    return
                time.sleep(.1)
            raise RuntimeError("Native input did not reach the fixture; inspect the visible Chrome tab")
    finally:
        if opened:
            try:
                browser_bridge.request("close", {"tab": opened["id"]})
            except RuntimeError:
                pass
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
