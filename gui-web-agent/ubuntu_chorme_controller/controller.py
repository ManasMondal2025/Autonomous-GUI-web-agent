#!/usr/bin/env python3
"""X11 desktop input for an already running ordinary Google Chrome window.

The attached extension supplies the website image. We align that image with
an X11 screen capture before sending any pointer input. No CDP or Playwright
connection is opened by this controller.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import browser_bridge


def tool(*args, timeout=15):
    done = subprocess.run(args, text=True, capture_output=True, timeout=timeout, check=False)
    if done.returncode:
        raise RuntimeError(done.stderr.strip() or done.stdout.strip() or f"Failed: {args[0]}")
    return done.stdout.strip()


def prerequisites():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("This controller runs only in a Linux X11 desktop session")
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("DISPLAY is unset; start it inside the desktop session that owns Chrome")
    if not shutil.which("xdotool"):
        raise RuntimeError("xdotool is required (sudo apt install xdotool)")
    try:
        import cv2  # noqa: F401
        import mss  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as error:
        raise RuntimeError("Install controller Python dependencies: pip install -r requirements.txt") from error
    tool("xdotool", "getmouselocation", "--shell")


def geometry(window_id):
    data = dict(line.split("=", 1) for line in
                tool("xdotool", "getwindowgeometry", "--shell", str(window_id)).splitlines()
                if "=" in line)
    return {"x": int(data["X"]), "y": int(data["Y"]),
            "width": int(data["WIDTH"]), "height": int(data["HEIGHT"])}


def active_window():
    return int(tool("xdotool", "getactivewindow"))


def windows():
    try:
        ids = tool("xdotool", "search", "--onlyvisible", "--class",
                   "google-chrome|Google-chrome|Chromium|chromium").splitlines()
    except RuntimeError:
        ids = []
    front = active_window()
    found = []
    for raw in ids:
        try:
            window_id = int(raw)
            frame = geometry(window_id)
            if frame["width"] < 200 or frame["height"] < 150:
                continue
            title = tool("xdotool", "getwindowname", str(window_id))
            title = re.sub(r" - (Google Chrome|Chromium)$", "", title)
            found.append({"id": window_id, "title": title,
                          "front": window_id == front})
        except (RuntimeError, ValueError, KeyError):
            continue
    return found


def require_front(window_id, snapshot=None):
    if active_window() != window_id:
        raise RuntimeError("The selected Chrome window lost focus")
    current = geometry(window_id)
    if snapshot and current != snapshot.get("window_bounds"):
        raise RuntimeError("Chrome moved or resized since the screenshot; observe again")
    return current


def locate_page(page, screen, origin, window):
    """Return the website rectangle in screen pixels or refuse a weak match.

    A rich patch locates the page; two more patches corroborate its offset.
    This rejects stale images and ambiguous blank pages before input.
    """
    import cv2
    import numpy as np

    screen = np.asarray(screen.convert("RGB"))
    page = np.asarray(page.convert("RGB"))
    sx, sy = origin
    margin = 70
    left = max(0, window["x"] - sx - margin)
    top = max(0, window["y"] - sy - margin)
    right = min(screen.shape[1], window["x"] - sx + window["width"] + margin)
    bottom = min(screen.shape[0], window["y"] - sy + window["height"] + margin)
    search = cv2.cvtColor(screen[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    if search.size == 0:
        raise RuntimeError("Chrome is outside the captured X11 display")
    best = None
    for factor in (1.0, .75, .5, 1.25, 1.5, 2.0):
        scaled = page if factor == 1 else cv2.resize(page, None, fx=factor, fy=factor,
                                                       interpolation=cv2.INTER_AREA)
        height, width = scaled.shape[:2]
        if width > search.shape[1] or height > search.shape[0]:
            continue
        gray = cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY)
        pw, ph = min(240, width // 3), min(115, height // 5)
        if pw < 50 or ph < 35:
            continue
        patches = []
        for yf in (.08, .34, .62):
            for xf in (.08, .42, .72):
                px, py = int((width-pw)*xf), int((height-ph)*yf)
                patch = gray[py:py+ph, px:px+pw]
                patches.append((float(patch.std()), px, py, patch))
        patches.sort(reverse=True, key=lambda item: item[0])
        if patches[0][0] < 12:
            continue
        for _, px, py, patch in patches[:3]:
            response = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, point = cv2.minMaxLoc(response)
            ox, oy = point[0] - px, point[1] - py
            if ox < 0 or oy < 0 or ox + width > search.shape[1] or oy + height > search.shape[0]:
                continue
            checks = []
            for _, cx, cy, candidate in patches[:6]:
                actual = search[oy+cy:oy+cy+ph, ox+cx:ox+cx+pw]
                checks.append(float(np.mean(np.abs(actual.astype(np.int16) - candidate.astype(np.int16)))))
            # Ads/video may move, so require three matching independent areas.
            checks.sort()
            if score >= .78 and checks[2] <= 19:
                candidate = (score, sx + left + ox, sy + top + oy, width, height)
                if best is None or candidate[0] > best[0]:
                    best = candidate
    if best is None:
        raise RuntimeError("Could not align the Chrome website with the screen; keep the task tab visible and unobscured")
    _, x, y, width, height = best
    return {"x": x, "y": y, "width": width, "height": height}


def capture(window_id, path):
    import mss
    from PIL import Image

    require_front(window_id)
    result = browser_bridge.request("screenshot")
    if not isinstance(result, dict) or not str(result.get("image", "")).startswith("data:image/jpeg;base64,"):
        raise RuntimeError("The Ubuntu extension did not return a JPEG website screenshot")
    page = Image.open(io.BytesIO(base64.b64decode(result["image"].split(",", 1)[1]))).convert("RGB")
    with mss.mss() as session:
        monitor = session.monitors[0]
        shot = session.grab(monitor)
        screen = Image.frombytes("RGB", shot.size, shot.rgb)
        origin = (monitor["left"], monitor["top"])
    frame = geometry(window_id)
    bounds = locate_page(page, screen, origin, frame)
    require_front(window_id, {"window_bounds": frame})
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    page.save(output, format="PNG")
    return {"path": str(output), "width": page.width, "height": page.height,
            "bounds": bounds, "content_bounds": bounds, "window_bounds": frame}


def point_from_snapshot(request, window_id):
    snapshot = request.get("snapshot") or {}
    frame = require_front(window_id, snapshot)
    bounds = snapshot.get("bounds") or {}
    width, height = snapshot.get("width"), snapshot.get("height")
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
               for value in (width, height, bounds.get("width"), bounds.get("height"))):
        raise RuntimeError("A valid screenshot and bounds are required")
    x, y = request.get("x"), request.get("y")
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (x, y)):
        raise RuntimeError("Pointer coordinates are required")
    if not (0 <= x < width and 0 <= y < height):
        raise RuntimeError("Pointer target is outside the website screenshot")
    screen_x = bounds["x"] + x * bounds["width"] / width
    screen_y = bounds["y"] + y * bounds["height"] / height
    if not (frame["x"] <= screen_x < frame["x"] + frame["width"] and
            frame["y"] <= screen_y < frame["y"] + frame["height"]):
        raise RuntimeError("Pointer target is outside the selected Chrome window")
    return round(screen_x), round(screen_y)


def move_to(x, y):
    current = dict(line.split("=", 1) for line in
                   tool("xdotool", "getmouselocation", "--shell").splitlines() if "=" in line)
    x0, y0 = int(current["X"]), int(current["Y"])
    distance = math.hypot(x - x0, y - y0)
    steps = min(24, max(5, int(distance / 80)))
    bend = random.uniform(-.08, .08) * distance
    for index in range(1, steps + 1):
        t = index / steps
        ease = t * t * (3 - 2 * t)
        px = x0 + (x - x0) * ease - (y-y0) / max(distance, 1) * bend * math.sin(math.pi*t)
        py = y0 + (y - y0) * ease + (x-x0) / max(distance, 1) * bend * math.sin(math.pi*t)
        tool("xdotool", "mousemove", "--sync", str(round(px)), str(round(py)))
        time.sleep(random.uniform(.004, .015))


def key(value, window_id):
    require_front(window_id)
    aliases = {"cmd":"ctrl", "meta":"ctrl", "control":"ctrl", "return":"Return",
               "enter":"Return", "esc":"Escape", "escape":"Escape", "home":"Home",
               "down":"Down", "up":"Up", "left":"Left", "right":"Right",
               "backspace":"BackSpace", "delete":"Delete", "tab":"Tab"}
    parts = [aliases.get(part.lower(), part) for part in value.split("+")]
    if not 1 <= len(parts) <= 3 or any(not re.fullmatch(r"[A-Za-z0-9_]+", part) for part in parts):
        raise RuntimeError("Unsupported keyboard shortcut")
    tool("xdotool", "key", "--clearmodifiers", "+".join(parts))


def type_text(value, window_id):
    if len(value) > 20000:
        raise RuntimeError("Text exceeds 20000 characters")
    for index, character in enumerate(value):
        if index % 5 == 0:
            require_front(window_id)
        tool("xdotool", "type", "--clearmodifiers", "--delay", "0", "--", character)
        time.sleep(random.uniform(.025, .10) * (1.6 if character.isspace() else 1))


def rpc(request):
    command = request.get("command")
    if command == "windows":
        return {"windows": windows()}
    window_id = request.get("window_id")
    if not isinstance(window_id, int) or window_id not in {item["id"] for item in windows()}:
        raise RuntimeError("Selected visible Chrome window is unavailable")
    if command == "capture":
        if not request.get("path"):
            raise RuntimeError("capture path is required")
        return capture(window_id, request["path"])
    if command == "viewport":
        raise RuntimeError("Ubuntu viewport is returned with capture; no separate probe is available")
    if command == "type":
        type_text(str(request.get("text", "")), window_id)
    elif command == "key":
        key(str(request.get("key", "")), window_id)
    elif command in ("click", "doubleclick", "hover", "hold", "drag"):
        x, y = point_from_snapshot(request, window_id)
        move_to(x, y)
        require_front(window_id, request["snapshot"])
        if command == "drag":
            end = dict(request, x=request.get("end_x"), y=request.get("end_y"))
            end_x, end_y = point_from_snapshot(end, window_id)
            tool("xdotool", "mousedown", "1")
            try:
                move_to(end_x, end_y)
            finally:
                tool("xdotool", "mouseup", "1")
        elif command != "hover":
            count = 2 if command == "doubleclick" else 1
            for _ in range(count):
                time.sleep(random.uniform(.01, .07))
                tool("xdotool", "mousedown", "1")
                time.sleep((min(30000, max(1, int(request.get("milliseconds", 75)))) if command == "hold"
                            else random.randint(45, 115)) / 1000)
                tool("xdotool", "mouseup", "1")
                if count == 2:
                    time.sleep(.08)
    elif command == "scroll":
        require_front(window_id)
        vertical, horizontal = int(request.get("vertical", 0)), int(request.get("horizontal", 0))
        if max(abs(vertical), abs(horizontal)) > 10000:
            raise RuntimeError("Scroll offset exceeds 10000 pixels")
        for offset, positive, negative in ((vertical, "5", "4"), (horizontal, "7", "6")):
            for _ in range(min(30, math.ceil(abs(offset) / 100))):
                require_front(window_id)
                tool("xdotool", "click", positive if offset > 0 else negative)
                time.sleep(random.uniform(.025, .07))
    else:
        raise RuntimeError("Unknown controller command")
    return {"dispatched": True}


def main():
    prerequisites()
    if len(sys.argv) == 2 and sys.argv[1] == "agent-rpc":
        request = json.loads(sys.stdin.readline())
        print(json.dumps(rpc(request), ensure_ascii=False))
    elif len(sys.argv) == 2 and sys.argv[1] == "list":
        for item in windows():
            print(f"{item['id']}  {item['title']}")
    elif len(sys.argv) == 2 and sys.argv[1] == "permissions":
        print(f"X11 display: {os.environ['DISPLAY']}\nDesktop input: available")
    else:
        raise RuntimeError("Usage: python3 controller.py permissions | list | agent-rpc")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
