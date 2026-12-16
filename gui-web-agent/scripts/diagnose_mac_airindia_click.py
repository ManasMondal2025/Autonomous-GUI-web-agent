#!/usr/bin/env python3
"""Check one native One Way click in the attached ordinary Mac Chrome tab."""

import argparse
import logging  # Load stdlib logging before adding src/ to sys.path.
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.mac_venus import MacController, _screen_controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mac-window-id", type=int, required=True)
    args = parser.parse_args()
    controller = MacController(args.mac_window_id)
    controller.connect("https://www.airindia.com/en-in/book-flights/")

    with tempfile.TemporaryDirectory(prefix="venus-click-check-") as temp:
        initial = controller.request("inspect")
        initial_top = next((frame for frame in initial.get("frames", [])
                            if frame.get("frame") == 0), {})
        initial_labels = controller.request("query", {
            "selector": "label:has(input[name=main])"}).get("elements", [])
        one_way = next((item for item in initial_labels if item.get("text") == "One Way"), None)
        initial_checked = controller.request("query", {
            "selector": "input[name=main]:checked"}).get("elements", [])
        if not one_way or len(initial_checked) != 1:
            raise RuntimeError("Could not identify the current trip type")
        if abs(initial_checked[0]["rect"]["x"] - one_way["rect"]["x"]) < 10:
            controller.request("click", {
                "selector": "label:has(input[name=main]:not(:checked))",
                "document": initial_top.get("document")})
        baseline = controller.request("query", {
            "selector": "input[name=main]:checked"}).get("elements", [])
        if len(baseline) != 1 or abs(baseline[0]["rect"]["x"] - one_way["rect"]["x"]) < 10:
            raise RuntimeError("Could not set Round Trip as the diagnostic baseline")
        observed = controller.observe(Path(temp) / "before.png")
        inspected = controller.request("inspect")
        top = next((frame for frame in inspected.get("frames", [])
                    if frame.get("frame") == 0), {})
        labels = controller.request("query", {
            "selector": "label:has(input[name=main])"}).get("elements", [])
        target = next((item for item in labels if item.get("text") == "One Way"), None)
        if not target:
            raise RuntimeError("The Air India One Way radio label was not found")
        controls = _screen_controls(
            {"viewport": top.get("viewport"), "elements": [target]},
            observed["native_snapshot"])
        if len(controls) != 1:
            raise RuntimeError("The One Way radio label is outside the visible Chrome window")
        box = controls[0]["bbox"]
        x = box["x"] + box["width"] / 2
        y = box["y"] + box["height"] / 2
        controller.native("click", x=x, y=y, snapshot=observed["native_snapshot"])
        pointer = controller.native("pointer")
        windows = controller.native("windows")["windows"]
        chrome_active = any(item["id"] == controller.window_id and item["front"]
                            for item in windows)
        hovered = controller.request("query", {
            "selector": "label:has(input[name=main]):hover"}).get("elements", [])
        time.sleep(0.3)
        checked = controller.request("query", {
            "selector": "input[name=main]:checked"}).get("elements", [])

    selected_x = checked[0]["rect"]["x"] if len(checked) == 1 else None
    passed = selected_x is not None and abs(selected_x - target["rect"]["x"]) < 10
    bounds = observed["native_snapshot"]["bounds"]
    pointer_x = (pointer["x"] - bounds["x"]) / bounds["width"] * observed["viewport"]["width"]
    pointer_y = (pointer["y"] - bounds["y"]) / bounds["height"] * observed["viewport"]["height"]
    print(f"Native click: ({round(x)}, {round(y)}) screenshot pixels")
    print(f"Pointer after click: ({round(pointer_x)}, {round(pointer_y)}) screenshot pixels")
    print("Frontmost app after click:", pointer.get("frontmost_app") or "unknown")
    print("Chrome active after click:", "YES" if chrome_active else "NO")
    if "ax_hit" in pointer:
        print("macOS element under pointer:", pointer["ax_hit"])
    elif "ax_error" in pointer:
        print("macOS pointer hit-test error:", pointer["ax_error"])
    print("Chrome hovered:", ", ".join(item.get("text") or "(unnamed)" for item in hovered)
          or "no trip-type label")
    print("One Way selected:", "YES" if passed else "NO")
    if not passed:
        print("The click reached Chrome, but the form did not select One Way. "
              "The macOS hit-test identifies what was beneath the pointer.")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
