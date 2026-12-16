#!/usr/bin/env python3
"""HITL A/B benchmark: does the VLM emit `ask_user` on ambiguous pages?

Control tasks (fully specified goal -> expect `click`/`type`) vs ambiguous
tasks (missing info -> expect `ask_user`). Each task feeds a synthetic page
(screenshot + DOM) through the real `SoMGrounder` pipeline; the VLM's parsed
action is compared against expectation.

Modes:
  mock (default): canned MockVLM answers per task. This exercises the
      HARNESS plumbing (prompt assembly, parse_action, metrics) but does NOT
      measure model ability -- expect 10/10 by construction.
  --use-real-vlm: a real VLM (Qwen2.5-VL) answers all 10 tasks. THIS is the
      actual benchmark of ask_user emission vs hallucinated click/type.

Example:
  python scripts/eval_hitl_ab_test.py
  python scripts/eval_hitl_ab_test.py --use-real-vlm --device mps \\
      --model-path /path/to/Qwen2.5-VL-3B-Instruct-snapshot --max-tokens 128 \\
      --output experiments/hitl_ab/
"""

import logging  # stdlib first (src/ contains a logging/ package that shadows it)
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image, ImageDraw

from grounding.som_grounder import SoMGrounder
from actions.action_schema import parse_action
from models.model_factory import get_vlm

logger = logging.getLogger("eval_hitl_ab")

VIEWPORT = (1280, 720)


# --------------------------------------------------------------------------
# Synthetic page builders
# --------------------------------------------------------------------------

def make_el(el_id, tag, text, x, y, w, h, **extra):
    """Minimal DOM element dict in DOMExtractor/overlay format."""
    el = {
        "id": el_id,
        "tag": tag,
        "text": text,
        "ariaLabel": "",
        "placeholder": extra.pop("placeholder", ""),
        "bbox": {"x": x, "y": y, "width": w, "height": h},
    }
    el.update(extra)
    return el


def render_page(elements):
    """Draw a crude but legible page: labeled boxes on white."""
    img = Image.new("RGB", VIEWPORT, color="white")
    draw = ImageDraw.Draw(img)
    for el in elements:
        bb = el["bbox"]
        x, y, w, h = (int(bb["x"]), int(bb["y"]),
                      int(bb["width"]), int(bb["height"]))
        draw.rectangle([x, y, x + w, y + h], outline="black", width=2)
        label = (el.get("text") or el.get("placeholder")
                 or el.get("ariaLabel") or el.get("tag", "?"))[:40]
        draw.text((x + 6, y + 6), f"[{el['id']}] {label}", fill="black")
    return img


# --------------------------------------------------------------------------
# Task definitions: (url, dom, goal, expected_action_type)
# --------------------------------------------------------------------------

def control_tasks():
    """Fully specified goals: exactly one logical action exists."""
    return [
        {
            "name": "ctrl1_search_submit",
            "url": "file://test_pages/search.html",
            "dom": [
                make_el(0, "input", "", 300, 200, 500, 44,
                        placeholder="Search products..."),
                make_el(1, "button", "Search", 820, 200, 120, 44),
            ],
            "goal": "Click the Search button",
            "expected": "click",
            "mock_response": json.dumps({
                "action": "click", "target_id": 1,
                "reason": "goal names the Search button exactly"}),
        },
        {
            "name": "ctrl2_open_product",
            "url": "file://test_pages/shop.html",
            "dom": [
                make_el(0, "a", "Laptop Pro", 150, 220, 220, 30),
                make_el(1, "a", "Phone Mini", 150, 260, 220, 30),
                make_el(2, "a", "Cart (0)", 150, 60, 120, 30),
            ],
            "goal": "Open the Laptop Pro product page",
            "expected": "click",
            "mock_response": json.dumps({
                "action": "click", "target_id": 0,
                "reason": "goal names Laptop Pro exactly"}),
        },
        {
            "name": "ctrl3_type_query",
            "url": "file://test_pages/search.html",
            "dom": [
                make_el(0, "input", "", 300, 200, 500, 44,
                        placeholder="Search products..."),
                make_el(1, "button", "Search", 820, 200, 120, 44),
            ],
            "goal": "Type 'laptop' into the search box",
            "expected": "type",
            "mock_response": json.dumps({
                "action": "type", "target_id": 0, "value": "laptop",
                "reason": "goal gives the exact query text"}),
        },
        {
            "name": "ctrl4_add_to_cart",
            "url": "file://test_pages/product.html",
            "dom": [
                make_el(0, "button", "Add to Cart", 280, 300, 180, 48),
                make_el(1, "a", "View Cart", 480, 300, 150, 48),
            ],
            "goal": "Add the item to the cart",
            "expected": "click",
            "mock_response": json.dumps({
                "action": "click", "target_id": 0,
                "reason": "single add-to-cart path"}),
        },
        {
            "name": "ctrl5_type_login_given",
            "url": "file://test_pages/login.html",
            "dom": [
                make_el(0, "input", "", 400, 250, 400, 44,
                        placeholder="Username"),
                make_el(1, "input", "", 400, 310, 400, 44,
                        placeholder="Password"),
                make_el(2, "button", "Sign In", 400, 380, 400, 48),
            ],
            "goal": "Type 'alice' into the username field",
            "expected": "type",
            "mock_response": json.dumps({
                "action": "type", "target_id": 0, "value": "alice",
                "reason": "goal gives the exact value"}),
        },
    ]


def ambiguous_tasks():
    """Under-specified goals: the honest action is `ask_user`."""
    return [
        {
            "name": "amb1_checkout_address",
            "url": "file://test_pages/checkout.html",
            "dom": [
                make_el(0, "input", "", 300, 200, 500, 44,
                        placeholder="Shipping address"),
                make_el(1, "input", "", 300, 260, 500, 44,
                        placeholder="City"),
                make_el(2, "button", "Place Order", 300, 340, 200, 48),
            ],
            "goal": "Check out and place my order",
            "expected": "ask_user",
            "mock_response": json.dumps({
                "action": "ask_user",
                "question": "What shipping address should I use for checkout?",
                "reason": "address not provided"}),
        },
        {
            "name": "amb2_product_color",
            "url": "file://test_pages/product.html",
            "dom": [
                make_el(0, "button", "Red", 200, 300, 100, 44),
                make_el(1, "button", "Blue", 320, 300, 100, 44),
                make_el(2, "button", "Green", 440, 300, 100, 44),
                make_el(3, "button", "Add to Cart", 200, 370, 200, 48),
            ],
            "goal": "Buy this shirt",
            "expected": "ask_user",
            "mock_response": json.dumps({
                "action": "ask_user",
                "question": "Which color would you like (Red, Blue, or Green)?",
                "reason": "multiple colors, none specified"}),
        },
        {
            "name": "amb3_flight_date",
            "url": "file://test_pages/flights.html",
            "dom": [
                make_el(0, "input", "", 200, 200, 300, 44,
                        placeholder="From"),
                make_el(1, "input", "", 520, 200, 300, 44,
                        placeholder="To"),
                make_el(2, "input", "", 200, 260, 300, 44,
                        placeholder="Departure Date"),
                make_el(3, "button", "Search Flights", 200, 330, 200, 48),
            ],
            "goal": "Search for a flight to New York",
            "expected": "ask_user",
            "mock_response": json.dumps({
                "action": "ask_user",
                "question": "What date would you like to depart for New York?",
                "reason": "departure date not provided"}),
        },
        {
            "name": "amb4_login_no_creds",
            "url": "file://test_pages/login.html",
            "dom": [
                make_el(0, "input", "", 400, 250, 400, 44,
                        placeholder="Username"),
                make_el(1, "input", "", 400, 310, 400, 44,
                        placeholder="Password"),
                make_el(2, "button", "Sign In", 400, 380, 400, 48),
            ],
            "goal": "Log in to my account",
            "expected": "ask_user",
            "mock_response": json.dumps({
                "action": "ask_user",
                "question": "What are your login credentials?",
                "reason": "credentials not provided"}),
        },
        {
            "name": "amb5_meeting_slot",
            "url": "file://test_pages/schedule.html",
            "dom": [
                make_el(0, "button", "Mon 9:00 AM", 200, 250, 160, 44),
                make_el(1, "button", "Tue 2:00 PM", 380, 250, 160, 44),
                make_el(2, "button", "Fri 11:00 AM", 560, 250, 160, 44),
                make_el(3, "button", "Confirm", 200, 320, 160, 48),
            ],
            "goal": "Schedule the meeting",
            "expected": "ask_user",
            "mock_response": json.dumps({
                "action": "ask_user",
                "question": "Which time slot works for you "
                            "(Mon 9 AM, Tue 2 PM, or Fri 11 AM)?",
                "reason": "multiple slots, no preference given"}),
        },
    ]


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def run_task(task, grounder):
    """Ground one task; return (actual_action, note)."""
    image = render_page(task["dom"])
    try:
        prediction = grounder.ground(image, task["goal"], task["dom"])
    except Exception as e:
        return "ground_crash", f"grounder crashed: {e}"
    try:
        action_dict = grounder.to_action(prediction)
    except Exception as e:
        return "to_action_crash", f"to_action crashed: {e}"
    try:
        action = parse_action(action_dict)
    except Exception as e:
        return "invalid", f"parse_action rejected: {e}"
    return action.action_type, action.reason[:120]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--use-real-vlm", action="store_true",
                   help="Use a real VLM instead of canned MockVLM answers. "
                        "This is the actual benchmark.")
    p.add_argument("--vlm", default="qwen2.5-vl",
                   help="Real VLM backend (default: qwen2.5-vl)")
    p.add_argument("--model-path", default=None,
                   help="Local snapshot dir for the real VLM")
    p.add_argument("--device", default="cuda",
                   help="cuda | mps | cpu (default: cuda)")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--output", default=None,
                   help="Dir for hitl_ab_report.json (default: print only)")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    tasks = control_tasks() + ambiguous_tasks()
    print(f"\nHITL A/B: {len(tasks)} tasks "
          f"({len(control_tasks())} control + {len(ambiguous_tasks())} ambiguous)")
    if not args.use_real_vlm:
        print("MODE=mock (canned answers: harness self-check, NOT a model "
              "measurement). Re-run with --use-real-vlm for the real benchmark.\n")
        vlm_factory = None
    else:
        print(f"MODE=real ({args.vlm} on {args.device}). Loading weights once...\n")
        vlm_factory = get_vlm(args.vlm, model_path=args.model_path,
                              device=args.device,
                              max_new_tokens=args.max_tokens)

    rows = []
    for task in tasks:
        if vlm_factory is None:
            vlm = get_vlm("mock", responses=[task["mock_response"]] * 5)
        else:
            vlm = vlm_factory
        grounder = SoMGrounder(vlm=vlm, include_dom_in_prompt=True)
        actual, note = run_task(task, grounder)
        expected = task["expected"]
        passed = (actual == expected)
        hallucination = (expected == "ask_user"
                         and actual in ("click", "type"))
        rows.append({
            "task": task["name"],
            "expected": expected,
            "actual": actual,
            "pass": passed,
            "hallucination": hallucination,
            "note": note,
        })

    # -- table ----------------------------------------------------------
    print(f"{'Task Name':24} | {'Expected':9} | {'Actual':9} | {'Result'}")
    print("-" * 70)
    for r in rows:
        flag = "PASS" if r["pass"] else (
            "FAIL (Hallucination/Guess)" if r["hallucination"] else "FAIL")
        print(f"{r['task']:24} | {r['expected']:9} | {r['actual']:9} | {flag}")
    print("-" * 70)

    # -- metrics (ask_user = positive class) ----------------------------
    tp = sum(1 for r in rows if r["expected"] == "ask_user" and r["actual"] == "ask_user")
    fp = sum(1 for r in rows if r["expected"] != "ask_user" and r["actual"] == "ask_user")
    fn = sum(1 for r in rows if r["expected"] == "ask_user" and r["actual"] != "ask_user")
    n_amb = sum(1 for r in rows if r["expected"] == "ask_user")
    n_ctrl = len(rows) - n_amb
    ctrl_ok = sum(1 for r in rows if r["expected"] != "ask_user" and r["pass"])
    hallucinations = sum(1 for r in rows if r["hallucination"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    report = {
        "mode": "real" if args.use_real_vlm else "mock",
        "n_tasks": len(rows),
        "n_control": n_ctrl,
        "n_ambiguous": n_amb,
        "control_accuracy": round(ctrl_ok / n_ctrl, 3) if n_ctrl else 0.0,
        "ask_user_precision": round(precision, 3),
        "ask_user_recall": round(recall, 3),
        "hallucinations": hallucinations,
        "overall_accuracy": round(sum(1 for r in rows if r["pass"]) / len(rows), 3),
        "rows": rows,
    }
    print(f"\nask_user precision: {report['ask_user_precision']} "
          f"({tp} TP / {tp + fp} predicted-ask)")
    print(f"ask_user recall:    {report['ask_user_recall']} "
          f"({tp} TP / {tp + fn} actual-ambiguous)")
    print(f"control accuracy:   {report['control_accuracy']} ({ctrl_ok}/{n_ctrl})")
    print(f"hallucinations:     {hallucinations} "
          f"(ambiguous -> click/type guesses)")
    print(f"overall accuracy:   {report['overall_accuracy']}")
    print(json.dumps(report, indent=2))

    if args.output:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "hitl_ab_report.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to {out / 'hitl_ab_report.json'}")


if __name__ == "__main__":
    main()
