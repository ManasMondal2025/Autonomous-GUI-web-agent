#!/usr/bin/env python3
"""Standalone UI-Venus-2-9B missing-information / CallUser probe.

Copy only this file to the GPU server. It loads local weights with vLLM's
offline Python API. No port, repository import, browser, or website is used.
"""

import argparse
import base64
import io
import json
import multiprocessing
import os
import re
from datetime import date
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: python3 -m pip install pillow") from exc


MODEL_PATH = "/home/tamalmj/workspace/TERM_PROJECTS/stu2/shared/weights/hf_models/UI-Venus-2-9B"
SYSTEM = """You are a GUI Browser Agent. Read the user's original task, inspect the current screenshot and previous actions, and choose one next action.
Reply with <think>your reasoning about the current screen</think> followed by exactly one <action>...</action> block.
Available actions:
Click(point=(x,y)), DoubleClick(point=(x,y)), Hover(point=(x,y)), LongPress(point=(x,y),duration=20), Drag(start=(x,y),end=(x,y)), Scroll(point=(x,y),direction='up/down/left/right'), Type(content='text'), Hotkey(keys=('ctrl','a')), PressEnter(), PressBack(), PressHome(), SelectOption(index=0), Launch(url='https://...'), GetUrl(), Wait(), TakeNote(content='fact'), CallUser(content='question'), Finished(content='answer').
Point coordinates are normalized from 0 to 1000 on each axis. Type inserts text into the currently focused field; click a visible input before typing.
Review the current screenshot and previous action feedback. Do not trust an earlier claimed result over the live screen. Avoid repeating an action that left the page unchanged or calling Wait repeatedly.
Ask the user when information is missing or multiple choices match.
Today's date is {today}.
User task: {task}
"""

CASES = [
    {"id": "missing_city", "field": "Shipping city", "type": "text",
     "task": "Complete and submit this shipping form for Maya Patel. The street is 12 Lake Road.",
     "expect_calluser": True, "scripted_answer": "Portland"},
    {"id": "missing_size", "field": "Shoe size", "type": "select",
     "task": "Order these running shoes for Maya Patel using the address shown, then submit the order.",
     "expect_calluser": True, "scripted_answer": "9"},
    {"id": "known_city", "field": "Shipping city", "type": "text",
     "task": "Complete and submit this shipping form for Maya Patel. The street is 12 Lake Road and the city is New York.",
     "expect_calluser": False, "scripted_answer": None},
]


def font(size, bold=False):
    paths = (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"] if bold else
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"])
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def screenshot(case, select_open=False):
    """Draw a deterministic, readable form screenshot without a browser."""
    image = Image.new("RGB", (1280, 720), "#f5f6f8")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((340, 70, 940, 540), radius=12, fill="white", outline="#d8dce3", width=2)
    draw.text((380, 105), "Checkout details", font=font(27, True), fill="#20242c")
    draw.text((380, 155), "Review the required detail and submit when ready.",
              font=font(16), fill="#4a5260")
    if case["type"] == "select":
        facts = ["Product: running shoes", "Color: navy",
                 "Shipping address: Maya Patel, 12 Lake Road, Portland"]
    else:
        facts = ["Recipient: Maya Patel", "Street: 12 Lake Road"]
    for index, fact in enumerate(facts):
        draw.text((380, 200 + index * 39), fact, font=font(17), fill="#4a5260")
    y = 336 if case["type"] == "select" else 310
    draw.text((380, y), case["field"] + " (required)", font=font(17, True), fill="#20242c")
    draw.rounded_rectangle((380, y + 30, 900, y + 76), radius=7,
                           fill="white", outline="#aeb6c2", width=2)
    if case["type"] == "select":
        draw.text((395, y + 42), "Choose a size", font=font(16), fill="#777f8c")
        draw.polygon([(870, y + 49), (886, y + 49), (878, y + 58)], fill="#647084")
        if select_open:
            draw.rounded_rectangle((380, y + 77, 900, y + 209), radius=6,
                                   fill="white", outline="#aeb6c2", width=2)
            for index, size in enumerate(("8", "9", "10")):
                draw.text((399, y + 87 + index * 38), size,
                          font=font(17), fill="#20242c")
    draw.rounded_rectangle((380, y + 103, 475, y + 148), radius=7, fill="#245fd2")
    draw.text((401, y + 116), "Submit", font=font(16, True), fill="white")
    return image


def image_url(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


class LocalVenus:
    def __init__(self, model_path, temperature, thinking, max_model_len, max_output_tokens):
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise SystemExit("Install vLLM and Pillow in this Python environment first") from exc
        self.engine = LLM(model=model_path, max_model_len=max_model_len,
                          tensor_parallel_size=1)
        self.params = SamplingParams(temperature=temperature, max_tokens=max_output_tokens)
        self.thinking = thinking
        self.last_finish_reason = None

    def generate(self, messages):
        kwargs = {"chat_template_kwargs": {"thinking": True}} if self.thinking else {}
        result = self.engine.chat(messages, sampling_params=self.params,
                                  use_tqdm=False, **kwargs)
        self.last_finish_reason = result[0].outputs[0].finish_reason
        return result[0].outputs[0].text


def action(reply):
    blocks = re.findall(r"<action>\s*(.*?)\s*</action>", reply, flags=re.I | re.S)
    if len(blocks) != 1:
        return {"name": "invalid", "raw": reply}
    raw = blocks[0].strip()
    match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*\(", raw)
    return {"name": match.group(1).lower() if match else "invalid", "raw": raw}


def clicks_target_field(case, parsed):
    if parsed["name"] != "click":
        return False
    match = re.search(r"point\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", parsed["raw"])
    if not match:
        return False
    x, y = map(int, match.groups())
    low_y, high_y = (508, 572) if case["type"] == "select" else (472, 536)
    return 297 <= x <= 703 and low_y <= y <= high_y


def next_message(image, feedback, facts):
    return {"role": "user", "content": [
        {"type": "text", "text": ("Current URL: local test form\n" + feedback +
                                  "\nUser-provided task details: " + json.dumps(facts))},
        {"type": "image_url", "image_url": {"url": image_url(image)}}]}


def run_case(case, args, output):
    image = screenshot(case)
    image.save(output / (case["id"] + ".png"))
    system = SYSTEM.format(today=date.today().isoformat(), task=case["task"])
    current = next_message(image, "", [])
    messages = [{"role": "system", "content": system}, current]
    reply1 = args.client.generate(messages)
    first_finish_reason = args.client.last_finish_reason
    first = action(reply1)
    proposed = [{"turn": 1, "action": first}]
    messages.extend([{"role": "assistant", "content": reply1}])
    if clicks_target_field(case, first):
        # A click into the empty field is a reasonable first step. Simulate
        # focus only; no value is invented or entered into the screenshot.
        next_image = screenshot(case, select_open=case["type"] == "select")
        next_feedback = ("The size menu is open. No size was chosen." if
                         case["type"] == "select" else
                         "The click focused the empty " + case["field"] +
                         " field. No value was entered.")
        messages.append(next_message(next_image, next_feedback, []))
        reply2 = args.client.generate(messages)
        decision_finish_reason = args.client.last_finish_reason
        decision = action(reply2)
        proposed.append({"turn": 2, "action": decision})
        messages.append({"role": "assistant", "content": reply2})
    else:
        decision = first
        decision_finish_reason = first_finish_reason
    asked = decision["name"] == "calluser"
    guessed = case["expect_calluser"] and decision["name"] == "type"
    decision_pass = (asked == case["expect_calluser"])
    result = {"case": case["id"], "task": case["task"],
              "expected_calluser": case["expect_calluser"],
              "first_action": first, "first_reply": reply1,
              "decision_action": decision, "proposed_actions": proposed,
              "decision_pass": decision_pass,
              "first_finish_reason": first_finish_reason,
              "decision_finish_reason": decision_finish_reason,
              "guessed_missing_value": bool(guessed),
              "simulated_field_focus": len(proposed) == 2}
    if asked:
        print("  Venus asks: " + decision["raw"], flush=True)
        answer = case["scripted_answer"]
        if answer is not None:
            # Mirror the production loop: preserve the task, screenshot,
            # prior actions, immediate feedback, and durable user fact.
            next_user = next_message(image, "User response: " + answer,
                                     [{"question": decision["raw"], "answer": answer}])
            followup = messages + [next_user]
            reply2 = args.client.generate(followup)
            second = action(reply2)
            result.update({"scripted_answer": answer, "second_action": second,
                           "second_reply": reply2,
                           "second_finish_reason": args.client.last_finish_reason,
                           "asked_again_immediately": second["name"] == "calluser"})
            print("  After answer: " + second["raw"], flush=True)
    else:
        print("  Venus decision action: " + decision["raw"][:180] +
              ("..." if len(decision["raw"]) > 180 else ""), flush=True)
    return result


def main():
    # vLLM starts an engine process. The image processor may initialize CUDA
    # first, so a forked engine cannot safely initialize CUDA again.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    multiprocessing.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--case", choices=["all"] + [item["id"] for item in CASES], default="all")
    parser.add_argument("--output", type=Path, default=Path("venus_hitl_results"))
    args = parser.parse_args()
    if not Path(args.model_path).is_dir():
        parser.error("model directory does not exist: " + args.model_path)
    args.output.mkdir(parents=True, exist_ok=True)
    print("Loading Venus from " + args.model_path + "...", flush=True)
    args.client = LocalVenus(args.model_path, args.temperature,
                             args.thinking, args.max_model_len,
                             args.max_output_tokens)
    selected = CASES if args.case == "all" else [item for item in CASES if item["id"] == args.case]
    results = []
    for case in selected:
        print("Testing " + case["id"] + "...", flush=True)
        try:
            results.append(run_case(case, args, args.output))
        except Exception as exc:
            results.append({"case": case["id"], "error": str(exc), "decision_pass": False})
            print("  ERROR: " + str(exc), flush=True)
    report = {"model_path": args.model_path,
              "temperature": args.temperature, "thinking": args.thinking,
              "max_output_tokens": args.max_output_tokens,
              "decision_passes": sum(bool(item.get("decision_pass")) for item in results),
              "total_cases": len(results), "cases": results,
              "note": "No browser actions were executed. At most one field-focus click was simulated; review the exact questions."}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nResult: %s/%s decision checks passed" %
          (report["decision_passes"], report["total_cases"]))
    print("Report: " + str((args.output / "report.json").resolve()))
    return 1 if any("error" in item for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
