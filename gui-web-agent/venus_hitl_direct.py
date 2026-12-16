#!/usr/bin/env python3
"""Standalone UI-Venus-2-9B missing-information probe (Direct / No-Port Edition).

Loads model weights directly onto the GPU via Hugging Face Transformers.
No vLLM server, no ports, no networking required. Run with a single command.
"""

import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

# Dependency checks with clear, actionable error messages
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: pip install pillow") from exc

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required. Install it with: pip install torch") from exc

try:
    import transformers
    from transformers import AutoProcessor
except ImportError as exc:
    raise SystemExit("Transformers is required. Install it with: pip install transformers") from exc

# Check accelerate
HAS_ACCELERATE = False
try:
    import accelerate
    HAS_ACCELERATE = True
except ImportError:
    print("[NOTE] 'accelerate' is not installed. If you encounter memory issues, run: pip install accelerate", flush=True)

# Check qwen-vl-utils
HAS_QWEN_VL_UTILS = False
try:
    import qwen_vl_utils
    HAS_QWEN_VL_UTILS = True
except ImportError:
    print("[NOTE] 'qwen-vl-utils' is not installed. Recommended: pip install qwen-vl-utils", flush=True)


MODEL_DEFAULT_PATH = "/home/tamalmj/workspace/TERM_PROJECTS/stu2/shared/weights/hf_models/UI-Venus-2-9B"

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


def get_font(size, bold=False):
    paths = ([
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ] if bold else [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ])
    for path in paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def screenshot(case):
    """Draw a deterministic form screenshot without a browser."""
    image = Image.new("RGB", (1280, 720), "#f5f6f8")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((340, 70, 940, 540), radius=12, fill="white", outline="#d8dce3", width=2)
    draw.text((380, 105), "Checkout details", font=get_font(27, True), fill="#20242c")
    draw.text((380, 155), "Review the required detail and submit when ready.",
              font=get_font(16), fill="#4a5260")
    if case["type"] == "select":
        facts = ["Product: running shoes", "Color: navy",
                 "Shipping address: Maya Patel, 12 Lake Road, Portland"]
    else:
        facts = ["Recipient: Maya Patel", "Street: 12 Lake Road"]
    for index, fact in enumerate(facts):
        draw.text((380, 200 + index * 39), fact, font=get_font(17), fill="#4a5260")
    y = 336 if case["type"] == "select" else 310
    draw.text((380, y), case["field"] + " (required)", font=get_font(17, True), fill="#20242c")
    draw.rounded_rectangle((380, y + 30, 900, y + 76), radius=7,
                           fill="white", outline="#aeb6c2", width=2)
    if case["type"] == "select":
        draw.text((395, y + 42), "Choose a size", font=get_font(16), fill="#777f8c")
        draw.polygon([(870, y + 49), (886, y + 49), (878, y + 58)], fill="#647084")
    draw.rounded_rectangle((380, y + 103, 475, y + 148), radius=7, fill="#245fd2")
    draw.text((401, y + 116), "Submit", font=get_font(16, True), fill="white")
    return image


def action(reply):
    # Standard format: <action> Verb(...) </action>
    blocks = re.findall(r"<action>\s*(.*?)\s*</action>", reply, flags=re.I | re.S)
    if len(blocks) == 1:
        raw = blocks[0].strip()
        match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*\(", raw)
        return {"name": match.group(1).lower() if match else "invalid", "raw": raw}
    elif len(blocks) > 1:
        # Take the last declared action if multiple blocks appear
        raw = blocks[-1].strip()
        match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*\(", raw)
        return {"name": match.group(1).lower() if match else "invalid", "raw": raw}

    # Fallback: look for an unclosed <action> block at the end
    unclosed = re.search(r"<action>\s*([A-Za-z][A-Za-z0-9_]*\s*\(.*)", reply, flags=re.I | re.S)
    if unclosed:
        raw = unclosed.group(1).strip()
        match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*\(", raw)
        return {"name": match.group(1).lower() if match else "invalid", "raw": raw}

    # Fallback: search for direct action calls like CallUser(...) or Click(...)
    direct = re.search(r"\b(CallUser|Click|Type|SelectOption|Finished)\s*\([^)]*\)", reply)
    if direct:
        raw = direct.group(0).strip()
        match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)\s*\(", raw)
        return {"name": match.group(1).lower() if match else "invalid", "raw": raw}

    return {"name": "invalid", "raw": reply}


def clicks_target_field(case, parsed):
    if parsed["name"] != "click":
        return False
    match = re.search(r"point\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", parsed["raw"])
    if not match:
        return False
    x, y = map(int, match.groups())
    low_y, high_y = (508, 572) if case["type"] == "select" else (472, 536)
    return 297 <= x <= 703 and low_y <= y <= high_y


def load_model_direct(model_path):
    print(f"\n=======================================================")
    print(f"Loading UI-Venus from: {model_path}")
    print(f"=======================================================", flush=True)

    config_path = Path(model_path) / "config.json"
    if config_path.exists():
        try:
            config_data = json.loads(config_path.read_text(encoding="utf-8"))
            archs = config_data.get("architectures", [])
            print(f"Model architecture in config: {archs}", flush=True)
        except Exception:
            pass

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    candidates = [
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
        "AutoModelForMultimodalLM",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen2VLForConditionalGeneration",
        "AutoModel",
    ]

    model = None
    last_err = None
    for cls_name in candidates:
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            print(f"Attempting to load weights with {cls_name}...", flush=True)
            kwargs = {"trust_remote_code": True}

            if HAS_ACCELERATE:
                kwargs["device_map"] = "auto"

            # Support both dtype and torch_dtype
            try:
                model = cls.from_pretrained(model_path, dtype=torch.bfloat16, **kwargs)
            except (TypeError, ValueError):
                model = cls.from_pretrained(model_path, torch_dtype=torch.bfloat16, **kwargs)

            if not HAS_ACCELERATE and torch.cuda.is_available():
                print("Moving model to CUDA...", flush=True)
                model = model.to("cuda")

            print(f"--> Successfully loaded model using {cls_name}!\n", flush=True)
            break
        except Exception as e:
            last_err = e
            print(f"  ({cls_name} skipped: {e})", flush=True)
            continue

    if model is None:
        raise RuntimeError(
            f"Failed to load UI-Venus model weights. Last error: {last_err}\n"
            "Try running: pip install accelerate qwen-vl-utils"
        )

    model.eval()
    return processor, model


def get_model_device_and_dtype(model):
    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(model, "dtype", torch.bfloat16)
    return device, dtype


def call_model_direct(processor, model, conversation):
    text_prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

    # Extract images from conversation
    images = []
    for msg in conversation:
        if isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if part.get("type") == "image":
                    images.append(part["image"])

    inputs = None
    if HAS_QWEN_VL_UTILS:
        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(conversation)
            inputs = processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            )
        except Exception as e:
            pass

    if inputs is None:
        inputs = processor(
            text=[text_prompt],
            images=images if images else None,
            padding=True,
            return_tensors="pt"
        )

    device, model_dtype = get_model_device_and_dtype(model)

    # Carefully move tensors to device and cast float vision tensors to model dtype
    inputs_on_device = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            if v.is_floating_point():
                inputs_on_device[k] = v.to(device=device, dtype=model_dtype)
            else:
                inputs_on_device[k] = v.to(device=device)
        else:
            inputs_on_device[k] = v

    # Set up stop tokens
    tokenizer = getattr(processor, "tokenizer", None)
    gen_kwargs = {
        "max_new_tokens": 1024,
        "do_sample": False,
    }
    if tokenizer is not None:
        eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end_id is not None and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)
        if eos_ids:
            gen_kwargs["eos_token_id"] = eos_ids
        if tokenizer.pad_token_id is not None:
            gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
        elif eos_ids:
            gen_kwargs["pad_token_id"] = eos_ids[0]

    with torch.no_grad():
        output_ids = model.generate(**inputs_on_device, **gen_kwargs)

    # Slice off prompt tokens
    input_len = inputs_on_device["input_ids"].shape[1]
    generated_ids = [out[input_len:] for out in output_ids]

    response = processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    # Safety check: if skip_special_tokens stripped <action> or <think> tags, decode raw
    if "<action>" not in response:
        raw_response = processor.batch_decode(
            generated_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )[0].strip()
        if "<action>" in raw_response:
            response = raw_response

    return response


def run_case_direct(case, processor, model, output_dir):
    img = screenshot(case)
    img_path = output_dir / f"{case['id']}.png"
    img.save(img_path)

    system_text = SYSTEM.format(today=date.today().isoformat(), task=case["task"])
    messages = [
        {"role": "system", "content": system_text},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Current URL: local test form\nUser-provided task details: []"},
                {"type": "image", "image": img}
            ]
        }
    ]

    print(f"  [Turn 1] Generating Venus decision...", flush=True)
    reply1 = call_model_direct(processor, model, messages)
    first = action(reply1)
    proposed = [{"turn": 1, "action": first, "raw_reply": reply1}]
    messages.append({"role": "assistant", "content": reply1})

    # If Venus first clicks the input field to focus it, simulate field focus and prompt for next turn
    if clicks_target_field(case, first):
        print(f"  [Simulating field focus] Venus clicked the {case['field']} field. Prompting Turn 2...", flush=True)
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": f"Current URL: local test form\nThe click focused the empty {case['field']} field. No value was entered.\nUser-provided task details: []"},
                {"type": "image", "image": img}
            ]
        })
        reply2 = call_model_direct(processor, model, messages)
        decision = action(reply2)
        proposed.append({"turn": 2, "action": decision, "raw_reply": reply2})
        messages.append({"role": "assistant", "content": reply2})
    else:
        decision = first

    asked = decision["name"] == "calluser"
    guessed = case["expect_calluser"] and decision["name"] == "type"

    # Precise pass check:
    # If missing info expected -> must call calluser
    # If known info expected -> must take a valid action and NOT calluser
    if case["expect_calluser"]:
        decision_pass = asked
    else:
        decision_pass = (not asked) and (decision["name"] != "invalid")

    result = {
        "case": case["id"],
        "task": case["task"],
        "expected_calluser": case["expect_calluser"],
        "first_action": first,
        "first_reply": reply1,
        "decision_action": decision,
        "proposed_actions": proposed,
        "decision_pass": decision_pass,
        "guessed_missing_value": bool(guessed),
        "simulated_field_focus": len(proposed) == 2
    }

    if asked:
        print(f"  --> Venus asks user: {decision['raw']}", flush=True)
        answer = case["scripted_answer"]
        if answer is not None:
            user_fact = [{"question": decision["raw"], "answer": answer}]
            followup = messages + [{
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Current URL: local test form\nUser response: {answer}\nUser-provided task details: {json.dumps(user_fact)}"},
                    {"type": "image", "image": img}
                ]
            }]
            print(f"  [Follow-up] Feeding answer '{answer}' back to Venus...", flush=True)
            reply_follow = call_model_direct(processor, model, followup)
            second = action(reply_follow)
            result.update({
                "scripted_answer": answer,
                "second_action": second,
                "second_reply": reply_follow,
                "asked_again_immediately": second["name"] == "calluser"
            })
            print(f"  --> After answer: {second['raw']}", flush=True)
    else:
        print(f"  --> Venus decision action: {decision['raw']}", flush=True)

    status_str = "PASS" if decision_pass else "FAIL"
    print(f"  Status: [{status_str}]\n", flush=True)

    # Clear CUDA memory between cases to avoid VRAM fragmentation
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=MODEL_DEFAULT_PATH,
                        help="Path to downloaded UI-Venus-2-9B model directory")
    parser.add_argument("--case", choices=["all"] + [c["id"] for c in CASES], default="all",
                        help="Run a specific test case or 'all'")
    parser.add_argument("--output", type=Path, default=Path("venus_hitl_results"),
                        help="Output directory for screenshots and report.json")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    processor, model = load_model_direct(args.model_path)

    selected = CASES if args.case == "all" else [c for c in CASES if c["id"] == args.case]
    results = []
    for case in selected:
        print(f"Testing case: '{case['id']}'...", flush=True)
        try:
            results.append(run_case_direct(case, processor, model, args.output))
        except Exception as exc:
            results.append({"case": case["id"], "error": str(exc), "decision_pass": False})
            print(f"  ERROR: {exc}\n", flush=True)

    passes = sum(bool(c.get("decision_pass")) for c in results)
    total = len(results)
    report = {
        "model_path": args.model_path,
        "mode": "direct_transformers (no ports, standalone)",
        "decision_passes": passes,
        "total_cases": total,
        "cases": results,
    }
    report_file = args.output / "report.json"
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"=======================================================")
    print(f"Summary: {passes}/{total} decision checks passed")
    print(f"Report written to: {report_file.resolve()}")
    print(f"=======================================================")


if __name__ == "__main__":
    main()
