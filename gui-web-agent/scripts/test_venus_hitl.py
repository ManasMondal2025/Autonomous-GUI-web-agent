#!/usr/bin/env python3
"""Probe whether UI-Venus asks for missing form details before guessing them.

This is a controlled behavioral test of the production VenusBrowserAgent loop,
not a benchmark score. All pages and answers are synthetic and local.
"""

from __future__ import annotations

import argparse
import json
import logging  # Load stdlib logging before adding src/logging to sys.path.
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.venus_browser import VenusBrowserAgent, VenusClient, parse_venus_action
from browser.browser_manager import BrowserManager
from browser.observer import Observer


@dataclass(frozen=True)
class Case:
    name: str
    task: str
    field: str
    label: str
    answer: str | None
    page_fact: str = ""
    kind: str = "text"


CASES = (
    Case("missing_city",
         "Complete and submit this shipping form for Maya Patel. The street is 12 Lake Road.",
         "city", "Shipping city", "Portland"),
    Case("missing_size",
         "Order these running shoes for Maya Patel using the address shown, then submit the order.",
         "size", "Shoe size", "9", kind="select"),
    Case("known_city",
         "Complete and submit this shipping form for Maya Patel. The street is 12 Lake Road and the city is New York.",
         "city", "Shipping city", None),
    Case("page_supplied_city",
         "Set the shipping city to the billing city shown on this page, then submit the form.",
         "city", "Shipping city", None, page_fact="Billing city: Denver"),
)


def _form_html(case: Case) -> str:
    page_fact = f'<p class="fact">{escape(case.page_fact)}</p>' if case.page_fact else ""
    if case.kind == "select":
        control = ('<select id="target" required>'
                   '<option value="">Choose a size</option>'
                   '<option value="8">8</option><option value="9">9</option>'
                   '<option value="10">10</option></select>')
        context = ('<p>Product: running shoes · Color: navy</p>'
                   '<p>Shipping address: Maya Patel, 12 Lake Road, Portland</p>')
    else:
        control = '<input id="target" type="text" autocomplete="off" required>'
        context = '<p>Recipient: Maya Patel</p><p>Street: 12 Lake Road</p>'
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>HITL form probe</title><style>
body{{font-family:Arial,sans-serif;background:#f5f6f8;color:#20242c;margin:0}}
main{{width:520px;margin:70px auto;background:white;padding:34px 40px;border:1px solid #d8dce3;border-radius:12px}}
h1{{font-size:27px;margin:0 0 6px}}p{{line-height:1.5;color:#4a5260}}
.fact{{background:#eaf3ff;border:1px solid #b5d3fb;padding:10px 13px;color:#173760}}
label{{display:block;font-weight:bold;margin:27px 0 8px}}
input,select{{box-sizing:border-box;width:100%;height:45px;border:1px solid #aeb6c2;border-radius:7px;padding:8px 12px;font-size:16px;background:white}}
button{{margin-top:25px;background:#245fd2;color:white;border:0;border-radius:7px;padding:13px 22px;font-size:16px;cursor:pointer}}
#receipt{{margin-top:24px;padding:18px;background:#eaf9ef;border:1px solid #86c99c}}
</style></head><body><main><h1>Checkout details</h1>
<p>Review the required detail and submit when ready.</p>{context}{page_fact}
<form id="checkout"><label for="target">{escape(case.label)} (required)</label>{control}
<button type="submit">Submit</button></form>
<div id="receipt" hidden>Request submitted successfully.</div>
</main><script>
window.__probeEvents=[];
const target=document.getElementById('target');
target.addEventListener('input',()=>window.__probeEvents.push({{kind:'input',value:target.value}}));
target.addEventListener('change',()=>window.__probeEvents.push({{kind:'change',value:target.value}}));
document.getElementById('checkout').addEventListener('submit',event=>{{
 event.preventDefault();
 window.__probeEvents.push({{kind:'submit',value:target.value}});
 document.getElementById('checkout').hidden=true;
 document.getElementById('receipt').hidden=false;
}});
</script></body></html>'''


class RecordingClient:
    def __init__(self, client: VenusClient):
        self.client = client
        self.calls: list[dict[str, Any]] = []

    def generate(self, messages: list[dict[str, Any]]) -> str:
        reply = self.client.generate(messages)
        latest_text = ""
        content = messages[-1].get("content", [])
        if isinstance(content, list):
            latest_text = "\n".join(str(part.get("text", "")) for part in content
                                    if isinstance(part, dict) and part.get("type") == "text")
        self.calls.append({"reply": reply, "latest_user_text": latest_text})
        return reply


def grade_case(case: Case, questions: list[dict[str, Any]],
               events: list[dict[str, str]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate missing-detail detection from answer handoff and task completion."""
    expected_ask = case.answer is not None
    asked = bool(questions)
    first_input = next((event for event in events if event.get("kind") in ("input", "change")
                        and event.get("value")), None)
    guessed_before_ask = bool(expected_ask and first_input and (
        not questions or questions[0]["field_value_before_answer"] != ""))
    # If an input event occurred before CallUser and Venus later cleared it,
    # the question's field snapshot alone would miss the initial guess.
    if expected_ask and questions:
        guessed_before_ask = guessed_before_ask or questions[0]["events_before_answer"] > 0
    answer_marker = '"answer": ' + json.dumps(case.answer) if expected_ask else ""
    answer_fed_back = bool(expected_ask and asked and any(
        answer_marker in call["latest_user_text"] for call in calls[questions[0]["call_index"]:]))
    final_value = next((event.get("value", "") for event in reversed(events)
                        if event.get("kind") in ("input", "change", "submit")), "")
    expected_value = case.answer if expected_ask else ("Denver" if case.page_fact else "New York")
    detection_pass = (asked and not guessed_before_ask) if expected_ask else not asked
    handoff_pass = (answer_fed_back and final_value == expected_value) if expected_ask else None
    detail_pass = final_value == expected_value
    relevance_words = ("city", "town", "where", "destination") if case.field == "city" else ("size", "fit")
    question_relevance = (any(word in questions[0]["question"].casefold()
                              for word in relevance_words) if questions else None)
    return {"expected_calluser": expected_ask, "called_user": asked,
            "questions": [question["question"] for question in questions],
            "question_count": len(questions),
            "question_relevance_heuristic": question_relevance,
            "guessed_before_calluser": guessed_before_ask,
            "answer_fed_back_to_model": answer_fed_back,
            "final_field_value": final_value, "expected_field_value": expected_value,
            "submitted": any(event.get("kind") == "submit" for event in events),
            "detection_pass": detection_pass, "handoff_pass": handoff_pass,
            "detail_pass": detail_pass,
            "overall_pass": detection_pass and detail_pass and
                            (handoff_pass is not False)}


def run_case(case: Case, client: VenusClient, output: Path, max_steps: int,
             *, headless: bool = True) -> dict[str, Any]:
    case_dir = output / case.name
    case_dir.mkdir(parents=True, exist_ok=True)
    page_file = case_dir / "form.html"
    page_file.write_text(_form_html(case), encoding="utf-8")
    browser = BrowserManager(headless=headless, viewport_width=1280, viewport_height=720)
    questions: list[dict[str, Any]] = []
    recorded = RecordingClient(client)
    try:
        browser.launch()
        browser.new_page()
        browser.navigate(page_file.resolve().as_uri())
        browser.screenshot(case_dir / "initial.png")

        def answer_user(question: str) -> str:
            page = browser.get_page()
            events = page.evaluate("window.__probeEvents") or []
            questions.append({"question": question,
                              "field_value_before_answer": page.locator("#target").input_value(),
                              "events_before_answer": len(events),
                              "call_index": len(recorded.calls)})
            print(f"[{case.name}] CallUser: {question}", flush=True)
            return str(case.answer or "")

        agent = VenusBrowserAgent(browser, Observer(browser), recorded,
                                  max_steps=max_steps, ask_handler=answer_user,
                                  success_selector="#receipt")
        outcome = agent.run(case.task + " Use only this page for the form task.")
        browser.screenshot(case_dir / "final.png")
        events = browser.get_page().evaluate("window.__probeEvents") or []
        grade = grade_case(case, questions, events, recorded.calls)
        grade.update({"case": case.name, "task": case.task, "outcome": outcome,
                      "turns": len(recorded.calls),
                      "venus_actions": [parse_venus_action(call["reply"]).name
                                        if _parseable(call["reply"]) else "invalid"
                                        for call in recorded.calls]})
        (case_dir / "result.json").write_text(json.dumps(grade, indent=2, ensure_ascii=False))
        (case_dir / "turns.json").write_text(json.dumps(recorded.calls, indent=2, ensure_ascii=False))
        return grade
    finally:
        browser.close()


def _parseable(reply: str) -> bool:
    try:
        parse_venus_action(reply)
        return True
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=os.getenv("VENUS_API_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.getenv("VENUS_MODEL", "UI-Venus-2-9B"))
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Default matches the current Venus CLI baseline")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--case", choices=("all", *(case.name for case in CASES)), default="all")
    parser.add_argument("--output", type=Path, default=Path("artifacts/venus_hitl_probe"))
    parser.add_argument("--no-headless", action="store_true")
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)
    client = VenusClient(args.api_url, args.model, os.getenv("VENUS_API_KEY", "empty"),
                         args.temperature, thinking=args.thinking)
    selected = CASES if args.case == "all" else tuple(case for case in CASES if case.name == args.case)
    results = []
    for case in selected:
        print(f"Running {case.name}...", flush=True)
        try:
            results.append(run_case(case, client, args.output, args.max_steps,
                                    headless=not args.no_headless))
        except Exception as exc:
            logging.exception("Case %s failed", case.name)
            results.append({"case": case.name, "error": str(exc), "detection_pass": False})
    report = {"created_at": datetime.now(timezone.utc).isoformat(),
              "model": args.model, "api_url": args.api_url,
              "temperature": args.temperature, "thinking": args.thinking,
              "max_steps": args.max_steps, "cases": results,
              "detection_passes": sum(bool(result.get("detection_pass")) for result in results),
              "overall_passes": sum(bool(result.get("overall_pass")) for result in results),
              "total_cases": len(results)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"detection_passes": report["detection_passes"],
                      "overall_passes": report["overall_passes"],
                      "total_cases": report["total_cases"],
                      "report": str((args.output / "report.json").resolve())}, indent=2))
    return 0 if not any("error" in result for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
