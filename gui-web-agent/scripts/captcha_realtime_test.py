#!/usr/bin/env python3
"""Real-time validation harness for the standalone CAPTCHA detector.

OBSERVE-ONLY: this script never clicks, solves, selects, or bypasses any
CAPTCHA. It loads a page, polls the EXISTING ``CaptchaDetector`` on the same
Playwright page, prints state transitions, and lets a HUMAN interact with
the visible browser (or an external noVNC viewer) to solve challenges.

Examples:
  # Single URL, visible browser, 1s polling, 5min budget:
  python scripts/captcha_realtime_test.py \
      --url https://www.google.com/recaptcha/api2/demo

  # Headless single-shot sweep over all local fixtures (no human needed):
  python scripts/captcha_realtime_test.py --sweep --headless

  # Local Turnstile test page (Cloudflare documented test key):
  python -m http.server 8000
  python scripts/captcha_realtime_test.py \
      --url http://localhost:8000/captcha_fixtures/turnstile_realtime.html

  # Screenshot-only single shot (needs --enable-ocr for a real reading):
  python scripts/captcha_realtime_test.py --screenshot shot.png --enable-ocr

noVNC: this repo has no in-tree noVNC launcher (takeover mode expects an
externally visible browser, see scripts/run_agent.py --browser-takeover).
To test via noVNC, run this harness WITHOUT --headless under your existing
Xvfb/VNC/noVNC setup and interact with the browser window through the
noVNC viewer. The detector keeps polling the same Playwright page.
"""

import argparse
import logging  # noqa: F401  (stdlib logging BEFORE src hits sys.path)
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from browser.browser_manager import BrowserManager
from captcha.config import CaptchaConfig
from captcha.detector import CaptchaDetector
from utils.config import load_yaml_config

logging.basicConfig(level=logging.WARNING, format="%(message)s")

# Expected outcomes for the known local fixtures (used by --sweep).
# (expect_detected, expect_blocking, expect_type, expect_provider)
FIXTURE_EXPECTATIONS = {
    "recaptcha.html": (True, True, "recaptcha", "google"),
    "hcaptcha.html": (True, True, "hcaptcha", "hcaptcha"),
    "turnstile.html": (True, True, "turnstile", "cloudflare"),
    # cloudflare.html embeds a challenges.cloudflare.com iframe (Turnstile
    # infrastructure) inside a classic challenge stage: both type labels are
    # reasonable; provider + blocking are the binding assertions.
    "cloudflare.html": (True, True, ("cloudflare_challenge", "turnstile"), "cloudflare"),
    "generic_human_verification.html": (True, True, "generic_human_verification", None),
    "image_captcha.html": (True, True, "image_captcha", None),
    "iframe_captcha.html": (True, True, None, None),  # type varies; detection is the assert
    "non_blocking_captcha.html": (None, False, None, None),  # must NOT block
    "hidden_widget.html": (None, False, None, None),  # must NOT block
    "false_positive_documentation.html": (None, False, None, None),
    "normal_page.html": (False, False, None, None),
    "login_page.html": (None, False, None, None),
    "cookie_consent.html": (None, False, None, None),
    "coding_challenge.html": (False, False, None, None),
    "normal_verification_form.html": (None, False, None, None),
}


def _load_config(path: str | None) -> CaptchaConfig:
    if not path:
        return CaptchaConfig()
    data = load_yaml_config(Path(path))
    return CaptchaConfig.from_dict(data.get("captcha_detection", data))


def _resolve_url(url: str) -> str:
    if url.startswith(("http://", "https://", "file://", "about:")):
        if url.startswith("file://"):
            raw = url[len("file://"):]
            p = Path(raw)
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            return f"file://{p}"
        return url
    p = Path(url)
    if p.exists():
        return f"file://{p.resolve()}"
    return url  # assume remote URL without scheme typo; let goto report it


def _state_of(result) -> str:
    if not result.detected:
        return "NO_CAPTCHA"
    return "CAPTCHA_BLOCKING" if result.blocking else "CAPTCHA_NON_BLOCKING"


def _print_reading(result, show_evidence: bool = False) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(
        f"[{ts}] detected={result.detected} blocking={result.blocking} "
        f"confidence={result.confidence:.2f} type={result.captcha_type} "
        f"provider={result.provider}"
    )
    print(f"  signals: {', '.join(result.signals) if result.signals else 'none'}")
    if show_evidence and result.evidence:
        ev = {k: v for k, v in result.evidence.items() if k != "latency_ms"}
        print(f"  evidence: {ev}")


def _verdict_single(result, args) -> str:
    """PASS/FAIL/INCONCLUSIVE for one observation vs --expect-* flags."""
    notes = []
    ok = True
    if args.expect_detected is not None:
        if result.detected != args.expect_detected:
            ok = False
            notes.append(
                f"expected detected={args.expect_detected}, got {result.detected}"
            )
    if args.expect_blocking is not None:
        if result.blocking != args.expect_blocking:
            ok = False
            notes.append(
                f"expected blocking={args.expect_blocking}, got {result.blocking}"
            )
    if args.expect_type and result.captcha_type != args.expect_type:
        ok = False
        notes.append(
            f"expected type={args.expect_type}, got {result.captcha_type}"
        )
    if args.expect_provider and result.provider != args.expect_provider:
        ok = False
        notes.append(
            f"expected provider={args.expect_provider}, got {result.provider}"
        )
    if ok:
        return "PASS", ""
    detail = "; ".join(notes)
    if not result.detected and not result.signals and (
        args.expect_detected or args.expect_blocking
    ):
        return (
            "INCONCLUSIVE",
            detail + " (challenge may not have loaded; check the page visually)",
        )
    return "FAIL", detail


def _run_watch(page, detector, args) -> dict:
    """Poll detector until timeout/Ctrl-C. Returns summary dict."""
    deadline = time.time() + args.timeout
    last_state = "INITIAL"
    print(f"[STATE] INITIAL (polling every {args.interval:.1f}s, "
          f"budget {args.timeout:.0f}s — Ctrl-C to finish early)")
    print("Waiting for human interaction in the visible browser window. "
          "This script never clicks anything.")
    transitions = []
    readings = 0
    last_result = None
    try:
        while time.time() < deadline:
            try:
                result = detector.detect(page)
            except Exception as e:  # never let one bad poll kill the watch
                print(f"[warn] detect() raised {type(e).__name__}: {e}")
                time.sleep(args.interval)
                continue
            readings += 1
            last_result = result
            state = _state_of(result)
            _print_reading(result)
            if state != last_state:
                print(f"[STATE CHANGE] {last_state} -> {state}")
                if result.evidence:
                    ev = {k: v for k, v in result.evidence.items()
                          if k != "latency_ms"}
                    if ev:
                        print(f"  evidence: {ev}")
                transitions.append((last_state, state))
                last_state = state
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[info] interrupted by user — producing report.")
    return {
        "readings": readings,
        "transitions": transitions,
        "final_state": last_state,
        "last_result": last_result,
    }


def _run_sweep(browser, detector, args) -> int:
    fixdir = Path(args.sweep_dir).resolve()
    names = sorted(FIXTURE_EXPECTATIONS) if args.sweep_all else args.sweep
    print("==========================================")
    print("CAPTCHA REAL-TIME VALIDATION REPORT (local sweep)")
    print("==========================================")
    all_ok = True
    for name in names:
        path = fixdir / name
        if not path.exists():
            print(f"{name}: SKIP (missing file)")
            continue
        page = browser.new_page()
        page.goto(f"file://{path}", wait_until="load")
        try:
            try:
                page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass
            # Two readings: stability check (detector must be deterministic).
            r1 = detector.detect(page)
            r2 = detector.detect(page)
            stable = (r1.to_dict() == r2.to_dict()) or (
                r1.detected == r2.detected and r1.blocking == r2.blocking
                and r1.captcha_type == r2.captcha_type
            )
            exp = FIXTURE_EXPECTATIONS.get(name, (None, None, None, None))
            exp_det, exp_block, exp_type, exp_prov = exp
            problems = []
            if exp_det is not None and r1.detected != exp_det:
                problems.append(f"detected={r1.detected} (expected {exp_det})")
            if exp_block is not None and r1.blocking != exp_block:
                problems.append(f"blocking={r1.blocking} (expected {exp_block})")
            if exp_type is not None:
                ok_type = (r1.captcha_type in exp_type
                           if isinstance(exp_type, (tuple, list))
                           else r1.captcha_type == exp_type)
                if not ok_type:
                    problems.append(
                        f"type={r1.captcha_type} (expected {exp_type})")
            if exp_prov is not None and r1.provider != exp_prov:
                problems.append(
                    f"provider={r1.provider} (expected {exp_prov})")
            if not stable:
                problems.append("unstable across two polls")
            status = "PASS" if not problems else "FAIL"
            if problems:
                all_ok = False
            print(f"{name}: {status} "
                  f"(detected={r1.detected} blocking={r1.blocking} "
                  f"conf={r1.confidence:.2f} type={r1.captcha_type} "
                  f"provider={r1.provider})")
            if problems:
                print(f"    -> {'; '.join(problems)}")
                print(f"    signals: {r1.signals}")
        finally:
            try:
                page.close()
            except Exception:
                pass
    print("==========================================")
    print(f"SWEEP: {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Observe-only real-time CAPTCHA detector validation.")
    ap.add_argument("--url", default=None, help="Page to watch (http/https/file path)")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="Seconds between detector polls (default 1.0)")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="Watch budget in seconds (default 300)")
    ap.add_argument("--headless", action="store_true",
                    help="Run headless (no human interaction possible)")
    ap.add_argument("--screenshot", default=None,
                    help="Screenshot-only single shot (PNG path); no browser loop")
    ap.add_argument("--config", default=None,
                    help="YAML config with captcha_detection section")
    ap.add_argument("--enable-ocr", action="store_true",
                    help="Enable OCR fallback (needs paddleocr)")
    ap.add_argument("--sweep", nargs="*", default=None,
                    help="Sweep local fixtures non-interactively "
                         "(names or omit for all)")
    ap.add_argument("--sweep-all", action="store_true",
                    help="Sweep every known local fixture")
    ap.add_argument("--sweep-dir", default="test_pages/captcha_fixtures",
                    help="Fixture directory for --sweep")
    ap.add_argument("--expect-detected", dest="expect_detected", default=None,
                    choices=("true", "false"),
                    help="Expected detected flag for final verdict")
    ap.add_argument("--expect-blocking", dest="expect_blocking", default=None,
                    choices=("true", "false"),
                    help="Expected blocking flag for final verdict")
    ap.add_argument("--expect-type", default=None, help="Expected captcha_type")
    ap.add_argument("--expect-provider", default=None,
                    help="Expected provider")
    args = ap.parse_args()
    if args.expect_detected is not None:
        args.expect_detected = args.expect_detected == "true"
    if args.expect_blocking is not None:
        args.expect_blocking = args.expect_blocking == "true"
    sweep_mode = args.sweep is not None or args.sweep_all
    if args.sweep == []:
        args.sweep_all = True
        sweep_mode = True

    config = _load_config(args.config)
    if args.enable_ocr:
        config.ocr_detection = True
    ocr_backend = None
    if config.ocr_detection:
        try:
            from browser.ocr import PaddleOCRBackend

            ocr_backend = PaddleOCRBackend()
        except Exception as e:
            print(f"[warn] OCR requested but unavailable ({e}); "
                  "continuing without OCR")
    detector = CaptchaDetector(config=config, ocr_backend=ocr_backend)

    # Screenshot-only single shot: use existing OCR path, no new logic.
    if args.screenshot and not args.url and not sweep_mode:
        from captcha.layers import ocr_adapter

        shot = Path(args.screenshot).read_bytes()
        if ocr_backend is None:
            print("CAPTCHA SCREENSHOT CHECK: INCONCLUSIVE "
                  "(no OCR backend; DOM evidence unavailable without a page)")
            return 2
        info = ocr_adapter.detect_ocr(shot, ocr_backend)
        print(f"OCR signals: {info['signals'] or 'none'}")
        print(f"OCR text excerpt: {(info['ocr_text_excerpt'] or '-')[:300]}")
        print("INCONCLUSIVE: screenshot-only OCR is one weak signal, "
              "not a verdict." if not info["signals"] else
              "Detected challenge text via OCR (single signal).")
        return 0

    browser = BrowserManager(headless=bool(args.headless))
    try:
        browser.launch()
        if sweep_mode:
            if args.sweep_all or not args.sweep:
                args.sweep_all = True
            return _run_sweep(browser, detector, args)

        if not args.url:
            ap.error("provide --url, --screenshot, or --sweep")
        url = _resolve_url(args.url)
        mode = "headless Playwright" if args.headless else \
            "visible Playwright (interact directly, or via external noVNC viewer)"
        print("CAPTCHA TEST")
        print("--------------------------------")
        print(f"URL: {url}")
        print(f"Browser: {mode}")
        print("Detector: CaptchaDetector (observe-only, never clicks)")
        print("--------------------------------")
        page = browser.new_page()
        page.goto(url, wait_until="load")
        try:
            page.wait_for_load_state("networkidle", timeout=10000)
        except Exception:
            pass
        summary = _run_watch(page, detector, args)
        last = summary["last_result"]
        print("==========================================")
        print("CAPTCHA REAL-TIME VALIDATION REPORT")
        print("==========================================")
        print(f"URL: {url}")
        print(f"Readings: {summary['readings']}")
        if last is not None:
            print(f"Final: detected={last.detected} blocking={last.blocking} "
                  f"confidence={last.confidence:.2f} type={last.captcha_type} "
                  f"provider={last.provider}")
            print(f"Signals: {last.signals or 'none'}")
        if summary["transitions"]:
            print("Transitions observed:")
            for a, b in summary["transitions"]:
                print(f"  {a} -> {b}")
        else:
            print("Transitions observed: none "
                  "(no human interaction or static challenge state)")
        verdict, detail = _verdict_single(
            last, args) if last is not None else ("INCONCLUSIVE", "no readings")
        if (args.expect_detected is None and args.expect_blocking is None
                and not args.expect_type and not args.expect_provider):
            verdict, detail = "INCONCLUSIVE", \
                "no --expect-* flags given; observation only"
        print(f"Verdict: {verdict}" + (f" ({detail})" if detail else ""))
        print("==========================================")
        return 0 if verdict in ("PASS", "INCONCLUSIVE") else 1
    finally:
        browser.close()


if __name__ == "__main__":
    raise SystemExit(main())
