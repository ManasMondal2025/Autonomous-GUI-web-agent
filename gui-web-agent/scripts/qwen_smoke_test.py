#!/usr/bin/env python3
"""Small real-VLM smoke test with local Qwen2.5-VL-3B-Instruct on MPS/CPU.

1. Screenshots the local test page.
2. Asks the model for coordinates of the Search button (raw grounding).
3. Runs the SoM grounder end-to-end on the same screenshot.

Run: python scripts/qwen_smoke_test.py [--device mps] [--max-tokens 128]
"""

import logging  # stdlib first
import os
import sys
import argparse
import time
from pathlib import Path
from typing import Optional
from PIL import Image
import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from browser.browser_manager import BrowserManager
from browser.dom_extractor import DOMExtractor
from grounding.som_grounder import SoMGrounder
from models.qwen_vlm import QwenVL

def _default_model_path() -> Optional[str]:
    """Portable default: explicit --model-path > QWEN_MODEL_DIR env > None.

    No hardcoded machine paths: without --model-path/QWEN_MODEL_DIR the
    script fails fast telling the user what to pass.
    """
    return os.getenv("QWEN_MODEL_DIR")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=None)
    p.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    p.add_argument("--max-tokens", type=int, default=128)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("qwen_smoke")
    model_path = args.model_path or _default_model_path()
    if not model_path:
        p.error("no Qwen weights configured: pass --model-path <snapshot dir> "
                "or set QWEN_MODEL_DIR")
    args.model_path = model_path

    browser = BrowserManager(headless=True, viewport_width=1280, viewport_height=720)
    try:
        browser.launch()
        browser.new_page()
        root = Path(__file__).resolve().parents[1]
        browser.navigate(f"file://{root / 'test_pages' / 'test_page.html'}")
        image = Image.open(io.BytesIO(browser.screenshot()))
        elements = DOMExtractor().extract(browser.get_page())
        log.info(f"Screenshot {image.size}, {len(elements)} elements")
    finally:
        browser.close()

    vlm = QwenVL(model_path=args.model_path, device=args.device,
                 max_new_tokens=args.max_tokens)
    t0 = time.time()
    raw = vlm.generate(
        image,
        'Look at the screenshot. Where is the "Search" button? '
        'Reply ONLY {"action": "click", "x": <int>, "y": <int>, "reason": "..."}.',
    )
    log.info(f"Raw grounding ({time.time()-t0:.1f}s): {raw[:300]}")

    t0 = time.time()
    grounder = SoMGrounder(vlm=vlm)
    pred = grounder.ground(image, "Click the Search button", elements)
    action = grounder.to_action(pred)
    log.info(f"SoM grounding ({time.time()-t0:.1f}s): action={action['action_type']} "
             f"target_id={action.get('target_id')} xy=({action.get('x')},{action.get('y')}) "
             f"reason={action.get('reason', '')[:200]}")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
