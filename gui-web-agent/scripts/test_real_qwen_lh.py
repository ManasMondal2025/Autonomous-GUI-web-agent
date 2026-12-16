#!/usr/bin/env python3
"""Run real Qwen2.5-VL-3B long-horizon benchmark test on lh_benchmark.html.
Saves each step screenshot to data/screenshots/lh_benchmark_qwen3b/
"""

import logging
import os
import sys
import json
import time
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("test_real_qwen_lh")

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from browser.browser_manager import BrowserManager
from browser.observer import Observer
from browser.proposers import DOMProposer
from actions.action_executor import ActionExecutor
from models.qwen_vlm import QwenVL
from grounding.methods import build_grounder
from agent.long_horizon.controller import LongHorizonController
from agent.long_horizon.recovery import RecoveryPolicy
from agent.recovery import RecoveryManager
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "trajectory_logger",
    str(Path(__file__).resolve().parents[1] / "src" / "logging" / "trajectory_logger.py"),
)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TrajectoryLogger = _mod.TrajectoryLogger

MODEL_SNAPSHOT = "/Users/manasmondal/Desktop/GUI-Web-Agent/pretrained/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
HTML_PATH = (Path(__file__).resolve().parents[1] / "test_pages" / "lh_benchmark.html").resolve()
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "screenshots" / "lh_benchmark_qwen3b"

TASK_PROMPT = """Create a customer profile using:
Full name: Rahul Sharma
Email: rahul.sharma@example.com
Phone: 9876543210
Country: India
Then search for a laptop and configure the UltraBook Laptop 14 with:
Size: 14-inch
Color: Black
Quantity: 2
Add it to the cart. In the cart:
Change the quantity to 3.
Update the cart.
Remove the item from the cart.
Add the laptop back to the cart with quantity 3.
Enter the following shipping address:
Name: Rahul Sharma
Address: 123 Park Street
City: Kolkata
State: West Bengal
PIN: 700016
Apply coupon code SAVE10.
thats all done."""


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Screenshots output folder: {OUTPUT_DIR}")
    logger.info(f"Target page: file://{HTML_PATH}")
    logger.info(f"Model path: {MODEL_SNAPSHOT}")

    # 1. Initialize Qwen2.5-VL-3B
    logger.info("Initializing Qwen2.5-VL-3B on MPS...")
    vlm = QwenVL(
        model_path=MODEL_SNAPSHOT,
        device="mps",
        max_new_tokens=256
    )

    # 2. Initialize Browser
    browser = BrowserManager(headless=True, viewport_width=1280, viewport_height=720)
    try:
        browser.launch()
        browser.new_page()
        browser.navigate(f"file://{HTML_PATH}")
        logger.info("Browser launched and navigated.")

        # Save step 0 initial screenshot
        initial_png = browser.screenshot()
        with open(OUTPUT_DIR / "step_000_initial.png", "wb") as f:
            f.write(initial_png)
        logger.info(f"Saved initial screenshot to {OUTPUT_DIR / 'step_000_initial.png'}")

        # 3. Setup Observer & Grounder
        proposer = DOMProposer()
        observer = Observer(browser, proposer=proposer)
        from grounding.methods import resolve_method
        method_spec = resolve_method("som_dom")
        grounder = build_grounder(method_spec, vlm, viewport_width=1280, viewport_height=720)
        executor = ActionExecutor(browser, viewport_width=1280, viewport_height=720)

        # 4. Trajectory logger for all steps
        traj_logger = TrajectoryLogger(OUTPUT_DIR, run_id="run_session")

        # 5. Long Horizon Controller
        controller = LongHorizonController(
            browser=browser,
            observer=observer,
            grounder=grounder,
            executor=executor,
            vlm=vlm,
            max_steps=50,
            task=TASK_PROMPT,
            trajectory_logger=traj_logger,
            enable_stv=True,
            enable_planning=True,
            enable_experience=False,
            enable_checkpoints=False,
            enable_micro_planner=True,
            enable_milestone_graph=True,
            enable_state_gate=True,
        )

        logger.info("Starting LongHorizonController.run()...")
        t0 = time.time()
        result = controller.run(TASK_PROMPT, task_id="real_qwen_lh_bench")
        elapsed = time.time() - t0

        logger.info("=" * 60)
        logger.info(f"Run completed in {elapsed:.1f}s")
        logger.info(f"Success: {result.get('success')}")
        logger.info(f"Reason: {result.get('reason')}")
        logger.info(f"Termination: {result.get('termination')}")
        logger.info(f"Total steps: {result.get('steps')}")
        logger.info(f"Stats: {json.dumps(result.get('stats', {}), indent=2)}")
        logger.info("=" * 60)

        # Copy/link all step images into the main screenshots dir if in subfolder
        session_dir = OUTPUT_DIR / "run_session"
        if session_dir.exists():
            for p in sorted(session_dir.glob("step_*.png")):
                dest = OUTPUT_DIR / p.name
                with open(p, "rb") as sf, open(dest, "wb") as df:
                    df.write(sf.read())
            logger.info(f"All step screenshots saved directly in: {OUTPUT_DIR}")

        with open(OUTPUT_DIR / "summary.json", "w") as f:
            json.dump({
                "success": result.get("success"),
                "reason": result.get("reason"),
                "termination": result.get("termination"),
                "steps": result.get("steps"),
                "stats": result.get("stats"),
                "elapsed_seconds": elapsed,
            }, f, indent=2)

    finally:
        browser.close()
        logger.info("Browser closed.")


if __name__ == "__main__":
    main()
