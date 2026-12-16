#!/usr/bin/env python3
"""Run the GUI agent end-to-end.

Grounding is selected with ONE high-level flag:

  --method {coordinate,som,som_dom,cascade_som,cascade_som_dom,som_no_dom,hybrid_som}

Verification/recovery stay independent: --goal-mode, --no-verify, --no-recovery.

Examples:
  python scripts/run_agent.py --task "Type laptop in search then finish" \\
      --url "file://test_pages/test_page.html" --method coordinate --vlm mock
  python scripts/run_agent.py --task "Click the search button" \\
      --url "file://test_pages/test_page.html" --method som_dom --vlm mock
  python scripts/run_agent.py --task "Search minishop for laptop" \\
      --url "file://test_pages/minishop/index.html" --method coordinate \\
      --vlm mock --long-horizon --planning-horizon 3
"""

import logging  # noqa: F401  (import stdlib logging BEFORE src hits sys.path)
import sys
import json
import argparse
import os
import uuid
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from browser.browser_manager import BrowserManager
from browser.observer import Observer
from grounding.methods import resolve_method, build_proposer, build_grounder, build_venus_som_proposer
from actions.action_executor import ActionExecutor
from agent.recovery import RecoveryManager
from verification.goal_verifier import GoalVerifier
from models.model_factory import get_vlm

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "trajectory_logger",
    str(Path(__file__).resolve().parents[1] / "src" / "logging" / "trajectory_logger.py"),
)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TrajectoryLogger = _mod.TrajectoryLogger

logger = logging.getLogger("run_agent")

GOAL_MODES = ("heuristic", "vlm", "both", "off")


def build_mock_responses(task: str):
    """Demo script: return a generic done so the mock run terminates gracefully."""
    return [json.dumps({"action": "done", "reason": "mock demo done"})]


def build_role_models(args, responses=None):
    """Build/share models for grounding, planning, and text understanding.

    Equal configurations reuse one object, which matters on 16 GB machines.
    On larger servers each role may point at a different backend or path.
    """
    legacy = (args.vlm, args.model_path, args.device, args.max_tokens)
    role_specs = {
        "grounder": (
            args.grounder_model or legacy[0],
            args.grounder_model_path
            if args.grounder_model_path is not None else legacy[1],
            args.grounder_device or legacy[2],
            args.grounder_max_tokens or legacy[3]),
        "planner": (
            args.planner_model or legacy[0],
            args.planner_model_path
            if args.planner_model_path is not None else legacy[1],
            args.planner_device or legacy[2],
            args.planner_max_tokens or legacy[3]),
    }
    language_name = args.language_model
    if language_name in (None, "same-as-planner"):
        role_specs["language"] = role_specs["planner"]
    elif language_name == "same-as-grounder":
        role_specs["language"] = role_specs["grounder"]
    elif language_name != "none":
        role_specs["language"] = (
            language_name,
            args.language_model_path,
            args.language_device or legacy[2],
            args.language_max_tokens or legacy[3])

    pool = {}
    models = {}
    for role, spec in role_specs.items():
        name, path, device, tokens = spec
        key = (str(name), str(path), str(device), int(tokens))
        if key not in pool:
            kwargs = {"responses": responses} if name == "mock" else {}
            pool[key] = get_vlm(
                name, model_path=path, device=device,
                max_new_tokens=tokens, **kwargs)
        models[role] = pool[key]
    models.setdefault("language", None)
    models["specs"] = role_specs
    return models


def maybe_enable_captcha_gate(args, controller, name="controller"):
    """Attach the CAPTCHA safety gate when requested (default OFF).

    Flag `--captcha-gate` or env ENABLE_CAPTCHA_GATE=1. Uses default
    detector settings (DOM+frame+text+structural; OCR/VLM off). Never
    changes Planner/Grounder/STV/HITL themselves.
    """
    import os as _os
    if not getattr(args, "captcha_gate", False) and \
            _os.getenv("ENABLE_CAPTCHA_GATE", "").strip().lower() not in (
                "1", "true", "yes", "on"):
        return False
    from agent.captcha_gate import CaptchaGate
    controller.set_captcha_gate(CaptchaGate())
    controller.captcha_max_rounds = int(
        getattr(args, "captcha_max_rounds", 0) or 3)
    logger.info("[CAPTCHA-GATE] enabled=True on %s "
                "(blocking only -> existing HITL, reason=captcha_detected)",
                name)
    return True


def maybe_start_dashboard(args):
    """Build the dashboard (bridge + server) when --dashboard is set.

    Returns (bridge, server), or None when --dashboard is absent (callers
    gate on `is not None`, so a (None, None) tuple must NOT be returned).
    The agent keeps running with terminal input unless the returned
    bridge is attached to a controller.
    """
    if getattr(args, "_dashboard_override", None) is not None:
        return args._dashboard_override
    if not getattr(args, "dashboard", False):
        return None
    from dashboard.hitl_bridge import DashboardHITLBridge
    from dashboard.server import DashboardServer
    bridge = DashboardHITLBridge(
        hitl_timeout_s=float(getattr(args, "hitl_timeout", 600.0) or 600.0))
    host = getattr(args, "dashboard_host", "127.0.0.1") or "127.0.0.1"
    port = int(getattr(args, "dashboard_port", 3000) or 3000)
    print(f"\n=== GUI Web Agent Dashboard ===\n"
          f"  URL (via SSH):  ssh -L {port}:localhost:{port} <server>\n"
          f"                  then open http://localhost:{port}\n"
          + ("  Browser: ordinary Mac Chrome (native controller)\n\n"
             if getattr(args, "mac_controller", False) else
             "  Browser: laptop Chrome (CDP)\n\n" if getattr(args, "chrome_cdp_url", None)
             else f"  noVNC upstream: {getattr(args, 'novnc_base', '')}\n"))
    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("Dashboard bound to %s (non-loopback): only do this "
                       "on trusted networks", host)
    server = DashboardServer(
        bridge, host=host,
        port=int(getattr(args, "dashboard_port", 3000) or 3000),
        browser_on_laptop=bool(getattr(args, "chrome_cdp_url", None) or
                               getattr(args, "mac_controller", False)),
        novnc_base=getattr(args, "novnc_base",
                           "http://127.0.0.1:6080") or
        "http://127.0.0.1:6080")
    return bridge, server


def run_long_horizon(args, method, browser, observer, grounder, executor,
                     grounder_vlm, planner_vlm, language_model,
                     traj, goal_verifier, enable_goal_check,
                     dashboard=None):
    """Build and run the verified long-horizon controller.

    Detector/OCR backends are optional: construction never fails the run;
    StateExtractor degrades to text/DOM signatures when a backend is
    missing or errors (logged, never silent).
    """
    from agent.long_horizon.controller import LongHorizonController
    from agent.long_horizon.experience_memory import ExperienceMemory
    from agent.long_horizon.recovery import RecoveryPolicy

    persistence = None
    if getattr(args, "task_persistence", False):
        from agent.persistence.manager import TaskPersistenceManager
        persistence = TaskPersistenceManager(db_path=args.db_path)
        if getattr(args, "resume_task", None):
            resumed = persistence.reconcile_and_resume(
                args.resume_task, browser, page=browser.get_page())
            if resumed.get("action") == "already_completed":
                state = resumed.get("task_state")
                return dict(getattr(state, "final_result", None) or {
                    "success": True, "termination": "already_completed"})
            if str(resumed.get("action", "")).startswith("paused_hitl"):
                try:
                    persistence.store.release_resume_lock(args.resume_task)
                except Exception:
                    pass
                return {"success": False,
                        "reason": resumed.get("reason", "human action required"),
                        "termination": resumed.get("action")}

    skill_runner = None
    if getattr(args, "reusable_skills", False):
        from agent.skills.runner import SkillRunner
        from agent.skills.models import SkillMode
        skill_runner = SkillRunner(mode=SkillMode(args.skill_mode))

    if args.no_experience:
        experience = None
    else:
        try:
            experience = ExperienceMemory(Path(args.experience_path))
        except Exception as e:
            logger.warning(f"Experience store unavailable ({e}); "
                           f"continuing without experience")
            experience = None

    detector, ocr = None, None
    if args.stv_detector == "omniparser":
        try:
            from browser.proposers import OmniParserDetector
            detector = OmniParserDetector(device=args.device)
        except Exception as e:
            logger.warning(f"STV detector unavailable ({e}); "
                           f"continuing without visual detector")
    if args.stv_ocr == "paddle":
        try:
            from browser.ocr import PaddleOCRBackend
            ocr = PaddleOCRBackend()
        except Exception as e:
            logger.warning(f"STV OCR unavailable ({e}); "
                           f"continuing without OCR signatures")

    if args.no_recovery:
        recovery = RecoveryPolicy(
            recovery=RecoveryManager(max_re_ground_attempts=0,
                                     max_recovery_attempts=0,
                                     max_execution_retries=0),
            max_waits=0, max_retries=0, max_regrounds=0,
            max_local_repairs=0, max_local_replans=0,
            max_global_replans=0, max_rollbacks=0)
    else:
        recovery = None  # controller default (10 global recoveries)

    ckpt_dir = args.checkpoints_dir
    if ckpt_dir is None and traj is not None:
        ckpt_dir = str(Path(traj.path) / "checkpoints")
    ask_handler = dashboard[0] if dashboard is not None else None
    controller = LongHorizonController(
        browser, observer, grounder, executor, grounder_vlm,
        memory=None, recovery=recovery, trajectory_logger=traj,
        max_steps=args.max_steps, task=args.task,
        goal_verifier=goal_verifier, enable_goal_check=enable_goal_check,
        planning_horizon=args.planning_horizon,
        experience_memory=experience,
        checkpoints_dir=Path(ckpt_dir) if ckpt_dir else None,
        enable_stv=not (args.no_stv or args.no_verify),
        enable_planning=not args.no_planning,
        enable_experience=not args.no_experience,
        enable_checkpoints=not args.no_checkpoints,
        risk=args.risk, detector=detector, ocr=ocr,
        enable_state_gate=not args.disable_state_gate,
        enable_micro_planner=not args.disable_micro_planner,
        enable_milestone_graph=not args.disable_milestone_graph,
        enable_progress_score=not args.disable_progress_score,
        enable_failure_classifier=not args.disable_failure_classifier,
        enable_task_compiler=not getattr(args, "no_task_compiler", False),
        action_chunking=getattr(args, "action_chunking", False),
        chunk_size=getattr(args, "chunk_size", 3),
        adaptive_chunking=getattr(args, "adaptive_chunking", False),
        adaptive_chunk_max_size=getattr(args, "adaptive_chunk_max", 3),
        persistence_manager=persistence,
        skill_runner=skill_runner,
        ask_handler=ask_handler,
        planner_vlm=planner_vlm,
        language_model=language_model,
        runtime_control=__import__("agent.runtime_control",
                                   fromlist=["RuntimeControl"]).RuntimeControl(
                                       args.time_budget, args.cancel_file),
    )
    controller.enable_human_challenge_gate = not \
        getattr(args, "disable_human_challenge_gate", False)
    if getattr(args, "d1_stv_model", None) is not None:
        controller.stv.vlm = args.d1_stv_model
        logger.info("[STV Layer 3] Attached d1-2B decision engine as STV fallback")
    import os as _os
    if args.ask_route is not None:
        controller.ask_route = args.ask_route
    if args.browser_takeover or _os.getenv("HITL_TAKEOVER", "").strip().lower() \
            in ("1", "true", "yes", "on"):
        controller.takeover_mode = True
        controller.takeover_timeout_s = args.takeover_timeout
        controller.takeover_poll_s = args.takeover_poll

    if args.intent_gate_mode is not None:
        _os.environ["INTENT_GATE_MODE"] = args.intent_gate_mode
        if args.intent_gate_mode == "llm":
            _os.environ["ENABLE_EXPERIMENTAL_INTENT_GATE"] = "1"
    elif args.intent_gate:
        _os.environ["INTENT_GATE_MODE"] = "llm"
        _os.environ["ENABLE_EXPERIMENTAL_INTENT_GATE"] = "1"
    from agent.hybrid_gate import get_intent_gate_mode
    gate_mode = get_intent_gate_mode()
    if gate_mode == "hybrid":
        from agent.hybrid_gate import HybridGate
        if language_model is not None:
            from models.text_llm import PromptOnlyAdapter
            judge = PromptOnlyAdapter(language_model)
        else:
            judge = None
        controller.set_hybrid_gate(HybridGate(llm=judge))
    elif gate_mode == "llm":
        from agent.intent_gate import IntentGate
        controller.set_intent_gate(IntentGate(text_llm=language_model))

    maybe_enable_captcha_gate(args, controller, "unified controller")
    run_task_id = getattr(args, "resume_task", None) or \
        getattr(args, "task_id", None) or ""
    if dashboard is not None:
        bridge, server = dashboard
        server.attach_controller(controller)
        if args.planner_mode == "hierarchical":
            outcome = server.run_agent_foreground(
                lambda: controller.run_hierarchical(args.task), args.task)
        else:
            outcome = server.run_agent_foreground(
                lambda: controller.run(args.task, task_id=run_task_id),
                args.task)
        return outcome
    if args.planner_mode == "hierarchical":
        outcome = controller.run_hierarchical(args.task)
    else:
        outcome = controller.run(args.task, task_id=run_task_id)
    if traj is not None:
        traj.set_metadata({
            "method": method,
            "controller": "long_horizon",
            "action_chunking": getattr(args, "action_chunking", False),
            "chunk_size": getattr(args, "chunk_size", 3) if getattr(args, "action_chunking", False) else None,
            "adaptive_chunking": getattr(args, "adaptive_chunking", False),
            "adaptive_chunk_max": getattr(args, "adaptive_chunk_max", 3) if getattr(args, "adaptive_chunking", False) else None,
            # Additive: whether the terminal goal check was actually
            # available on the ACC path (None when ACC off).
            "adaptive_goal_verification": (
                bool(goal_verifier) and enable_goal_check
            ) if getattr(args, "adaptive_chunking", False) else None,
            "enable_stv": not (args.no_stv or args.no_verify),
            "enable_planning": not args.no_planning,
            "enable_experience": not args.no_experience,
            "enable_checkpoints": not args.no_checkpoints,
            "planning_horizon": args.planning_horizon,
            "risk": args.risk,
            "stv_detector": args.stv_detector,
            "stv_ocr": args.stv_ocr,
            "planner_mode": args.planner_mode,
            "state_gate_enabled": not args.disable_state_gate,
            "micro_planner_enabled": not args.disable_micro_planner,
            "milestone_graph_enabled": not args.disable_milestone_graph,
            "progress_score_enabled": not args.disable_progress_score,
            "failure_classifier_enabled":
                not args.disable_failure_classifier,
            "goal_mode": args.goal_mode,
            "goal_verification_enabled": enable_goal_check,
            "recovery_enabled": not args.no_recovery,
            "model": args.vlm,
            "model_path": args.model_path,
            "device": args.device,
            "role_models": getattr(args, "resolved_role_models", {}),
            "max_tokens": args.max_tokens,
        })
    return outcome


def build_parser(*, require_task=True):
    from grounding.methods import add_method_argument
    parser = argparse.ArgumentParser(description="Run the GUI web agent")
    parser.add_argument("--task", required=require_task, help="Natural language task")
    parser.add_argument("--url", required=require_task, help="Start URL (http(s):// or file://)")
    parser.add_argument("--venus2", action="store_true",
                        help="Run UI-Venus-2 with its native screenshot and action loop")
    parser.add_argument("--venus-api-url", default=os.getenv("VENUS_API_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--venus-model", default=os.getenv("VENUS_MODEL", "UI-Venus-2-9B"))
    parser.add_argument("--venus-temperature", type=float, default=0.0)
    parser.add_argument("--venus-thinking", action="store_true")
    parser.add_argument("--venus-log-replies", action="store_true",
                        help="Print each raw Venus reply, including reasoning if the endpoint "
                             "returns it (Mac controller runs)")
    parser.add_argument("--venus-history-images", type=int, default=2)
    parser.add_argument("--venus-max-steps", type=int, default=50)
    parser.add_argument("--venus-success-selector", default=None)
    parser.add_argument("--venus-success-text", default=None)
    parser.add_argument("--venus-irctc-review-only", action="store_true",
                        help="Prepare an IRCTC journey and stop at Review Journey before payment")
    parser.add_argument("--venus-irctc-date", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Verify the boarding date shown on IRCTC Review Journey")
    parser.add_argument("--venus-irctc-manual-continue", action="store_true",
                        help="Hand off Passenger Details Continue to the user, then check Review Journey")
    parser.add_argument("--venus-success-download", default=None,
                        help="Exact downloaded filename required for verified completion")
    parser.add_argument("--venus-human-input", action="store_true",
                        help="Read Venus CallUser answers from the terminal")
    parser.add_argument("--venus-log-actions", action="store_true",
                        help="Show live Venus browser actions (enabled by default)")
    parser.add_argument("--deny-browser-permission-prompts", action="store_true",
                        help="For live Chromium runs, automatically decline browser-level "
                             "permission prompts (location, notifications, camera, etc.)")
    # The default depends on the runner selected below.
    add_method_argument(parser, default=None)
    parser.add_argument("--gui-architecture", choices=("unified_lfm3", "hybrid", "split_lfm3"),
                        default=None, help="Optional experiment architecture: unified_lfm3 | hybrid | split_lfm3")
    parser.add_argument("--liquid-architecture",
                        choices=("baseline", "three_model", "three_model_lazy"),
                        default="baseline",
                        help="Liquid AI 3-model architecture mode: baseline (default, unchanged) | "
                             "three_model (LFM3-1.7B + LFM3-VL-2B + d1-2B) | "
                             "three_model_lazy (strict memory-aware lazy loading/unloading for 16GB)")
    parser.add_argument("--model-memory-budget-mb", type=float, default=12000.0,
                        help="Memory budget ceiling in MB for ModelManager (default: 12000)")
    parser.add_argument("--model-unload-after-use", action="store_true", default=False,
                        help="Eagerly unload models immediately after each inference call")
    parser.add_argument("--model-warmup", action="store_true", default=False,
                        help="Pre-warm models on startup")
    parser.add_argument("--enable-d1-stv", action="store_true", default=False,
                        help="Enable LiquidAI/d1-2B decision engine as STV Layer 3 fallback")
    parser.add_argument("--enable-lfm3-micro-planner", action="store_true", default=False,
                        help="Enable LiquidAI/LFM3-VL-2B as visual grounder / micro-planner")
    parser.add_argument("--enable-lfm3-intent", action="store_true", default=False,
                        help="Enable LiquidAI/LFM3-1.7B as intent analyzer / task compiler")
    parser.add_argument("--lfm3-model-path", default=None,
                        help="Model path or HuggingFace ID for LFM3-VL-2B (default: LiquidAI/LFM3-VL-2B)")
    parser.add_argument("--planner-thinking", choices=("on", "off"), default="on",
                        help="Thinking mode for LFM3 Planner (default: on)")
    parser.add_argument("--grounder-thinking", choices=("on", "off"), default="off",
                        help="Thinking mode for LFM3 Grounder (default: off)")
    parser.add_argument("--vlm", default="mock", help="mock | qwen2.5-vl | gui-actor | lfm3-vl")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--grounder-model", default=None,
                        help="Model backend used for visual grounding; "
                             "defaults to --vlm")
    parser.add_argument("--grounder-model-path", default=None)
    parser.add_argument("--grounder-device", default=None)
    parser.add_argument("--grounder-max-tokens", type=int, default=None)
    parser.add_argument("--planner-model", default=None,
                        help="Model backend used by global/local/micro "
                             "planners; defaults to --vlm")
    parser.add_argument("--planner-model-path", default=None)
    parser.add_argument("--planner-device", default=None)
    parser.add_argument("--planner-max-tokens", type=int, default=None)
    parser.add_argument("--language-model", default="same-as-planner",
                        help="Natural-language model: same-as-planner "
                             "(default), same-as-grounder, none, "
                             "ollama-text, transformers-text, or gpt-oss")
    parser.add_argument("--language-model-path", default=None)
    parser.add_argument("--language-device", default=None)
    parser.add_argument("--language-max-tokens", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--time-budget", type=float, default=None,
                        help="Maximum wall-clock seconds for one task")
    parser.add_argument("--cancel-file", default=None,
                        help="Stop cooperatively when this file appears")
    parser.add_argument("--headless", dest="headless", action="store_true",
                        default=True, help="Run headless (default; kept for compat)")
    parser.add_argument("--no-headless", dest="headless", action="store_false",
                        help="Run headed (debugging; needs display/Xvfb)")
    parser.add_argument("--viewport-width", type=int, default=1280)
    parser.add_argument("--viewport-height", type=int, default=720)
    parser.add_argument("--browser", choices=("chromium", "firefox", "webkit"),
                        default="chromium")
    parser.add_argument("--chrome-cdp-url", default=None,
                        help="Optional loopback CDP endpoint for Chrome on your laptop "
                             "via an SSH reverse tunnel, e.g. http://127.0.0.1:9222. "
                             "Opens a run tab in that Chrome profile instead of launching "
                             "a browser on the server.")
    parser.add_argument("--mac-controller", action="store_true",
                        help="Use an attached ordinary Mac Chrome tab with the native "
                             "desktop controller and local extension bridge (UI-Venus coordinate mode)")
    parser.add_argument("--mac-window-id", type=int, default=None,
                        help="Visible macOS Chrome window ID from chrome-controller list; "
                             "defaults to the front Chrome window")
    parser.add_argument("--mac-new-tab", action="store_true",
                        help="Open --url in a fresh tab of the attached Mac Chrome session")
    parser.add_argument("--device-scale-factor", type=float, default=1.0)
    parser.add_argument("--storage-state", default=None,
                        help="Load and save browser authentication state at "
                             "this local file (kept mode 0600)")
    parser.add_argument("--upload-root", action="append", default=[],
                        help="Directory the agent may upload files from; "
                             "repeat for multiple roots. Uploads are denied "
                             "when omitted")
    parser.add_argument("--trajectory-dir", default="./data/trajectories")
    parser.add_argument("--result-json", default=None,
                        help="Atomically write the final machine-readable "
                             "outcome to this path (used by regression runs)")
    parser.add_argument("--observability-dir", default=None,
                        help="Directory for structured replay bundle")
    parser.add_argument("--no-trajectories", action="store_true",
                        help="Disable trajectory PNG/JSON logging")
    parser.add_argument("--no-verify", action="store_true",
                        help="Disable StateVerifier (action-level verification)")
    parser.add_argument("--goal-mode", choices=GOAL_MODES, default="heuristic",
                        help="GoalVerifier mode; 'off' disables goal-achievement early stop")
    parser.add_argument("--no-recovery", action="store_true",
                        help="Disable recovery (zero all recovery budgets)")
    parser.add_argument("--mock-responses", default=None,
                        help="JSON file with list of mock VLM response strings")
    parser.add_argument("--human-mode", action="store_true",
                        help="Human-observable speed: slow glides, visible cursor holds, "
                             "keystroke typing. Default (flag absent) is machine mode: fast.")
    parser.add_argument("--browser-takeover", action="store_true", default=False,
                        help="noVNC takeover HITL: ask_user turns wait for YOUR "
                             "clicks/typing in the noVNC browser window "
                             "(auto-resume on page change) instead of "
                             "blocking on terminal input. Needs headed "
                             "browser (--no-headless) under Xvfb + x11vnc/noVNC "
                             "on the server. Also enabled via HITL_TAKEOVER=1.")
    parser.add_argument("--takeover-timeout", type=float, default=120.0,
                        help="Takeover wait budget in seconds before falling "
                             "back to terminal ask (default: 120).")
    parser.add_argument("--takeover-poll", type=float, default=2.0,
                        help="Takeover re-observe interval in seconds "
                             "(default: 2).")
    parser.add_argument("--ask-route", choices=("terminal", "takeover", "auto"),
                        default=None,
                        help="Per-question HITL transport (overrides "
                             "HITL_ASK_ROUTE env; default: terminal). 'auto' "
                             "sends credential-shaped asks to noVNC takeover "
                             "and everything else to terminal input. Legacy "
                             "--browser-takeover forces takeover for all.")
    parser.add_argument("--captcha-gate", action="store_true", default=False,
                        help="CAPTCHA safety gate: a BLOCKING challenge pauses "
                             "autonomous execution via the existing HITL path "
                             "(reason=captcha_detected) and re-detects after "
                             "you solve it in the browser/noVNC window. "
                             "Also enabled via ENABLE_CAPTCHA_GATE=1. "
                             "Non-blocking widgets never interrupt. Combine "
                             "with --browser-takeover (or --ask-route "
                             "takeover) so solving happens in noVNC.")
    parser.add_argument("--captcha-max-rounds", type=int, default=3,
                        help="Bounded human-solve/re-detect rounds per "
                             "CAPTCHA encounter (default: 3).")
    parser.add_argument("--disable-human-challenge-gate", action="store_true",
                        help="Disable automatic HITL handoff for MFA, identity "
                             "verification, and anti-bot challenge pages")
    # Experimental Action Chunking (opt-in CLI feature)
    parser.add_argument("--action-chunking", action="store_true", default=False,
                        help="Experimental: execute several predictable browser actions "
                             "within a single planning cycle instead of invoking the "
                             "planner after every individual action.")
    parser.add_argument("--chunk-size", type=int, default=3,
                        help="Experimental: chunk size for action chunking (2-6, default: 3).")
    # Adaptive Chunk Controller (opt-in, extends --action-chunking; default
    # OFF so all existing behavior, including plain --action-chunking, is
    # byte-identical).
    parser.add_argument("--adaptive-chunking", "--adaptive-action-chunking",
                        dest="adaptive_chunking",
                        action="store_true", default=False,
                        help="Experimental Adaptive Chunk Controller (ACC): "
                             "deterministically size each action chunk from "
                             "DOM stability, target validity, and recent "
                             "outcomes; enforce expected_transition contracts "
                             "and goal-verify terminal done (requires "
                             "--action-chunking). Default off.")
    parser.add_argument("--adaptive-chunk-max", type=int, default=3,
                        help="ACC hard cap on chunk size (1-6, default: 3; "
                             "values above 3 are experimental and validated "
                             "when --adaptive-chunking is on).")
    # Compatibility flag: the verified controller is now the only runtime.
    parser.add_argument("--long-horizon", action="store_true",
                        help="Compatibility no-op; the unified verified loop "
                             "is now always used")
    parser.add_argument("--no-stv", action="store_true",
                        help="Disable State Transition Verification "
                             "(ablation; nothing becomes VERIFIED)")
    parser.add_argument("--no-planning", action="store_true",
                        help="LH only: skip global/local planners (single-goal "
                             "reactive ablation)")
    parser.add_argument("--no-experience", action="store_true",
                        help="LH only: disable experience retrieval")
    parser.add_argument("--no-checkpoints", action="store_true",
                        help="LH only: disable checkpoint snapshots")
    parser.add_argument("--no-task-compiler", action="store_true",
                        help="LH only: disable TaskCompiler and SubgoalContract gate (ablation)")
    parser.add_argument("--planning-horizon", type=int, default=3,
                        help="LH only: local planner action horizon (0 disables "
                             "batch planning; post-recovery forces 1)")
    parser.add_argument("--risk", choices=("low", "normal", "high"),
                        default="normal",
                        help="LH only: planning risk posture")
    parser.add_argument("--experience-path",
                        default="./data/experience.jsonl",
                        help="LH only: JSONL experience store path")
    parser.add_argument("--checkpoints-dir", default=None,
                        help="LH only: checkpoint dir (default: "
                             "<trajectory-dir>/checkpoints)")
    parser.add_argument("--stv-detector", choices=("none", "omniparser"),
                        default="none",
                        help="LH only: visual detector for STV signatures "
                             "(failures degrade to text/DOM, never silent)")
    parser.add_argument("--stv-ocr", choices=("none", "paddle"),
                        default="none",
                        help="LH only: OCR backend for STV signatures")
    parser.add_argument("--planner-mode", choices=("global", "hierarchical"),
                        default="global",
                        help="LH only: legacy subgoal queue (global, "
                             "validated default) vs rolling-horizon "
                             "milestone loop (hierarchical, research)")
    parser.add_argument("--disable-state-gate", action="store_true",
                        help="LH ablation: skip pre-execution page/stage "
                             "compatibility gate")
    parser.add_argument("--disable-micro-planner", action="store_true",
                        help="LH ablation: hierarchical loop uses the legacy "
                             "local planner instead of the micro-planner")
    parser.add_argument("--disable-milestone-graph", action="store_true",
                        help="LH ablation: milestones run as a flat sequence "
                             "(dependencies dropped)")
    parser.add_argument("--disable-progress-score", action="store_true",
                        help="LH ablation: omit progress distance logging "
                             "and remaining_requirements from planner "
                             "context")
    parser.add_argument("--disable-failure-classifier", action="store_true",
                        help="LH ablation: record failures without "
                             "class/scope metadata; scope-based routing off")
    parser.add_argument("--intent-gate", action="store_true", default=False,
                        help="Legacy alias for '--intent-gate-mode llm' "
                             "(Experiment 1). If both flags are given, "
                             "--intent-gate-mode wins.")
    parser.add_argument("--intent-gate-mode", choices=("off", "llm", "hybrid"),
                        default=None,
                        help="Gate mode (overrides INTENT_GATE_MODE env; "
                             "default when omitted: hybrid). "
                             "'llm' = Experiment 1, 'hybrid' = Experiment 2.")
    parser.add_argument("--dashboard", action="store_true", default=False,
                        help="Serve the Agent Dashboard (noVNC + HITL chat on "
                             "one page) and route ask_user turns to the chat "
                             "instead of terminal input. Agent runs in a "
                             "background thread; open via SSH forwarding.")
    parser.add_argument("--dashboard-host", default="127.0.0.1",
                        help="Dashboard bind host (default 127.0.0.1; keep "
                             "loopback for SSH-only access).")
    parser.add_argument("--dashboard-port", type=int, default=3000,
                        help="Dashboard port (default 3000).")
    parser.add_argument("--novnc-base", default="http://127.0.0.1:6080",
                        help="Upstream noVNC/websockify base URL proxied at "
                             "/novnc/* (default http://127.0.0.1:6080).")
    parser.add_argument("--hitl-timeout", type=float, default=600.0,
                        help="Dashboard HITL wait budget in seconds before "
                             "recording an empty answer (default 600).")
    parser.add_argument("--task-persistence", action="store_true",
                        default=False,
                        help="Persist the unified action journal and support "
                             "safe task resume")
    parser.add_argument("--task-id", default=None,
                        help="Stable task ID used with --task-persistence")
    parser.add_argument("--resume-task", default=None,
                        help="Resume and reconcile a persisted task ID")
    parser.add_argument("--db-path", default="./data/task_persistence.db",
                        help="SQLite path for persistent tasks")
    parser.add_argument("--reusable-skills", action="store_true",
                        default=False,
                        help="Enable verified reusable skills inside the "
                             "unified loop")
    parser.add_argument("--skill-mode",
                        choices=("auto", "reuse-only", "discover"),
                        default="auto")
    return parser


def main(argv=None, *, dashboard_override=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args._dashboard_override = dashboard_override

    if args.mac_controller:
        if not args.venus2 or (args.method not in (None, "coordinate")):
            parser.error("--mac-controller requires --venus2 --method coordinate")
        if args.browser != "chromium":
            parser.error("--mac-controller requires --browser chromium")
        if args.chrome_cdp_url or args.storage_state or args.deny_browser_permission_prompts:
            parser.error("--mac-controller uses the existing Chrome profile and cannot combine "
                         "with CDP, storage-state, or launch-only permission flags")
        if args.venus_irctc_review_only or args.venus_irctc_manual_continue or args.venus_irctc_date:
            parser.error("IRCTC review mode is not implemented for --mac-controller")
        if args.venus_success_text and not args.venus_success_selector:
            parser.error("--venus-success-text requires --venus-success-selector")
        if args.task_persistence:
            parser.error("--task-persistence is not yet implemented for --mac-controller")
    elif args.mac_window_id is not None:
        parser.error("--mac-window-id requires --mac-controller")
    if args.mac_new_tab and not args.mac_controller:
        parser.error("--mac-new-tab requires --mac-controller")

    if args.venus_irctc_review_only and not args.venus2:
        parser.error("--venus-irctc-review-only requires --venus2")
    if args.venus_irctc_date and not args.venus_irctc_review_only:
        parser.error("--venus-irctc-date requires --venus-irctc-review-only")
    if args.venus_irctc_manual_continue and (
            not args.venus_irctc_review_only or
            (args.headless and not args.chrome_cdp_url) or
            not (args.dashboard or args.venus_human_input)):
        parser.error("--venus-irctc-manual-continue requires --venus-irctc-review-only, "
                     "a visible browser (--no-headless or --chrome-cdp-url), "
                     "and --dashboard or --venus-human-input")
    if args.venus_log_actions and not args.venus2:
        parser.error("--venus-log-actions requires --venus2")
    if args.chrome_cdp_url:
        if args.browser != "chromium":
            parser.error("--chrome-cdp-url requires --browser chromium")
        if args.storage_state:
            parser.error("--chrome-cdp-url uses Chrome's profile; --storage-state is unavailable")
        if args.deny_browser_permission_prompts:
            parser.error("--deny-browser-permission-prompts cannot set launch flags on attached Chrome")
        if args.device_scale_factor != 1.0:
            parser.error("--device-scale-factor cannot be set on attached Chrome")
    if args.resume_task and not args.task_persistence:
        parser.error("--resume-task requires --task-persistence")
    if args.task_id and not args.task_persistence:
        parser.error("--task-id requires --task-persistence")
    if args.task_persistence and args.planner_mode == "hierarchical" and not args.venus2:
        parser.error("--task-persistence currently requires "
                     "--planner-mode global")
    if args.venus2 and args.resume_task:
        parser.error("Venus resume requires live-site reconciliation and is not yet available")
    if args.venus2 and args.action_chunking:
        parser.error("Venus emits one native action per turn; --action-chunking and "
                     "--adaptive-chunking are not connected to this runner")

    if args.action_chunking:
        if args.chunk_size < 2 or args.chunk_size > 6:
            parser.error("--chunk-size must be between 2 and 6")
    if args.adaptive_chunking:
        if not args.action_chunking:
            parser.error("--adaptive-chunking requires --action-chunking")
        if args.adaptive_chunk_max < 1 or args.adaptive_chunk_max > 6:
            parser.error("--adaptive-chunk-max must be between 1 and 6")
        # Fail-closed design (spec §2): with ACC on, a terminal done is
        # only accepted after an independent goal verification. With
        # --goal-mode off there is no verifier, so every terminal done
        # would be rejected and the task could never honestly complete
        # through the done path. Refuse the combination up front.
        if args.goal_mode == "off":
            parser.error(
                "--adaptive-chunking requires an independent terminal "
                "goal check; --goal-mode off provides none, so unverified "
                "completions would all be rejected. Use "
                "--goal-mode heuristic|vlm|both.")

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    if args.mac_controller:
        from agent.mac_venus import run_mac_venus
        from agent.hitl import default_ask_handler
        dashboard = maybe_start_dashboard(args)
        ask_handler = default_ask_handler if args.venus_human_input else None
        try:
            if dashboard is not None:
                bridge, server = dashboard
                server.serve_in_background()
                bridge.set_status("RUNNING", f"agent started: {args.task}"[:200])
                ask_handler = bridge
            try:
                outcome = run_mac_venus(args, ask_handler=ask_handler)
            except (RuntimeError, OSError, ValueError) as exc:
                logger.error("Mac controller run stopped: %s", exc)
                outcome = {"success": False, "termination": "mac_controller_error",
                           "reason": str(exc), "steps": 0}
            outcome["venus_profile"] = {"model": args.venus_model,
                                        "method": "coordinate",
                                        "browser": "mac_controller",
                                        "max_steps": args.venus_max_steps}
            if dashboard is not None:
                bridge.set_status("COMPLETED" if outcome.get("success") else "ERROR",
                                  str(outcome.get("termination", ""))[:200])
            if args.result_json:
                path = Path(args.result_json).expanduser().resolve()
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".tmp")
                temporary.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
                temporary.replace(path)
            print(json.dumps(outcome, indent=2))
            return outcome
        finally:
            if dashboard is not None:
                dashboard[1].shutdown()

    if args.venus2:
        from agent.venus_browser import VenusBrowserAgent, VenusClient
        from agent.hitl import default_ask_handler
        if args.venus_success_text and not args.venus_success_selector:
            parser.error("--venus-success-text requires --venus-success-selector")
        if args.venus_history_images < 0:
            parser.error("--venus-history-images must be nonnegative")
        if args.venus_max_steps < 1:
            parser.error("--venus-max-steps must be positive")
        venus_method = args.method or "coordinate"
        try:
            som_proposer = build_venus_som_proposer(venus_method)
        except ValueError as exc:
            parser.error(str(exc))
        logger.info("Venus grounding method: %s", venus_method)
        browser = BrowserManager(
            headless=args.headless, viewport_width=args.viewport_width,
            viewport_height=args.viewport_height, browser_name=args.browser,
            device_scale_factor=args.device_scale_factor,
            storage_state_path=args.storage_state,
            deny_permission_prompts=args.deny_browser_permission_prompts,
            chrome_cdp_url=args.chrome_cdp_url)
        dashboard = maybe_start_dashboard(args)
        persistence = None
        try:
            browser.launch()
            browser.new_page()
            start_url = args.url
            if start_url.startswith("file://") and not start_url.startswith("file:///"):
                start_url = (Path(__file__).resolve().parents[1] /
                             start_url[len("file://"):]).resolve().as_uri()
            browser.navigate(start_url)
            observer = Observer(browser)
            traj = None if args.no_trajectories else TrajectoryLogger(Path(args.trajectory_dir))
            client = VenusClient(
                args.venus_api_url, args.venus_model,
                os.getenv("VENUS_API_KEY", "empty"), args.venus_temperature,
                thinking=args.venus_thinking)
            ask_handler = default_ask_handler if args.venus_human_input else None
            action_reporter = None
            if dashboard is not None:
                bridge, server = dashboard
                server.serve_in_background()
                bridge.set_status("RUNNING", f"agent started: {args.task}"[:200])
                bridge.publish_event("task_started", args.task[:200])
                ask_handler = bridge
                action_reporter = lambda message: bridge.publish_event("agent_action", message)
            agent = VenusBrowserAgent(
                browser, observer, client, max_steps=args.venus_max_steps,
                time_budget=args.time_budget,
                history_images=args.venus_history_images,
                ask_handler=ask_handler,
                trajectory_logger=traj,
                success_selector=args.venus_success_selector,
                success_text=args.venus_success_text,
                success_download=args.venus_success_download,
                cancel_file=args.cancel_file,
                som_proposer=som_proposer,
                irctc_review_only=args.venus_irctc_review_only,
                irctc_date=args.venus_irctc_date,
                action_reporter=action_reporter,
                irctc_manual_continue=args.venus_irctc_manual_continue)
            if args.task_persistence:
                from agent.persistence.manager import TaskPersistenceManager
                persistence = TaskPersistenceManager(db_path=args.db_path)
                task_id = args.task_id or f"venus-{uuid.uuid4().hex}"
                persistence.start_task(task_id, args.task, [], start_url=start_url,
                                       metadata={"model": args.venus_model,
                                                 "method": venus_method,
                                                 "temperature": args.venus_temperature,
                                                 "thinking": args.venus_thinking})
                agent.execution_loop.set_persistence(persistence)
            outcome = agent.run(args.task)
            outcome["venus_profile"] = {
                "model": args.venus_model,
                "method": venus_method,
                "temperature": args.venus_temperature,
                "thinking": args.venus_thinking,
                "history_images": args.venus_history_images,
                "max_steps": args.venus_max_steps,
                "viewport": [args.viewport_width, args.viewport_height],
            }
            if persistence is not None:
                outcome["task_id"] = persistence.current_state.task_id
                if outcome.get("success"):
                    persistence.complete_task(outcome)
                else:
                    persistence.interrupt_task(str(outcome.get("termination", "unverified")))
            if dashboard is not None:
                bridge.set_status("COMPLETED" if outcome.get("success") else "ERROR",
                                  str(outcome.get("termination", ""))[:200])
                bridge.publish_event("task_finished" if outcome.get("success") else "task_failed",
                                     str(outcome.get("termination", ""))[:200])
            if args.observability_dir and args.venus_irctc_review_only:
                from agent.irctc_diagnostics import summarize_irctc_run
                diagnostic_dir = Path(args.observability_dir).expanduser().resolve()
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                diagnostic_path = diagnostic_dir / "irctc_diagnostics.json"
                diagnostic_path.write_text(
                    json.dumps(summarize_irctc_run(browser, outcome), indent=2) + "\n",
                    encoding="utf-8")
                outcome["irctc_diagnostics"] = str(diagnostic_path)
            if args.result_json:
                path = Path(args.result_json).expanduser().resolve()
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".tmp")
                temporary.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
                temporary.replace(path)
            print(json.dumps(outcome, indent=2))
            if dashboard is not None and outcome.get("termination") in (
                    "review_reached", "review_date_mismatch", "review_date_unverified",
                    "irctc_manual_continue_unverified"):
                from threading import Event
                logger.info("The final page is open in %s. Press Ctrl-C to end the run.",
                            "laptop Chrome" if args.chrome_cdp_url else "noVNC")
                try:
                    Event().wait()
                except KeyboardInterrupt:
                    pass
            return outcome
        finally:
            if persistence is not None and persistence.current_state is not None:
                from agent.persistence.schema import TaskStatus
                if persistence.current_state.status == TaskStatus.IN_PROGRESS:
                    persistence.interrupt_task("Venus run ended before completion")
            browser.close()
            if dashboard is not None:
                dashboard[1].shutdown()

    if args.action_chunking:
        logger.info("[ACTION_CHUNK] Experimental action chunking enabled (chunk_size=%d)",
                    args.chunk_size)
    if args.adaptive_chunking:
        logger.info("[ACC] Adaptive Chunk Controller enabled (hard_cap=%d)",
                    args.adaptive_chunk_max)

    method = resolve_method(args.method or "som_dom")

    # Resolve file:// relative paths against project root
    url = args.url
    if url.startswith("file://") and not url.startswith("file:///"):
        rel = url[len("file://"):]
        candidate1 = (Path.cwd() / rel).resolve()
        candidate2 = (Path(__file__).resolve().parents[1] / rel).resolve()
        abs_path = candidate1 if candidate1.exists() else candidate2
        url = f"file://{abs_path}"

    if args.vlm == "mock" or args.grounder_model == "mock" or \
            args.planner_model == "mock":
        if args.mock_responses:
            with open(args.mock_responses) as f:
                responses = json.load(f)
        else:
            responses = build_mock_responses(args.task)
    else:
        responses = None
    role_models = build_role_models(args, responses=responses)
    grounder_vlm = role_models["grounder"]
    planner_vlm = role_models["planner"]
    language_model = role_models["language"]
    args.resolved_role_models = {
        role: {"backend": spec[0], "path": spec[1], "device": spec[2],
               "max_tokens": spec[3]}
        for role, spec in role_models["specs"].items()}
    # Fail-fast (spec §2): with ACC on and a VLM-based goal mode, a missing
    # VLM means the terminal goal check is unavailable — every completion
    # would be rejected. Surface the misconfiguration before the run.
    if args.adaptive_chunking and args.goal_mode in ("vlm", "both") \
            and planner_vlm is None:
        parser.error(
            "--adaptive-chunking with --goal-mode vlm|both requires a "
            "working VLM backend; none could be loaded, so the terminal "
            "goal check would be unavailable (fail-closed)")

    model_mgr = None
    args.d1_stv_model = None
    if getattr(args, "liquid_architecture", "baseline") != "baseline" or \
            getattr(args, "enable_d1_stv", False) or \
            getattr(args, "enable_lfm3_micro_planner", False) or \
            getattr(args, "enable_lfm3_intent", False):
        from models.model_manager import ModelManager
        policy = "lazy" if args.liquid_architecture == "three_model_lazy" else "resident"
        import torch
        dev = "mps" if hasattr(torch, "mps") and torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        model_mgr = ModelManager(
            residency_policy=policy,
            memory_budget_mb=getattr(args, "model_memory_budget_mb", 12000.0),
            device=dev,
            unload_after_use=getattr(args, "model_unload_after_use", False),
        )
        if getattr(args, "model_warmup", False):
            logger.info("[ModelManager] Pre-warming models...")
            model_mgr.get_model("intent")
            model_mgr.get_model("grounder")
            model_mgr.get_model("stv")
            if policy == "lazy":
                model_mgr.unload_all()

        if args.liquid_architecture != "baseline" or getattr(args, "enable_lfm3_intent", False):
            language_model = model_mgr.get_model("intent")
            logger.info("[Three-Model] LFM3-1.7B wired as language_model/intent analyzer")

        if args.liquid_architecture != "baseline" or getattr(args, "enable_lfm3_micro_planner", False):
            grounder_vlm = model_mgr.get_model("grounder")
            logger.info("[Three-Model] LFM3-VL-2B wired as visual grounder")

        if args.liquid_architecture != "baseline" or getattr(args, "enable_d1_stv", False):
            args.d1_stv_model = model_mgr.get_model("stv")
            logger.info("[Three-Model] d1-2B wired as STV Layer 3 fallback")

    if args.human_mode:
        speed = {"slow_mo": 500, "move_steps": 80,
                 "cursor_pause": 1.5, "type_delay": 150}
    else:  # machine mode (default): fast
        speed = {"slow_mo": 0, "move_steps": 10,
                 "cursor_pause": 0.0, "type_delay": 20}
    browser = BrowserManager(headless=args.headless,
                             viewport_width=args.viewport_width,
                             viewport_height=args.viewport_height,
                             browser_name=args.browser,
                             device_scale_factor=args.device_scale_factor,
                             slow_mo_ms=speed["slow_mo"],
                             storage_state_path=args.storage_state,
                             chrome_cdp_url=args.chrome_cdp_url)
    try:
        browser.launch()
        browser.new_page()
        browser.navigate(url)

        proposer = build_proposer(method)
        if proposer is None:
            # The unified loop requires DOM evidence (anchor, attribution,
            # field
            # values, signatures). Coordinate grounding ignores DOM, so
            # attaching a DOM proposer changes grounding not at all; it only
            # fills observation dom_elements for verification.
            from browser.proposers import DOMProposer
            proposer = DOMProposer()
            logger.info("LH mode: attached DOMProposer for observation "
                        "evidence (grounding stays coordinate)")
        observer = Observer(browser, proposer=proposer)
        grounder = build_grounder(method, grounder_vlm,
                                  viewport_width=args.viewport_width,
                                  viewport_height=args.viewport_height)
        if getattr(args, "gui_architecture", None):
            from agent.lfm3_experiment.architectures import ArchitectureConfig, build_architecture
            arch_cfg = ArchitectureConfig(
                name=args.gui_architecture,
                lfm3_model_path=args.lfm3_model_path or args.model_path,
                device=args.device,
                planner_thinking=(args.planner_thinking == "on"),
                grounder_thinking=(args.grounder_thinking == "on"),
                mock_mode=(args.vlm == "mock"),
                mock_responses=responses,
            )
            comps = build_architecture(arch_cfg)
            grounder = comps.grounder
            planner_vlm = comps.planner_vlm
            grounder_vlm = comps.grounder_vlm
            logger.info(f"[LFM3-EXPERIMENT] Wired architecture '{args.gui_architecture}' "
                        f"(planner_thinking={comps.planner.thinking}, grounder_thinking={comps.grounder.thinking})")
        executor = ActionExecutor(browser, viewport_width=args.viewport_width,
                                  viewport_height=args.viewport_height,
                                  type_delay_ms=speed["type_delay"],
                                  move_steps=speed["move_steps"],
                                  cursor_pause=speed["cursor_pause"],
                                  upload_roots=args.upload_root)
        if args.goal_mode == "off":
            goal_verifier, enable_goal_check = None, False
        else:
            goal_verifier = GoalVerifier(
                mode=args.goal_mode,
                vlm=planner_vlm
                if args.goal_mode in ("vlm", "both") else None)
            enable_goal_check = True
        traj = None if args.no_trajectories else TrajectoryLogger(
            Path(args.trajectory_dir))
        dashboard = maybe_start_dashboard(args)
        outcome = run_long_horizon(
            args, method, browser, observer, grounder, executor,
            grounder_vlm, planner_vlm, language_model,
            traj, goal_verifier, enable_goal_check,
            dashboard=dashboard)
        if args.result_json:
            result_path = Path(args.result_json).expanduser().resolve()
            result_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = result_path.with_suffix(result_path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(outcome, indent=2, default=str) + "\n",
                encoding="utf-8")
            temporary.replace(result_path)
        replay_dir = (Path(args.observability_dir).expanduser()
                      if args.observability_dir else
                      (Path(traj.path) if traj is not None else None))
        if replay_dir is not None:
            replay_dir.mkdir(parents=True, exist_ok=True)
            # Always leave one visual checkpoint, even when compilation or a
            # runtime budget stops the task before the first action. This
            # makes failed real-VLM runs reproducible instead of log-only.
            try:
                final_screenshot = replay_dir / "final_screenshot.png"
                browser.screenshot(final_screenshot)
                if isinstance(outcome, dict):
                    outcome["final_screenshot"] = str(final_screenshot)
            except Exception as exc:
                logger.warning("Could not save final replay screenshot: %s", exc)
            if hasattr(browser, "export_replay_bundle"):
                browser.export_replay_bundle(str(replay_dir / "replay_bundle.json"),
                                             outcome=outcome)
        print(json.dumps(outcome, indent=2, default=str))
        if traj is not None:
            print(f"\nTrajectory saved to: {traj.path}")
    finally:
        browser.close()


if __name__ == "__main__":
    outcome = main()
    if isinstance(outcome, dict) and "venus_profile" in outcome:
        raise SystemExit(0 if outcome.get("success") else 1)
