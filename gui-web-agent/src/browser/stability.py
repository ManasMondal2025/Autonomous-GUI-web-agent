"""Bounded, reusable page-stability tracking for dynamic web applications."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


STABILITY_TRACKER_JS = r"""
(() => {
  if (window.__guiAgentStability) return;
  const state = {mutations: 0, inFlight: 0,
    lastMutation: performance.now(), lastNetwork: performance.now()};
  window.__guiAgentStability = state;
  const touch = () => { state.mutations += 1; state.lastMutation = performance.now(); };
  try { new MutationObserver(touch).observe(document.documentElement || document,
    {subtree:true, childList:true, attributes:true, characterData:true}); } catch (_) {}
  const begin = () => { state.inFlight += 1; state.lastNetwork = performance.now(); };
  const end = () => { state.inFlight = Math.max(0, state.inFlight - 1); state.lastNetwork = performance.now(); };
  try {
    const fetch0 = window.fetch;
    if (fetch0) window.fetch = function(...args) { begin(); return fetch0.apply(this,args).then(
      x => { end(); return x; }, e => { end(); throw e; }); };
    const open = XMLHttpRequest.prototype.open, send = XMLHttpRequest.prototype.send;
    XMLHttpRequest.prototype.open = function(...args) { this.__agentOpened = true; return open.apply(this,args); };
    XMLHttpRequest.prototype.send = function(...args) { if (this.__agentOpened) { begin(); this.addEventListener('loadend', end, {once:true}); } return send.apply(this,args); };
  } catch (_) {}
})();
"""


@dataclass(frozen=True)
class StabilityConfig:
    quiet_ms: int = 300
    timeout_ms: int = 5000
    poll_ms: int = 50
    loading_selectors: str = (
        "[aria-busy='true'], [role='progressbar'], "
        "[data-loading='true'], .loading, .loader, .spinner")


def _snapshot(page: Any, selectors: str) -> Dict[str, Any]:
    return page.evaluate("""(selectors) => {
      const s = window.__guiAgentStability || {};
      const loading = Array.from(document.querySelectorAll(selectors)).some(el => {
        const r = el.getBoundingClientRect(), st = getComputedStyle(el);
        return r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
      });
      return {mutations:Number(s.mutations||0), in_flight:Number(s.inFlight||0),
        last_mutation:Number(s.lastMutation||0), last_network:Number(s.lastNetwork||0),
        ready_state:document.readyState, loading, now:performance.now()};
    }""", selectors)


def _target_ready(page: Any, target: Optional[Dict[str, Any]]) -> bool:
    if not target:
        return True
    return bool(page.evaluate("""(arg) => {
      if (arg.url_contains && !location.href.includes(arg.url_contains)) return false;
      let el = null;
      if (arg.selector) { try { el = document.querySelector(arg.selector); } catch (_) {} if (!el) return false; }
      if (arg.state === 'exists' || arg.state === 'attached') { return el !== null; }
      if (arg.text) { const pool = el ? [el] : Array.from(document.querySelectorAll('body *'));
        if (!pool.some(x => (x.innerText || x.textContent || '').toLowerCase().includes(arg.text))) return false; }
      if (el) {
        const r = el.getBoundingClientRect(), st = getComputedStyle(el);
        const hasDim = (r.width > 0 && r.height > 0) || (el.innerText || el.textContent || '').trim().length > 0;
        if (!hasDim || st.visibility === 'hidden' || st.display === 'none') return false;
        if (arg.state === 'interactable') {
          if (el.disabled || el.getAttribute('aria-disabled') === 'true' || st.pointerEvents === 'none') return false;
        }
      }
      return true;
    }""", {"selector": str(target.get("selector") or ""),
           "text": str(target.get("text") or "").lower(),
           "url_contains": str(target.get("url_contains") or ""),
           "state": str(target.get("state") or "visible").lower()}))


def wait_until_stable(page: Any, config: StabilityConfig = StabilityConfig(),
                      target: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    started = time.monotonic()
    deadline = started + max(0, config.timeout_ms) / 1000
    last: Dict[str, Any] = {}
    while True:
        try:
            snap = _snapshot(page, config.loading_selectors)
            quiet_ms = max(0.0, snap["now"] - max(snap["last_mutation"], snap["last_network"]))
            target_ok = _target_ready(page, target)
            last = {**snap, "quiet_ms": quiet_ms, "target_ready": target_ok}
            if (snap["ready_state"] in ("interactive", "complete") and
                    snap["in_flight"] == 0 and not snap["loading"] and
                    quiet_ms >= config.quiet_ms and target_ok):
                last.update(stable=True, elapsed_ms=round((time.monotonic()-started)*1000))
                return last
        except Exception as exc:
            return {"stable": False, "error": str(exc),
                    "elapsed_ms": round((time.monotonic()-started)*1000)}
        if time.monotonic() >= deadline:
            break
        time.sleep(max(0.001, config.poll_ms / 1000))
    last.update(stable=False, timed_out=True,
                elapsed_ms=round((time.monotonic()-started)*1000))
    return last
