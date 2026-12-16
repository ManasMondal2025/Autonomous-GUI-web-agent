"""Browser manager for Playwright-based browser automation."""

import logging
import os
import time
import hashlib
import mimetypes
import re
import uuid
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, Browser, BrowserContext, Page
from .stability import STABILITY_TRACKER_JS, StabilityConfig, wait_until_stable

logger = logging.getLogger(__name__)


class BrowserManager:
    """Manages Playwright browser lifecycle and page interactions."""

    def __init__(
        self,
        headless: bool = True,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        timeout_ms: int = 30000,
        user_agent: Optional[str] = None,
        slow_mo_ms: int = 0,
        disable_images: bool = False,
        disable_javascript: bool = False,
        storage_state_path: Optional[str] = None,
        max_recoveries: int = 2,
        browser_name: str = "chromium",
        device_scale_factor: float = 1.0,
        instrument_pages: bool = True,
        deny_permission_prompts: bool = False,
        chrome_cdp_url: Optional[str] = None,
    ):
        self.headless = headless
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.timeout_ms = timeout_ms
        self.user_agent = user_agent
        self.slow_mo_ms = slow_mo_ms
        self.disable_images = disable_images
        self.disable_javascript = disable_javascript
        self.storage_state_path = (Path(storage_state_path).expanduser()
                                   if storage_state_path else None)
        self.max_recoveries = max(0, int(max_recoveries))
        self.recovery_count = 0
        self.correlation_id = "CORR-" + uuid.uuid4().hex[:10].upper()
        self.browser_name = str(browser_name or "chromium").lower()
        if self.browser_name not in ("chromium", "firefox", "webkit"):
            raise ValueError("browser_name must be chromium, firefox, or webkit")
        self.device_scale_factor = max(0.5, float(device_scale_factor))
        self.instrument_pages = instrument_pages
        self.deny_permission_prompts = bool(deny_permission_prompts)
        self.chrome_cdp_url = chrome_cdp_url
        if self.chrome_cdp_url:
            parsed = urlsplit(self.chrome_cdp_url)
            if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost") or not parsed.port or parsed.username or parsed.password or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
                raise ValueError("chrome_cdp_url must be a loopback http URL such as http://127.0.0.1:9222")
            if self.browser_name != "chromium":
                raise ValueError("chrome_cdp_url requires Chromium")
            if self.deny_permission_prompts:
                raise ValueError("CDP attachment cannot set Chrome launch permission flags")
            if self.storage_state_path:
                raise ValueError("CDP attachment uses Chrome's existing profile; --storage-state is unavailable")
            if self.user_agent or self.disable_images or self.disable_javascript or self.device_scale_factor != 1.0:
                raise ValueError("CDP attachment cannot change profile-wide browser settings")
        if self.deny_permission_prompts and self.browser_name != "chromium":
            raise ValueError("denying browser permission prompts requires Chromium")

        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._page_ids: Dict[int, str] = {}
        self._pages_by_id: Dict[str, Page] = {}
        self._next_page_number = 1
        self._owned_page_ids = set()
        self._creating_owned_page = False
        # File downloads observed in this session (Playwright `download`
        # events). Each entry: {filename, url, path, _obj}.
        self.downloads_dir = Path(os.getenv("AGENT_DOWNLOADS_DIR", "downloads"))
        self.downloads: List[Dict[str, Any]] = []
        self.network_events: List[Dict[str, Any]] = []
        self.console_events: List[Dict[str, Any]] = []
        self.page_errors: List[Dict[str, Any]] = []
        self._network_seq = 0

        logger.info(
            f"BrowserManager initialized: viewport={viewport_width}x{viewport_height}, "
            f"headless={headless}"
        )

    def launch(self) -> None:
        """Launch the browser."""
        if self._browser is not None:
            logger.warning("Browser already launched")
            return

        # A launch creates a new ownership universe. Never let page IDs from a
        # crashed context resolve to pages in the replacement context.
        self._page_ids.clear()
        self._pages_by_id.clear()
        self._next_page_number = 1
        self._owned_page_ids.clear()
        self._playwright = sync_playwright().start()
        if self.chrome_cdp_url:
            try:
                self._browser = self._playwright.chromium.connect_over_cdp(
                    self.chrome_cdp_url, timeout=self.timeout_ms,
                    slow_mo=self.slow_mo_ms)
                if not self._browser.contexts:
                    raise RuntimeError("Chrome CDP connection has no default context")
                self._context = self._browser.contexts[0]
                self._context.set_default_timeout(self.timeout_ms)
                self._context.set_default_navigation_timeout(self.timeout_ms)
                self._context.on("page", self._on_page)
                logger.info("Attached to laptop Chrome; existing tabs remain untouched")
                return
            except Exception:
                self.close()
                raise
        launch_args = ["--no-sandbox", "--disable-dev-shm-usage",
                       "--disable-gpu", "--disable-software-rasterizer"]
        if self.deny_permission_prompts:
            # Browser chrome prompts are absent from page screenshots and DOM.
            # Deny them before they can obscure the agent's coordinate actions.
            launch_args.append("--deny-permission-prompts")
        if not self.headless:
            # Headed (noVNC/Xvfb, no window manager): pin the OS window to
            # the top-left and size it to the VNC desktop. Without this
            # Chromium opens small/offset and the noVNC pane shows a tiny
            # browser floating in black. device-scale is forced to 1 so X
            # DPI quirks can't shrink the rendering. Headless runs are
            # unaffected.
            launch_args.append("--window-position=0,0")
            launch_args.append(
                f"--window-size={self.viewport_width},"
                f"{self.viewport_height + 80}")
            launch_args.append("--force-device-scale-factor=1")
        browser_type = getattr(self._playwright, self.browser_name)
        self._browser = browser_type.launch(
            headless=self.headless,
            slow_mo=self.slow_mo_ms,
            args=launch_args,
        )

        context_options = {
            "viewport": {
                "width": self.viewport_width,
                "height": self.viewport_height,
            },
            "device_scale_factor": self.device_scale_factor,
            "accept_downloads": True,
        }
        if self.user_agent:
            context_options["user_agent"] = self.user_agent
        if self.storage_state_path and self.storage_state_path.is_file():
            context_options["storage_state"] = str(self.storage_state_path)

        self._context = self._browser.new_context(**context_options)
        self._context.set_default_timeout(self.timeout_ms)
        self._context.set_default_navigation_timeout(self.timeout_ms)
        if self.instrument_pages:
            self._context.add_init_script(self.CLOSED_SHADOW_CAPTURE_JS)
            self._context.add_init_script(STABILITY_TRACKER_JS)
        self._context.on("page", self._on_page)

        if self.disable_images:
            self._context.route(
                "**/*.{png,jpg,jpeg,gif,svg,webp}",
                lambda route: route.abort(),
            )

        if self.disable_javascript:
            self._context.add_init_script("javascript:void(0)")

        logger.info("Browser launched successfully")

    def _on_page(self, page: Page) -> None:
        """Track newly opened tabs/popups as the active browser surface."""
        if self.chrome_cdp_url:
            owned = self._creating_owned_page
            if not owned:
                try:
                    opener = page.opener()
                    owned = opener is not None and id(opener) in self._owned_page_ids
                except Exception:
                    pass
            if not owned:
                return
            self._owned_page_ids.add(id(page))
        try:
            page.on("close", lambda *_: self._restore_active_page(page))
            if self.instrument_pages:
                if self.chrome_cdp_url:
                    page.add_init_script(self.CLOSED_SHADOW_CAPTURE_JS)
                    page.add_init_script(STABILITY_TRACKER_JS)
                page.on("download", self._on_download)
                page.on("request", self._on_request)
                page.on("response", self._on_response)
                page.on("requestfailed", self._on_request_failed)
                page.on("console", self._on_console)
                page.on("pageerror", self._on_page_error)
                page.add_init_script(self.DOM_CURSOR_JS)
        except Exception as e:
            logger.debug("New-page initialization failed: %s", e)
        page_id = self._page_ids.get(id(page))
        if page_id is None:
            page_id = f"PAGE-{self._next_page_number:02d}"
            self._next_page_number += 1
            self._page_ids[id(page)] = page_id
        self._pages_by_id[page_id] = page
        self._page = page
        logger.info("Active page switched to %s", page_id)

    def _event(self, payload: Dict[str, Any]) -> None:
        self._network_seq += 1
        payload["seq"] = self._network_seq
        payload["timestamp"] = time.time()
        self.network_events.append(payload)
        if len(self.network_events) > 2000:
            del self.network_events[:-1000]

    def _on_request(self, request) -> None:
        try:
            self._event({"kind": "request", "url": request.url,
                         "method": request.method,
                         "resource_type": request.resource_type})
        except Exception:
            pass

    def _on_response(self, response) -> None:
        try:
            content_type = ""
            try:
                content_type = str(response.headers.get("content-type", ""))
            except Exception:
                pass
            event = {"kind": "response", "url": response.url,
                     "status": response.status,
                     "resource_type": response.request.resource_type}
            # Keep bounded textual evidence for explicit response_text
            # assertions without buffering images, fonts, or downloads.
            if any(t in content_type.lower() for t in
                   ("json", "text/", "javascript", "xml")):
                try:
                    event["body"] = response.text()[:4000]
                except Exception:
                    pass
            self._event(event)
        except Exception:
            pass

    def _on_request_failed(self, request) -> None:
        try:
            self._event({"kind": "failure", "url": request.url,
                         "error": request.failure})
        except Exception:
            pass

    def _on_console(self, message) -> None:
        try:
            self.console_events.append({"type": message.type,
                                        "text": message.text,
                                        "timestamp": time.time()})
        except Exception:
            pass

    def _on_page_error(self, error) -> None:
        self.page_errors.append({"text": str(error), "timestamp": time.time()})

    def network_cursor(self) -> int:
        return self._network_seq

    def network_events_since(self, cursor: int = 0) -> List[Dict[str, Any]]:
        return [e for e in self.network_events if int(e.get("seq", 0)) > cursor]

    def _restore_active_page(self, closed_page: Optional[Page] = None) -> None:
        """Fall back to the newest open tab after a popup closes itself."""
        if closed_page is not None and self._page is not closed_page:
            return
        self._page = None
        if self._context is None:
            return
        for candidate in reversed(self._context.pages):
            try:
                if not candidate.is_closed() and (
                        not self.chrome_cdp_url or id(candidate) in self._owned_page_ids):
                    self._page = candidate
                    logger.info("Active page returned to an open tab")
                    return
            except Exception:
                continue

    def _active_page(self) -> Optional[Page]:
        page = self._page
        try:
            if page is not None and not page.is_closed():
                return page
        except Exception:
            pass
        self._restore_active_page(page)
        return self._page

    DOM_CURSOR_JS = """(() => {
      const id = 'playwright-agent-cursor';
      const install = () => {
        if (document.getElementById(id)) return;
        const cursor = document.createElement('div');
        cursor.id = id;
        Object.assign(cursor.style, {
          position: 'fixed', top: '0', left: '0',
          width: '18px', height: '18px',
          backgroundColor: 'rgba(255,0,0,0.7)',
          borderRadius: '50%', pointerEvents: 'none',
          zIndex: '999999',
          transition: 'left 0.05s linear, top 0.05s linear',
          transform: 'translate(-50%,-50%)',
        });
        (document.body || document.documentElement).appendChild(cursor);
        document.addEventListener('mousemove', (e) => {
          cursor.style.left = e.clientX + 'px';
          cursor.style.top = e.clientY + 'px';
        });
        document.addEventListener('mousedown', () => {
          cursor.style.transform = 'translate(-50%,-50%) scale(0.7)';
          cursor.style.backgroundColor = 'rgba(0,255,0,0.9)';
        });
        document.addEventListener('mouseup', () => {
          cursor.style.transform = 'translate(-50%,-50%) scale(1)';
          cursor.style.backgroundColor = 'rgba(255,0,0,0.7)';
        });
      };
      if (document.readyState === 'loading') {
        window.addEventListener('DOMContentLoaded', install, { once: true });
      } else {
        install();
      }
    })();"""

    # Installed at BrowserContext level before page scripts run. Closed
    # shadow roots are otherwise deliberately undiscoverable after creation.
    # The hook retains references for the agent without changing the page's
    # public element.shadowRoot semantics (it still returns null).
    CLOSED_SHADOW_CAPTURE_JS = """(() => {
      if (window.__agentShadowCaptureInstalled) return;
      Object.defineProperty(window, '__agentShadowCaptureInstalled',
        {value: true, configurable: false});
      const roots = [];
      Object.defineProperty(window, '__agentClosedShadowRoots',
        {value: roots, configurable: false});
      const original = Element.prototype.attachShadow;
      Element.prototype.attachShadow = function(init) {
        const root = original.call(this, init);
        if (init && init.mode === 'closed') roots.push(root);
        return root;
      };
    })();"""

    def new_page(self) -> Page:
        """Create a new page."""
        if self._browser is None:
            self.launch()

        old_page = self._active_page()
        if old_page is not None:
            old_page.close()

        self._creating_owned_page = True
        try:
            self._page = self._context.new_page()
            if self.chrome_cdp_url:
                self._owned_page_ids.add(id(self._page))
                if id(self._page) not in self._page_ids:
                    self._on_page(self._page)
                self._page.set_viewport_size({"width": self.viewport_width,
                                              "height": self.viewport_height})
                self._page.bring_to_front()
        finally:
            self._creating_owned_page = False
        if self.instrument_pages:
            try:
                self._page.add_init_script(self.DOM_CURSOR_JS)
            except Exception as e:
                logger.debug(f"DOM cursor inject failed: {e}")
        logger.info("New page created")
        return self._page

    def open_tab(self, url: str) -> Page:
        """Open a URL in a new owned tab while retaining the current tab."""
        if self._context is None:
            raise RuntimeError("Browser is not launched")
        self._creating_owned_page = True
        try:
            page = self._context.new_page()
            if self.chrome_cdp_url:
                self._owned_page_ids.add(id(page))
                if id(page) not in self._page_ids:
                    self._on_page(page)
                page.set_viewport_size({"width": self.viewport_width,
                                        "height": self.viewport_height})
        finally:
            self._creating_owned_page = False
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
        except Exception:
            page.close()
            raise
        self._page = page
        return page

    def switch_tab(self, offset: int) -> Page:
        """Select the adjacent live tab, including wraparound."""
        if self._context is None:
            raise RuntimeError("Browser is not launched")
        pages = [page for page in self._context.pages if not page.is_closed()
                 and (not self.chrome_cdp_url or id(page) in self._owned_page_ids)]
        if not pages:
            raise RuntimeError("No live browser tabs")
        active = self._active_page()
        index = pages.index(active) if active in pages else len(pages) - 1
        page = pages[(index + offset) % len(pages)]
        page.bring_to_front()
        self._page = page
        return page

    def navigate(self, url: str, wait_until: str = "domcontentloaded") -> None:
        """Navigate to a URL."""
        page = self._active_page()
        if page is None:
            raise RuntimeError("No active page. Call new_page() first.")

        logger.info(f"Navigating to: {url}")
        page.goto(url, wait_until=wait_until, timeout=self.timeout_ms)
        try:
            page.wait_for_load_state("networkidle", timeout=min(self.timeout_ms, 3000))
        except Exception:
            pass

    def screenshot(self, path: Optional[Path] = None) -> bytes:
        """Take a screenshot of the current page."""
        page = self._active_page()
        if page is None:
            raise RuntimeError("No active page.")

        screenshot_bytes = page.screenshot(path=str(path) if path else None)
        if path:
            logger.debug(f"Screenshot saved to: {path}")
        return screenshot_bytes

    def wait_until_stable(self, target=None, quiet_ms: int = 300,
                          timeout_ms: Optional[int] = None) -> Dict[str, Any]:
        return wait_until_stable(
            self.get_page(),
            StabilityConfig(quiet_ms=quiet_ms,
                            timeout_ms=timeout_ms or min(self.timeout_ms, 5000)),
            target=target)

    def active_page_id(self) -> Optional[str]:
        page = self._active_page()
        return self._page_ids.get(id(page)) if page is not None else None

    def select_page(self, page_id: str) -> Page:
        page = self._pages_by_id.get(str(page_id))
        if page is None or page.is_closed():
            raise RuntimeError(f"Unknown or closed page id: {page_id}")
        self._page = page
        return page

    def get_page(self, page_id: Optional[str] = None) -> Page:
        """Get the active page or an explicitly owned page."""
        page = self.select_page(page_id) if page_id else self._active_page()
        if page is None:
            raise RuntimeError("No active page.")
        return page

    def is_healthy(self) -> bool:
        try:
            page = self._active_page()
            if page is None or page.is_closed():
                return False
            page.evaluate("() => document.readyState")
            return True
        except Exception:
            return False

    def recover(self, url: Optional[str] = None) -> Dict[str, Any]:
        """Recreate a crashed renderer/context at a known URL.

        Recovery never retries the failed browser mutation. The controller's
        normal bounded recovery path decides whether a fresh observation can
        safely retry it.
        """
        if self.recovery_count >= self.max_recoveries:
            return {"recovered": False, "reason": "recovery budget exhausted"}
        old_url = url or ""
        try:
            if not old_url:
                old_url = self.get_url()
        except Exception:
            pass
        self.recovery_count += 1
        try:
            self.close(close_run_tabs=True)
            self.launch()
            self.new_page()
            if old_url:
                self.navigate(old_url)
            return {"recovered": True, "url": old_url,
                    "attempt": self.recovery_count}
        except Exception as exc:
            logger.error("Browser recovery failed: %s", exc)
            return {"recovered": False, "reason": str(exc),
                    "attempt": self.recovery_count}

    def get_url(self, page_id: Optional[str] = None) -> str:
        """Get the current page URL."""
        page = self.get_page(page_id) if page_id else self._active_page()
        if page is None:
            return ""
        return page.url

    def get_viewport_size(self) -> Dict[str, int]:
        """Get the viewport size."""
        return {
            "width": self.viewport_width,
            "height": self.viewport_height,
        }

    def set_viewport(self, width: int, height: Optional[int] = None) -> Dict[str, int]:
        """Resize the active page and update the coordinate contract."""
        self.viewport_width = max(320, int(width))
        if height is not None:
            self.viewport_height = max(240, int(height))
        page = self._active_page()
        if page is not None and hasattr(page, "set_viewport_size"):
            page.set_viewport_size({"width": self.viewport_width,
                                    "height": self.viewport_height})
        return self.get_viewport_size()

    def get_scroll_position(self) -> Dict[str, int]:
        """Get the current scroll position."""
        page = self._active_page()
        if page is None:
            return {"x": 0, "y": 0}
        return page.evaluate("() => ({x: window.scrollX || window.pageXOffset || 0, "
                             "y: window.scrollY || window.pageYOffset || 0})")

    # -- downloads ----------------------------------------------------
    def _on_download(self, download) -> None:
        """Record a download event (cheap; saving happens later)."""
        try:
            name = download.suggested_filename
            url = download.url
        except Exception:
            name, url = "download", ""
        self.downloads.append({"filename": name, "url": url,
                               "path": None, "size": None, "mime": None,
                               "sha256": None, "error": None,
                               "_obj": download})
        logger.info(f"[DOWNLOAD] started: {name}")

    def download_count(self) -> int:
        return len(self.downloads)

    def save_downloads(self) -> List[str]:
        """Persist pending downloads into downloads_dir; return saved paths."""
        saved = []
        for d in self.downloads:
            if d.get("path") or d.get("_obj") is None:
                if d.get("path"):
                    saved.append(d["path"])
                continue
            try:
                self.downloads_dir.mkdir(parents=True, exist_ok=True)
                safe_name = re.sub(r"[^A-Za-z0-9._ -]+", "_",
                                   Path(str(d.get("filename") or "download")).name)
                safe_name = safe_name.strip() or "download"
                target = self.downloads_dir / safe_name
                stem, suffix = target.stem, target.suffix
                collision = 1
                while target.exists():
                    target = self.downloads_dir / f"{stem} ({collision}){suffix}"
                    collision += 1
                d["_obj"].save_as(str(target))
                path = target.resolve()
                d["path"] = str(path)
                d["size"] = path.stat().st_size
                d["mime"] = mimetypes.guess_type(str(path))[0]
                digest = hashlib.sha256()
                with path.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        digest.update(chunk)
                d["sha256"] = digest.hexdigest()
                if d["size"] <= 0:
                    d["error"] = "download is empty"
                    raise ValueError(d["error"])
                saved.append(d["path"])
                logger.info(f"[DOWNLOAD] saved: {d['path']}")
            except Exception as e:
                logger.warning(f"[DOWNLOAD] save failed for {d['filename']}: {e}")
        return saved

    def download_cursor(self) -> int:
        return len(self.downloads)

    def download_records_since(self, cursor: int = 0) -> List[Dict[str, Any]]:
        return [{k: v for k, v in d.items() if k != "_obj"}
                for d in self.downloads[cursor:]]

    def telemetry_snapshot(self) -> Dict[str, Any]:
        return {"correlation_id": self.correlation_id,
                "network_events": list(self.network_events),
                "console_events": list(self.console_events),
                "page_errors": list(self.page_errors),
                "downloads": self.download_records_since(0),
                "page_id": self.active_page_id(),
                "url": self.get_url()}

    def export_replay_bundle(self, path: str, outcome: Optional[Dict[str, Any]] = None) -> str:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        bundle = self.telemetry_snapshot()
        if outcome is not None:
            bundle["outcome"] = outcome
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(bundle, indent=2, default=str) + "\n",
                             encoding="utf-8")
        temporary.replace(target)
        return str(target)

    def close(self, *, close_run_tabs: bool = False) -> None:
        """Close the browser and cleanup."""
        try:
            self.save_downloads()
        except Exception:
            pass
        try:
            self.save_storage_state()
        except Exception as e:
            logger.warning("Could not save browser storage state: %s", e)
        try:
            if self.chrome_cdp_url:
                if close_run_tabs and self._context is not None:
                    for page in list(self._context.pages):
                        if id(page) in self._owned_page_ids and not page.is_closed():
                            try:
                                page.close()
                            except Exception as exc:
                                logger.debug("Could not close run tab: %s", exc)
                # Closing the CDP Browser disconnects Playwright. The laptop
                # Chrome and run tabs stay open for review by default.
            else:
                if self._page is not None:
                    self._page.close()
                if self._context is not None:
                    self._context.close()
            self._page = None
            self._context = None
            self._owned_page_ids.clear()
            if self._browser is not None:
                self._browser.close()
                self._browser = None
            if self._playwright is not None:
                self._playwright.stop()
                self._playwright = None
            logger.info("Browser closed")
        except Exception as e:
            logger.error(f"Error during browser close: {e}")

    def save_storage_state(self) -> Optional[str]:
        """Persist cookies/local storage for a later safe resume."""
        if self._context is None or self.storage_state_path is None:
            return None
        self.storage_state_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._context.storage_state(
                path=str(self.storage_state_path), indexed_db=True)
        except TypeError:  # Playwright < 1.51 has no indexed_db argument
            self._context.storage_state(path=str(self.storage_state_path))
        try:
            self.storage_state_path.chmod(0o600)
        except OSError:
            pass
        return str(self.storage_state_path)

    def __enter__(self):
        self.launch()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
