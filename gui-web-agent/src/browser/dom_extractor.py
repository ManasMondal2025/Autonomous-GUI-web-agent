"""DOM extractor for identifying interactive elements in web pages."""

import logging
from typing import List, Dict, Any, Optional
from playwright.sync_api import Page

logger = logging.getLogger(__name__)


class DOMExtractor:
    """Extracts interactive DOM elements with bounding boxes."""

    INTERACTIVE_TAGS = {
        "button", "a", "input", "textarea", "select", "label",
        "details", "summary", "option", "form", "canvas",
    }

    INPUT_TYPES = {
        "button", "submit", "reset", "checkbox", "radio",
        "text", "email", "password", "search", "tel", "url", "number",
    }

    INTERACTIVE_ROLES = {
        "button", "link", "textbox", "checkbox", "radio",
        "combobox", "menuitem", "tab", "switch", "slider",
        "spinbutton", "searchbox", "option", "listbox",
    }

    def __init__(
        self,
        only_visible: bool = True,
        only_in_viewport: bool = True,
        min_width: int = 5,
        min_height: int = 5,
    ):
        self.only_visible = only_visible
        self.only_in_viewport = only_in_viewport
        self.min_width = min_width
        self.min_height = min_height
        self._element_counter = 0

    def extract(self, page: Page) -> List[Dict[str, Any]]:
        """Extract interactive elements from the page."""
        self._element_counter = 0

        try:
            viewport = page.viewport_size
            scroll_x = page.evaluate("window.scrollX || window.pageXOffset || 0")
            scroll_y = page.evaluate("window.scrollY || window.pageYOffset || 0")
        except Exception as e:
            logger.error(f"Failed to get viewport/scroll info: {e}")
            return []

        selector = self._build_selector()
        elements_data: List[Dict[str, Any]] = []
        # Evaluate each frame independently. Playwright can evaluate inside
        # cross-origin frames, while the in-page script recursively pierces
        # open shadow roots. Frame element bounding boxes are expressed in
        # main-frame viewport coordinates, so their offsets make the final
        # coordinates directly usable by page.mouse.
        for frame in page.frames:
            offset_x = 0.0
            offset_y = 0.0
            scale_x = 1.0
            scale_y = 1.0
            frame_clip = None
            if frame != page.main_frame:
                try:
                    box = frame.frame_element().bounding_box()
                    if not box:
                        continue
                    offset_x = float(box.get("x", 0))
                    offset_y = float(box.get("y", 0))
                    frame_clip = box
                    frame_size = frame.evaluate(
                        "({w: window.innerWidth || 1, h: window.innerHeight || 1})")
                    scale_x = float(box.get("width", 0)) / max(
                        1.0, float(frame_size.get("w", 1)))
                    scale_y = float(box.get("height", 0)) / max(
                        1.0, float(frame_size.get("h", 1)))
                except Exception as e:
                    logger.debug("Skipping unavailable frame %s: %s",
                                 getattr(frame, "url", ""), e)
                    continue
            try:
                frame_elements = frame.evaluate(
                    r"""
            ({selector, offsetX, offsetY, scaleX, scaleY, frameUrl, frameName}) => {
                const results = [];
                const roots = [];
                const collectRoots = (root) => {
                    roots.push(root);
                    for (const node of root.querySelectorAll('*')) {
                        if (node.shadowRoot) collectRoots(node.shadowRoot);
                    }
                };
                collectRoots(document);
                for (const root of (window.__agentClosedShadowRoots || [])) {
                    collectRoots(root);
                }
                const allElements = [];
                const seen = new Set();
                for (const root of roots) {
                    for (const el of root.querySelectorAll(selector)) {
                        if (!seen.has(el)) {
                            seen.add(el);
                            allElements.push(el);
                        }
                    }
                    for (const el of root.querySelectorAll('*')) {
                        const cs = window.getComputedStyle(el);
                        const scrollable = /(auto|scroll)/.test(cs.overflowY)
                            && el.scrollHeight > el.clientHeight + 2;
                        if (scrollable && !seen.has(el)) {
                            seen.add(el);
                            allElements.push(el);
                        }
                    }
                }
                let id = 0;
                for (const el of allElements) {
                    const rect = el.getBoundingClientRect();
                    const style = window.getComputedStyle(el);
                    const root = el.getRootNode();
                    const isScrollable = /(auto|scroll)/.test(style.overflowY)
                        && el.scrollHeight > el.clientHeight + 2;
                    let selectorHint = '';
                    if (el.id) {
                        selectorHint = `#${CSS.escape(el.id)}`;
                    } else if (el.getAttribute('data-testid')) {
                        selectorHint = `[data-testid=${JSON.stringify(el.getAttribute('data-testid'))}]`;
                    } else if (el.getAttribute('name')) {
                        selectorHint = `${el.tagName.toLowerCase()}[name=${JSON.stringify(el.getAttribute('name'))}]`;
                    } else if (el.classList && el.classList.length) {
                        selectorHint = `${el.tagName.toLowerCase()}.` +
                            Array.from(el.classList).map(c => CSS.escape(c)).join('.');
                    }

                    let labelText = '';
                    try {
                        if (el.labels && el.labels.length > 0) {
                            labelText = Array.from(el.labels).map(l => (l.innerText || l.textContent || '').trim()).join(' ');
                        } else if (el.id) {
                            const escapedId = CSS.escape(el.id);
                            const lbl = root.querySelector(`label[for="${escapedId}"]`);
                            if (lbl) labelText = (lbl.innerText || lbl.textContent || '').trim();
                        }
                        if (!labelText && el.tagName.toLowerCase() !== 'button') {
                            const parent = el.closest('label, div, p, td');
                            if (parent) {
                                if (parent.tagName.toLowerCase() === 'label') {
                                    labelText = (parent.innerText || parent.textContent || '').trim();
                                } else {
                                    const lbl = parent.querySelector('label');
                                    if (lbl) labelText = (lbl.innerText || lbl.textContent || '').trim();
                                }
                            }
                        }
                        if (!labelText && el.closest('td')) {
                            const td = el.closest('td');
                            const tr = td.closest('tr');
                            const table = tr ? tr.closest('table') : null;
                            if (table) {
                                const colIdx = Array.from(tr.children).indexOf(td);
                                const th = table.querySelectorAll('th')[colIdx];
                                if (th) labelText = (th.innerText || th.textContent || '').trim();
                            }
                        }
                    } catch (e) {}

                    let contextText = '';
                    try {
                        const container = el.closest('.product-card, .card, .product, .item, tr, li, [role="listitem"], [role="row"], fieldset, form');
                        if (container && container !== el) {
                            contextText = (container.innerText || container.textContent || '').trim().replace(/\s+/g, ' ').substring(0, 300);
                        }
                    } catch (e) {}

                    results.push({
                        id: id++,
                        htmlId: el.id || el.getAttribute('id') || '',
                        label: labelText,
                        context: contextText,
                        tag: el.tagName.toLowerCase(),
                        type: el.getAttribute('type') || '',
                        role: el.getAttribute('role') || el.getAttribute('aria-role') || '',
                        text: (el.innerText || el.textContent || '').trim().substring(0, 200),
                        ariaLabel: el.getAttribute('aria-label') ||
                            (isScrollable ? 'Scrollable panel' : ''),
                        className: typeof el.className === 'string' ? el.className : '',
                        scrollable: isScrollable,
                        scrollTop: isScrollable ? el.scrollTop : 0,
                        scrollHeight: isScrollable ? el.scrollHeight : 0,
                        clientHeight: isScrollable ? el.clientHeight : 0,
                        placeholder: el.getAttribute('placeholder') || '',
                        title: el.getAttribute('title') || '',
                        value: ((el.getAttribute('type') || '').toLowerCase() === 'password'
                                ? '[REDACTED]' : (el.value || '')),
                        checked: typeof el.checked === 'boolean' ? el.checked : null,
                        name: el.getAttribute('name') || '',
                        href: el.getAttribute('href') || '',
                        frameUrl,
                        frameName,
                        inShadowRoot: root instanceof ShadowRoot,
                        selector: selectorHint,
                        bbox: {
                            x: rect.x * scaleX + offsetX,
                            y: rect.y * scaleY + offsetY,
                            width: rect.width * scaleX,
                            height: rect.height * scaleY,
                        },
                        visible: style.display !== 'none' &&
                                 style.visibility !== 'hidden' &&
                                 parseFloat(style.opacity) > 0 &&
                                 rect.width > 0 && rect.height > 0,
                        enabled: !el.disabled,
                        interactable: !el.disabled && style.pointerEvents !== 'none',
                        zIndex: parseInt(style.zIndex) || 0,
                    });
                }
                return results;
            }
            """,
                    {"selector": selector, "offsetX": offset_x,
                     "offsetY": offset_y, "scaleX": scale_x,
                     "scaleY": scale_y,
                     "frameUrl": str(getattr(frame, "url", "")),
                     "frameName": str(getattr(frame, "name", ""))},
                )
                if frame_clip:
                    fx = float(frame_clip.get("x", 0))
                    fy = float(frame_clip.get("y", 0))
                    fw = float(frame_clip.get("width", 0))
                    fh = float(frame_clip.get("height", 0))
                    frame_elements = [
                        item for item in (frame_elements or [])
                        if fx <= (float(item["bbox"]["x"]) +
                                  float(item["bbox"]["width"]) / 2) < fx + fw
                        and fy <= (float(item["bbox"]["y"]) +
                                   float(item["bbox"]["height"]) / 2) < fy + fh
                    ]
                elements_data.extend(frame_elements or [])
            except Exception as e:
                logger.debug("DOM extraction failed in frame %s: %s",
                             getattr(frame, "url", ""), e)

        filtered_elements = self._filter_elements(
            elements_data, viewport, scroll_x, scroll_y
        )

        indexed_elements = []
        for idx, el in enumerate(filtered_elements):
            el["id"] = idx
            indexed_elements.append(el)

        logger.info(f"Extracted {len(indexed_elements)} interactive elements")
        return indexed_elements

    def _build_selector(self) -> str:
        """Build a CSS selector for interactive elements."""
        tag_selectors = ", ".join(self.INTERACTIVE_TAGS)
        role_selectors = ", ".join(
            [f"[role='{r}']" for r in self.INTERACTIVE_ROLES]
        )
        return f"{tag_selectors}, {role_selectors}, [onclick], [tabindex]"

    def _filter_elements(
        self,
        elements: List[Dict[str, Any]],
        viewport: Dict[str, int],
        scroll_x: int,
        scroll_y: int,
    ) -> List[Dict[str, Any]]:
        """Filter elements based on visibility, size, and position."""
        filtered = []
        for el in elements:
            if self.only_visible and not el.get("visible", False):
                continue
            if not el.get("enabled", False):
                continue
            if not el.get("interactable", False):
                continue

            bbox = el.get("bbox", {})
            w = bbox.get("width", 0)
            h = bbox.get("height", 0)

            if w < self.min_width or h < self.min_height:
                continue

            if self.only_in_viewport:
                x, y = bbox.get("x", 0), bbox.get("y", 0)
                if (x + w <= 0 or y + h <= 0 or
                    x >= viewport["width"] or y >= viewport["height"]):
                    continue
                # The click point is the bbox center — it must be on-screen.
                # An element whose top edge is visible but whose center is
                # below the fold (e.g. tall form at page bottom) is not
                # clickable without scrolling, so exclude it.
                cx = x + w / 2.0
                cy = y + h / 2.0
                if not (0 <= cx < viewport["width"] and 0 <= cy < viewport["height"]):
                    continue

            filtered.append(el)

        filtered.sort(key=lambda e: (
            -(e.get("bbox", {}).get("y", 0)),
            e.get("bbox", {}).get("x", 0)
        ))

        return filtered

    def get_element_center(self, element: Dict[str, Any]) -> tuple:
        """Get the center coordinates of an element."""
        bbox = element.get("bbox", {})
        x = bbox.get("x", 0) + bbox.get("width", 0) / 2
        y = bbox.get("y", 0) + bbox.get("height", 0) / 2
        return (x, y)

    def get_element_at_point(
        self, elements: List[Dict[str, Any]], x: float, y: float
    ) -> Optional[Dict[str, Any]]:
        """Find the topmost element at a given point."""
        candidates = []
        for el in elements:
            bbox = el.get("bbox", {})
            ex, ey = bbox.get("x", 0), bbox.get("y", 0)
            ew, eh = bbox.get("width", 0), bbox.get("height", 0)
            if ex <= x <= ex + ew and ey <= y <= ey + eh:
                candidates.append(el)

        if not candidates:
            return None

        candidates.sort(key=lambda e: e.get("zIndex", 0), reverse=True)
        return candidates[0]
