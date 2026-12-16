// This function is copied into a frame's isolated world by chrome.scripting.
export async function frameCommand(command, args) {
  const visible = element => {
    const rect = element.getBoundingClientRect();
    const style = getComputedStyle(element);
    return rect.width > 0 && rect.height > 0 &&
      style.visibility !== "hidden" && style.visibility !== "collapse" &&
      style.display !== "none";
  };
  const text = element => String(
    element.getAttribute("aria-label") || element.innerText ||
    element.getAttribute("placeholder") || element.getAttribute("title") || ""
  ).trim().slice(0, 300);
  const describe = element => {
    const { x, y, width, height } = element.getBoundingClientRect();
    return {
      tag: element.localName, text: text(element),
      role: element.getAttribute("role"), id: element.id || null,
      type: element.getAttribute("type"), name: element.getAttribute("name"),
      visible: visible(element), disabled: element.matches(":disabled,[aria-disabled=true]"),
      rect: { x, y, width, height }
    };
  };
  const find = (root, selector, depth = 0) => {
    const elements = Array.from(root.querySelectorAll(selector));
    if (depth < 8) {
      for (const element of root.querySelectorAll("*")) {
        if (element.shadowRoot) elements.push(...find(element.shadowRoot, selector, depth + 1));
      }
    }
    return elements;
  };
  if (command === "inspect") {
    const interactive = "a[href], button, input:not([type=hidden]), textarea, select, summary, [role=button], [role=link], [role=combobox], [contenteditable=true], [tabindex]:not([tabindex='-1'])";
    const active = document.activeElement;
    const focus = active && active !== document.body ? {
      ...describe(active),
      editable: active.matches("input:not([readonly]):not([type=hidden]), textarea:not([readonly]), [contenteditable=true]"),
      value: active.matches("input[type=password]") ? "[REDACTED]" :
        (typeof active.value === "string" ? active.value.slice(0, 300) : null),
      options: active instanceof HTMLSelectElement ?
        Array.from(active.options).map((option, index) => ({
          index, text: option.text, value: option.value,
          disabled: option.matches(":disabled"), selected: option.selected
        })) : null
    } : null;
    return {
      title: document.title,
      text: (document.body?.innerText || "").slice(0, args.top ? 12000 : 2000),
      ready: document.readyState,
      hasFocus: document.hasFocus(),
      viewport: { width: innerWidth, height: innerHeight, scale: devicePixelRatio },
      scroll: { x: scrollX, y: scrollY },
      focus,
      elements: find(document, interactive).filter(visible)
        .slice(0, args.top ? 160 : 30).map(describe)
    };
  }
  if (command === "stable") {
    const quiet = args.quietMs;
    const deadline = performance.now() + args.timeoutMs;
    let changed = performance.now();
    let scroll = [scrollX, scrollY, innerWidth, innerHeight].join(",");
    const observer = new MutationObserver(() => { changed = performance.now(); });
    observer.observe(document, { subtree: true, attributes: true, characterData: true, childList: true });
    try {
      while (performance.now() < deadline) {
        const current = [scrollX, scrollY, innerWidth, innerHeight].join(",");
        if (current !== scroll) { scroll = current; changed = performance.now(); }
        if (document.readyState !== "loading" && performance.now() - changed >= quiet) return { stable: true };
        await new Promise(resolve => setTimeout(resolve, 50));
      }
      return { stable: false };
    } finally {
      observer.disconnect();
    }
  }

  const matches = find(document, args.selector);
  if (command === "query") return { count: matches.length, elements: matches.slice(0, 30).map(describe) };
  if (matches.length !== 1) throw new Error(`Expected one selector match, found ${matches.length}`);
  const element = matches[0];
  if (!visible(element) || element.matches(":disabled,[aria-disabled=true]")) {
    throw new Error("Selector target is hidden or disabled");
  }
  element.scrollIntoView({ block: "nearest", inline: "nearest" });
  if (command === "click") {
    const rect = element.getBoundingClientRect();
    const x = (Math.max(0, rect.left) + Math.min(innerWidth, rect.right)) / 2;
    const y = (Math.max(0, rect.top) + Math.min(innerHeight, rect.bottom)) / 2;
    const hit = element.getRootNode().elementFromPoint?.(x, y);
    if (!hit || !element.contains(hit)) throw new Error("Selector target is covered");
    if (typeof element.click !== "function") throw new Error("Element does not support DOM click");
    element.click();
    return { dispatched: true };
  }
  if (command === "fill") {
    if (element.matches("[readonly]")) throw new Error("Selector target is read only");
    element.focus();
    const inputTypes = ["text", "search", "email", "url", "tel", "password", "number", "date", "time", "datetime-local"];
    if (element instanceof HTMLTextAreaElement ||
        (element instanceof HTMLInputElement && inputTypes.includes(element.type))) {
      const prototype = element instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(prototype, "value").set.call(element, args.value);
      if (element.value !== args.value) throw new Error("The field cannot represent the supplied value");
    } else if (element.isContentEditable) {
      element.textContent = args.value;
    } else {
      throw new Error("Selector target is not an editable field");
    }
  } else if (command === "select") {
    if (!(element instanceof HTMLSelectElement)) throw new Error("Selector target is not a native select");
    const options = Array.from(element.options);
    const matches = options.filter((option, index) => args.by === "index" ? index === Number(args.value) :
      (args.by === "label" ? option.label === args.value : option.value === args.value));
    if (matches.length !== 1 || matches[0].matches(":disabled")) throw new Error("Select option is missing, ambiguous, or disabled");
    element.focus();
    element.selectedIndex = options.indexOf(matches[0]);
  } else {
    throw new Error("Unknown frame command");
  }
  element.dispatchEvent(new Event("input", { bubbles: true, composed: true }));
  element.dispatchEvent(new Event("change", { bubbles: true }));
  return { dispatched: true };
}
