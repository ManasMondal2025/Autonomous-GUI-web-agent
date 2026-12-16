import { frameCommand } from "./page.js";
import { pageViewStatus, preparePageView, forgetPageView } from "./website_view.js";

const host = "org.venus.mac_chrome_bridge";
let session;
let processing = false;
const http = { urls: ["http://*/*", "https://*/*"] };
const panelWindows = new Map();

function httpURL(value) {
  const url = new URL(value);
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) {
    throw new Error("Only HTTP(S) page URLs without credentials are supported");
  }
  return url;
}
function redacted(value) {
  try {
    const url = httpURL(value);
    return url.origin + url.pathname;
  } catch {
    return null;
  }
}
function event(type, data) {
  if (!session) return;
  session.events.push({ seq: ++session.sequence, time: Date.now(), type, ...data });
  if (session.events.length > 500) session.events.shift();
}
function badge(tabId, label) {
  chrome.action.setBadgeText({ tabId, text: label }).catch(() => {});
}
function detach() {
  if (!session) return;
  const { port, tabs } = session;
  session = undefined;
  for (const tabId of tabs) badge(tabId, "");
  port.disconnect();
}
async function attach(tab) {
  if (session) { detach(); return; }
  try { httpURL(tab.url); } catch { badge(tab.id, "ERR"); return; }
  const port = chrome.runtime.connectNative(host);
  const current = {
    port, root: tab.id, active: tab.id,
    tabs: new Set([tab.id]), openers: new Map(),
    events: [], sequence: 0, downloads: new Map()
  };
  session = current;
  badge(tab.id, "ON");
  port.onDisconnect.addListener(() => {
    const failure = chrome.runtime.lastError?.message;
    if (session !== current) return;
    session = undefined;
    if (failure) console.warn("Chrome bridge disconnected:", failure);
    for (const tabId of current.tabs) badge(tabId, failure ? "ERR" : "");
  });
  port.onMessage.addListener(async message => {
    if (session !== current || !message || typeof message.id !== "string") return;
    if (processing) {
      port.postMessage({ id: message.id, error: "A browser command is already running" });
      return;
    }
    processing = true;
    try {
      const result = await dispatch(current, message.command, message.args || {});
      if (session === current) port.postMessage({ id: message.id, result });
    } catch (error) {
      if (session === current) port.postMessage({ id: message.id, error: String(error.message || error).slice(0, 600) });
    } finally {
      processing = false;
    }
  });
  port.postMessage({ type: "ready", protocol: 1 });
}
chrome.action.onClicked.addListener(tab => {
  // open() must run directly in the user gesture, before any awaited work.
  chrome.sidePanel.open({ windowId: tab.windowId }).catch(error => console.warn(error));
  if (!session) attach(tab);
});
chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (sender.id !== chrome.runtime.id || !sender.url?.startsWith(chrome.runtime.getURL("sidepanel.html"))) return;
  (async () => {
    const windowId = Number(message.window);
    if (!Number.isInteger(windowId)) throw new Error("Chrome window is unavailable");
    let view = {};
    if (message.open || message.type.startsWith("PANEL_VIEW")) {
      const previous = panelWindows.get(windowId) || {};
      panelWindows.set(windowId, { width:message.width > 0 ? Number(message.width) : previous.width,
        state:message.state || previous.state });
    }
    if (message.type === "PANEL_GEOMETRY") {
      if (!message.open) panelWindows.delete(windowId);
    } else if (message.type.startsWith("PANEL_VIEW")) {
      const [tab] = await chrome.tabs.query({ active:true, windowId });
      if (!tab || !/^https?:/.test(tab.url || "")) throw new Error("Open an ordinary website to change its size.");
      if (message.type === "PANEL_VIEW") {
        throw new Error("Website size is fitted automatically before the agent reads the page. Manual size changes are disabled.");
      }
      view = await pageViewStatus(tab, panelWindows.get(windowId));
    } else if (message.type === "PANEL_ATTACH" && !session) {
      const [tab] = await chrome.tabs.query({ active: true, windowId });
      if (!tab || !/^https?:/.test(tab.url || "")) throw new Error("Open an ordinary website, then attach this tab.");
      await attach(tab);
    } else if (message.type === "PANEL_DETACH") {
      detach();
    }
    return { ...view, attached: Boolean(session), inThisWindow: Boolean(session &&
      (await chrome.tabs.get(session.active)).windowId === windowId) };
  })().then(reply, error => reply({ error: String(error.message || error) }));
  return true;
});
if (chrome.sidePanel.onClosed) {
  chrome.sidePanel.onClosed.addListener(info => panelWindows.delete(info.windowId));
}

chrome.tabs.onCreated.addListener(tab => {
  if (!session || !session.tabs.has(tab.openerTabId)) return;
  session.tabs.add(tab.id);
  session.openers.set(tab.id, tab.openerTabId);
  if (tab.active) session.active = tab.id;
  badge(tab.id, "ON");
  event("tab_opened", { tab: tab.id, opener: tab.openerTabId });
});
chrome.webNavigation.onCreatedNavigationTarget.addListener(async details => {
  const current = session;
  if (!current || !current.tabs.has(details.sourceTabId) || !redacted(details.url)) return;
  try {
    const [source, target] = await Promise.all([
      chrome.tabs.get(details.sourceTabId), chrome.tabs.get(details.tabId)
    ]);
    if (session !== current || source.windowId !== target.windowId) return;
    current.openers.set(target.id, details.sourceTabId);
    if (!current.tabs.has(target.id)) {
      current.tabs.add(target.id);
      badge(target.id, "ON");
      event("tab_opened", { tab: target.id, opener: details.sourceTabId });
    }
    if (target.active) current.active = target.id;
  } catch (error) {
    console.warn("Could not attach new task tab:", error);
  }
});
chrome.tabs.onActivated.addListener(({ tabId }) => {
  if (session?.tabs.has(tabId)) session.active = tabId;
});
chrome.tabs.onRemoved.addListener(tabId => {
  forgetPageView(tabId);
  if (!session?.tabs.delete(tabId)) return;
  session.openers.delete(tabId);
  if (!session.tabs.size) { detach(); return; }
  if (session.active === tabId) session.active = session.tabs.values().next().value;
  event("tab_closed", { tab: tabId });
});
for (const [name, listener] of [
  ["request", chrome.webRequest.onBeforeRequest],
  ["response", chrome.webRequest.onCompleted],
  ["redirect", chrome.webRequest.onBeforeRedirect],
  ["request_failed", chrome.webRequest.onErrorOccurred]
]) {
  listener.addListener(details => {
    if (!session?.tabs.has(details.tabId)) return;
    event(name, {
      tab: details.tabId, frame: details.frameId, request: details.requestId,
      method: details.method, url: redacted(details.url),
      resource: details.type, status: details.statusCode ?? null, error: details.error ?? null
    });
  }, http);
}
chrome.webNavigation.onCommitted.addListener(details => {
  if (session?.tabs.has(details.tabId)) {
    event("navigation", { tab: details.tabId, frame: details.frameId, url: redacted(details.url) });
  }
});

function downloadRecord(item) {
  return {
    id: item.id, state: item.state, exists: item.exists, filename: item.filename || null,
    mime: item.mime || null, bytes: item.bytesReceived, url: redacted(item.finalUrl || item.url),
    error: item.error ?? null, attribution: "matching_unique_active_tab_referrer"
  };
}
chrome.downloads.onCreated.addListener(async item => {
  const current = session;
  if (!current || !item.referrer) return;
  // Chrome's DownloadItem has no tab ID. Require one unambiguous visible referrer.
  const referrer = item.referrer.split("#")[0];
  if (!redacted(referrer)) return;
  const tabs = (await chrome.tabs.query({})).filter(
    tab => tab.url?.split("#")[0] === referrer && Boolean(tab.incognito) === Boolean(item.incognito)
  );
  if (session !== current || tabs.length !== 1 || !tabs[0].active || !current.tabs.has(tabs[0].id)) return;
  current.downloads.set(item.id, tabs[0].id);
  event("download_started", { tab: tabs[0].id, id: item.id, url: redacted(item.url) });
});
chrome.downloads.onChanged.addListener(delta => {
  const tab = session?.downloads.get(delta.id);
  if (tab === undefined || !delta.state) return;
  event("download_state", { tab, id: delta.id, state: delta.state.current });
});

async function runFrame(tab, frame, command, args) {
  if (!frame.documentId) throw new Error("No current document ID for frame");
  const [response] = await chrome.scripting.executeScript({
    target: { tabId: tab, documentIds: [frame.documentId] },
    func: frameCommand, args: [command, args]
  });
  if (!response || response.error || response.result === undefined) {
    throw new Error(response?.error || "Frame command returned no result");
  }
  return response.result;
}
function tabRecord(tab, current) {
  return { id: tab.id, window: tab.windowId, opener: current.openers.get(tab.id) ?? tab.openerTabId ?? null,
    title: tab.title, url: tab.url, active: tab.active, status: tab.status };
}
async function dispatch(current, command, args) {
  if (command === "tabs") {
    const tabs = await Promise.all([...current.tabs].map(id => chrome.tabs.get(id).catch(() => null)));
    return { active: current.active, tabs: tabs.filter(Boolean).map(tab => tabRecord(tab, current)) };
  }
  if (command === "events") {
    const after = Number(args.after || 0);
    return {
      cursor: current.sequence,
      truncated: after < (current.events[0]?.seq ?? 1) - 1,
      events: current.events.filter(item => item.seq > after)
    };
  }
  if (command === "downloads") {
    const downloads = await Promise.all([...current.downloads].map(async ([id, tab]) => {
      const [item] = await chrome.downloads.search({ id });
      return item ? { tab, ...downloadRecord(item) } : null;
    }));
    return { downloads: downloads.filter(Boolean) };
  }
  const id = args.tab ?? current.active;
  if (!current.tabs.has(id)) throw new Error("Tab is outside the attached session");
  const tab = await chrome.tabs.get(id);
  switch (command) {
    case "open": {
      const url = httpURL(args.url).href;
      const created = await chrome.tabs.create({ windowId: tab.windowId, openerTabId: id, active: true, url });
      current.tabs.add(created.id);
      current.openers.set(created.id, id);
      current.active = created.id;
      badge(created.id, "ON");
      return tabRecord(created, current);
    }
    case "focus":
      await chrome.windows.update(tab.windowId, { focused: true });
      await chrome.tabs.update(id, { active: true });
      current.active = id;
      return { active: id };
    case "navigate":
      return tabRecord(await chrome.tabs.update(id, { url: httpURL(args.url).href }), current);
    case "back":
      await chrome.tabs.goBack(id);
      return { dispatched: true };
    case "forward":
      await chrome.tabs.goForward(id);
      return { dispatched: true };
    case "reload":
      await chrome.tabs.reload(id);
      return { dispatched: true };
    case "close":
      if (id === current.root) throw new Error("Close the attached root tab yourself or detach first");
      await chrome.tabs.remove(id);
      return { closed: id };
    case "prepare_view":
      return preparePageView(tab, panelWindows.get(tab.windowId));
    case "inspect":
    case "stable":
    case "query":
    case "click":
    case "fill":
    case "select":
      break;
    default:
      throw new Error("Unknown browser command");
  }
  const frames = await chrome.webNavigation.getAllFrames({ tabId: id }) || [];
  const activeFrames = frames.filter(frame => !frame.documentLifecycle || frame.documentLifecycle === "active");
  if (command === "inspect") {
    const inspected = await Promise.all(activeFrames.slice(0, 24).map(async frame => {
      const item = {
        frame: frame.frameId, parent: frame.parentFrameId,
        document: frame.documentId, url: redacted(frame.url)
      };
      try {
        return { ...item, ...(await runFrame(id, frame, "inspect", { top: frame.frameId === 0 })) };
      } catch (error) {
        return { ...item, unavailable: true, reason: String(error.message || error).slice(0, 300) };
      }
    }));
    return { ...tabRecord(tab, current), frames: inspected, omittedFrames: Math.max(0, activeFrames.length - inspected.length),
      side_panel_open: panelWindows.has(tab.windowId), page_view_supported:true };
  }
  const frame = activeFrames.find(item => item.frameId === (args.frame ?? 0));
  if (!frame) throw new Error("Frame is unavailable");
  if (command === "stable") {
    return runFrame(id, frame, "stable", {
      quietMs: Math.min(2000, Math.max(100, Number(args.quiet_ms) || 300)),
      timeoutMs: Math.min(10000, Math.max(300, Number(args.timeout_ms) || 5000))
    });
  }
  if (typeof args.selector !== "string" || !args.selector || args.selector.length > 1000) {
    throw new Error("A valid CSS selector is required");
  }
  if (command !== "query" && (!args.document || args.document !== frame.documentId)) {
    throw new Error("Document has changed. Inspect the frame again before acting.");
  }
  if (["fill", "select"].includes(command) && (typeof args.value !== "string" || args.value.length > 20000)) {
    throw new Error("An input value of at most 20000 characters is required");
  }
  if (command === "select" && !["index", "label", "value"].includes(args.by)) {
    throw new Error("Select requires index, label, or value");
  }
  return runFrame(id, frame, command, args);
}
