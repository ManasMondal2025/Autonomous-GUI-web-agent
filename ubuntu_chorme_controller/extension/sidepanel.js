"use strict";
const frame = document.getElementById("agent-chat");
const notice = document.getElementById("panel-notice");
const address = document.getElementById("dashboard-url");
let windowId;
let dashboardOrigin;
let lastContact = 0;
let running = false;
let taskState = "DISCONNECTED";
let websiteTab;
let viewState = {};
let previousPanelState = "";
let statusOpenedForError = false;

function updateWebsiteView() {}
function panelMessage(type, extra = {}) {
  return chrome.runtime.sendMessage({ type, window:windowId, width:innerWidth, state:taskState, ...extra });
}
async function refreshZoom() {
  const [tab] = await chrome.tabs.query({ active:true, windowId });
  websiteTab = tab && /^https?:/.test(tab.url || "") ? tab.id : undefined;
  if (websiteTab) {
    const result = await panelMessage("PANEL_VIEW_STATUS");
    if (result.error) throw new Error(result.error);
    viewState = result;
  } else viewState = {};
  updateWebsiteView();
}

function localDashboard(value) {
  const url = new URL(value);
  if (url.protocol !== "http:" || !["127.0.0.1", "localhost"].includes(url.hostname) || url.username || url.password) {
    throw new Error("Use an http://127.0.0.1:PORT or http://localhost:PORT dashboard URL.");
  }
  return url.origin;
}
async function bridge(type) {
  const state = await chrome.runtime.sendMessage({ type, window: windowId });
  if (state.error) throw new Error(state.error);
  const badge = document.getElementById("bridge-state");
  badge.textContent = state.attached ?
    (state.inThisWindow ? "Chrome attached" : "Attached in another window") : "Chrome not attached";
  badge.dataset.state = state.attached ? (state.inThisWindow ? "attached" : "other") : "detached";
  document.getElementById("attach").hidden = state.attached;
  document.getElementById("detach").hidden = !state.attached;
  document.getElementById("detach").disabled = running;
}
async function connect(value) {
  dashboardOrigin = localDashboard(value);
  address.value = dashboardOrigin;
  lastContact = 0;
  taskState = "DISCONNECTED";
  updateWebsiteView();
  frame.src = dashboardOrigin + "/?panel=1";
  notice.textContent = "Connecting to your local dashboard…";
  notice.className = "";
  await chrome.storage.local.set({ venusDashboard: dashboardOrigin });
  document.getElementById("settings").open = false;
}
function showError(error) {
  var msg = error.message || String(error);
  notice.textContent = msg;
  notice.className = "";
  var statusSection = document.getElementById("status-section");
  if (statusSection) {
    statusSection.dataset.attention = "error";
    statusSection.open = true;
    statusOpenedForError = true;
  }
}
for (const menu of document.querySelectorAll(".tool-menu")) {
  menu.addEventListener("toggle", () => {
    if (menu.open) {
      for (const other of document.querySelectorAll(".tool-menu")) {
        if (other !== menu) other.open = false;
      }
    }
  });
}
document.getElementById("connect-form").addEventListener("submit", event => {
  event.preventDefault(); connect(address.value).catch(showError);
});
document.getElementById("attach").addEventListener("click", () => bridge("PANEL_ATTACH").catch(showError));
document.getElementById("detach").addEventListener("click", () => bridge("PANEL_DETACH").catch(showError));
window.addEventListener("message", event => {
  if (event.source !== frame.contentWindow || event.origin !== dashboardOrigin || event.data?.type !== "VENUS_PANEL_STATE") return;
  lastContact = Date.now();
  const state = event.data.state;
  taskState = state;
  running = ["RUNNING", "EXECUTING", "WAITING_FOR_USER", "CAPTCHA_DETECTED"].includes(state);
  const waiting = ["WAITING_FOR_USER", "CAPTCHA_DETECTED"].includes(state);
  document.title = waiting ? "Venus — answer needed" : "Venus Agent Chat";
  notice.className = waiting ? "waiting" : "";
  notice.textContent = waiting ? "Your answer is needed below. The agent is paused." :
    (state === "DISCONNECTED" ? "Dashboard disconnected. Start it on Ubuntu, then reconnect." :
      "Watch the website here. Tasks and replies stay in this panel.");
  var statusSection = document.getElementById("status-section");
  if (statusSection) {
    statusSection.dataset.attention = waiting ? "waiting" :
      (state === "ERROR" || state === "DISCONNECTED" ? "error" : "normal");
    if (state !== previousPanelState) {
      if (state === "ERROR" || state === "DISCONNECTED") {
        statusSection.open = true;
        statusOpenedForError = true;
      } else if (statusOpenedForError) {
        statusSection.open = false;
        statusOpenedForError = false;
      }
      previousPanelState = state;
    }
  }
  document.getElementById("detach").disabled = running;
  updateWebsiteView();
  // Announce Running immediately, rather than leaving an idle heartbeat behind.
  panelMessage("PANEL_GEOMETRY", { open:true }).catch(showError);
});
async function heartbeat() {
  try {
    await panelMessage("PANEL_GEOMETRY", { open:true });
    await bridge("PANEL_STATUS");
    await refreshZoom();
  } catch (error) { showError(error); }
  if (!lastContact && Date.now() - started > 7000) {
    notice.textContent = "Local dashboard unavailable. Start the Ubuntu controller dashboard, then use Connection → Connect.";
  }
}
window.addEventListener("pagehide", () => chrome.runtime.sendMessage({ type:"PANEL_GEOMETRY", window:windowId, open:false }).catch(() => {}));
const started = Date.now();
(async () => {
  windowId = (await chrome.windows.getCurrent()).id;
  await panelMessage("PANEL_GEOMETRY", { open:true });
  const saved = await chrome.storage.local.get("venusDashboard");
  await connect(saved.venusDashboard || address.value);
  await heartbeat();
  setInterval(heartbeat, 2000);
})().catch(showError);
