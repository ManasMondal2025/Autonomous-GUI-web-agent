// Fit before observation, then keep that size for the document. Chrome resets
// per-tab zoom on navigation, so each new task page is fitted independently.
const applying = new Map();
const originalKey = tab => "venusWebsiteZoom-" + tab;
const clamp = value => Math.max(0.25, Math.min(5, value));

export async function pageViewStatus(tab, panel) {
  const key = originalKey(tab.id);
  const saved = (await chrome.storage.session.get(key))[key];
  const zoom = await chrome.tabs.getZoom(tab.id);
  const frame = await chrome.webNavigation.getFrame({ tabId:tab.id, frameId:0 });
  const original = saved?.document === frame?.documentId ? saved : undefined;
  const baseline = original?.zoom ?? zoom;
  if (!frame?.documentId || !/^https?:/.test(tab.url || "") || !(panel?.width > 0)) {
    return { mode:"auto", zoom, pending:true, ready:false };
  }
  const [result] = await chrome.scripting.executeScript({
    target:{ tabId:tab.id, documentIds:[frame.documentId] }, func:() => ({
      width:innerWidth,
      clientWidth:document.documentElement.clientWidth || innerWidth,
      scrollWidth:Math.max(document.documentElement.scrollWidth, document.body?.scrollWidth || 0)
    })
  });
  const metrics = result.result;
  const available = metrics.width * zoom;
  const sameLayout = original?.fit && Math.abs(original.viewport_width - available) < 3 &&
    Math.abs(original.panel_width - panel.width) < 3;
  let desired = sameLayout ? original.fit : baseline * available / (available + panel.width);
  const overflow = metrics.scrollWidth > metrics.clientWidth + 1;
  if (overflow) {
    // Handle pages with a fixed desktop minimum width as well as responsive pages.
    desired = Math.min(desired, zoom * metrics.clientWidth / metrics.scrollWidth);
  }
  desired = clamp(Math.floor((desired + 1e-6) * 100) / 100);
  return { mode:"auto", zoom, desired_zoom:desired,
    pending:Math.abs(zoom - desired) > 0.005, ready:true,
    horizontal_overflow:overflow, fit_limited:overflow && desired === .25,
    document:frame.documentId, baseline, viewport_width:available, panel_width:panel.width };
}

export async function preparePageView(tab, panel) {
  if (!panel) return { changed:false };
  if (applying.has(tab.id)) return applying.get(tab.id);
  const work = (async () => {
    const state = await pageViewStatus(tab, panel);
    if (!state.ready || !state.pending) return { ...state, changed:false };
    const current = await chrome.webNavigation.getFrame({ tabId:tab.id, frameId:0 });
    if (current?.documentId !== state.document) return { ...state, changed:false, ready:false };
    await chrome.storage.session.set({ [originalKey(tab.id)]:{
      document:state.document, zoom:state.baseline, fit:state.desired_zoom,
      viewport_width:state.viewport_width, panel_width:state.panel_width
    } });
    await chrome.tabs.setZoomSettings(tab.id, { mode:"automatic", scope:"per-tab" });
    await chrome.tabs.setZoom(tab.id, state.desired_zoom);
    return { ...state, zoom:await chrome.tabs.getZoom(tab.id), pending:false, changed:true };
  })();
  applying.set(tab.id, work);
  try { return await work; }
  finally { applying.delete(tab.id); }
}

export function forgetPageView(tab) {
  chrome.storage.session.remove(originalKey(tab)).catch(() => {});
}
