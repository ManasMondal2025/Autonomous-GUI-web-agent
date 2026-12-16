/* Agent Dashboard frontend: chat + status + noVNC embed. No framework. */
(function () {
  "use strict";
  var panelMode = new URLSearchParams(location.search).get("panel") === "1";
  if (panelMode) document.body.classList.add("panel-mode");

  var chat = document.getElementById("chat");
  var form = document.getElementById("answer-form");
  var input = document.getElementById("answer-input");
  var captchaBtn = document.getElementById("captcha-solved");
  var pill = document.getElementById("status-pill");
  var conn = document.getElementById("conn");
  var novncFrame = document.getElementById("novnc");
  var novncFallback = document.getElementById("novnc-fallback");
  var novncHint = document.getElementById("novnc-hint");

  var ws = null;
  var backoffMs = 1000;
  var activeHitl = null;    // {request_id}
  var activeCaptcha = null; // {request_id}
  var answered = {};        // request_id -> true (duplicate-submit guard)
  var taskInputEnabled = false;
  var currentState = "IDLE";
  var taskSubmitting = false;
  var taskUrl = document.getElementById("task-url");
  var alerted = {};

  function panelState(state) {
    if (panelMode) window.parent.postMessage({ type: "VENUS_PANEL_STATE", state: state }, "*");
  }
  function updateAttention() {
    var waiting = currentState === "WAITING_FOR_USER" || currentState === "CAPTCHA_DETECTED";
    document.getElementById("attention-banner").classList.toggle("hidden", !waiting);
    document.getElementById("attention-text").textContent = activeHitl ? activeHitl.question :
      (activeCaptcha ? activeCaptcha.message : "Please check the agent question below.");
    document.title = waiting ? "Answer needed — Venus" : "GUI Web Agent — Dashboard";
  }
  function alertOnce(id) {
    if (!id || alerted[id]) return;
    alerted[id] = true;
  }

  function updateComposer() {
    document.getElementById("task-setup").classList.toggle("hidden", !taskInputEnabled ||
      (panelMode && Boolean(activeHitl || activeCaptcha)));
    if (activeHitl) {
      setFormEnabled(Boolean(ws), "Type your answer…");
      form.querySelector("button").textContent = "Send answer";
      taskUrl.disabled = true;
      return;
    }
    var ready = taskInputEnabled && !taskSubmitting && !activeCaptcha &&
      ["IDLE", "COMPLETED", "ERROR"].indexOf(currentState) !== -1;
    setFormEnabled(Boolean(ws) && ready, ready ? "Describe what you want the agent to do…" : "Waiting for the agent…");
    form.querySelector("button").textContent = taskInputEnabled ? "Start task" : "Submit";
    taskUrl.disabled = !ready;
  }

  function ts() {
    return new Date().toLocaleTimeString();
  }

  function addMsg(cls, text) {
    var div = document.createElement("div");
    div.className = "msg " + cls;
    var span = document.createElement("span");
    span.textContent = text;
    div.appendChild(span);
    var t = document.createElement("span");
    t.className = "ts";
    t.textContent = ts();
    div.appendChild(t);
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
  }

  var STATE_LABEL = {
    IDLE: ["⚪ Idle", "idle"],
    RUNNING: ["🟢 Running", "running"],
    EXECUTING: ["🔵 Executing", "running"],
    WAITING_FOR_USER: ["🟡 Waiting for user", "waiting"],
    CAPTCHA_DETECTED: ["🟠 CAPTCHA detected", "captcha"],
    ERROR: ["🔴 Error", "error"],
    COMPLETED: ["✓ Completed", "done"]
  };

  function setStatus(state, message) {
    currentState = state;
    var entry = STATE_LABEL[state] || [state, "idle"];
    pill.textContent = entry[0] + (message ? " — " + message : "");
    pill.className = "pill " + entry[1];
    updateComposer();
    updateAttention();
    panelState(state);
  }

  function setFormEnabled(on, placeholder) {
    input.disabled = !on;
    form.querySelector("button").disabled = !on;
    if (placeholder) input.placeholder = placeholder;
    if (on && !panelMode) input.focus();
  }

  function showHitlInput(req) {
    activeHitl = req;
    addMsg("human-q", "🤖 " + req.question);
    updateComposer();
    updateAttention();
    alertOnce(req.request_id);
  }

  function hideHitlInput() {
    activeHitl = null;
    updateComposer();
  }

  function showCaptcha(req) {
    activeCaptcha = req;
    addMsg("captcha", "🤖 ⚠ CAPTCHA detected.\n\n" + req.message +
      "\n\nPlease solve the CAPTCHA directly in the browser window.");
    captchaBtn.classList.remove("hidden");
    updateComposer();
    updateAttention();
    alertOnce(req.request_id);
  }

  function hideCaptcha() {
    activeCaptcha = null;
    captchaBtn.classList.add("hidden");
    updateComposer();
  }

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (!activeHitl) {
      if (!taskInputEnabled || taskSubmitting || input.disabled) return;
      var task = input.value.trim();
      var url = taskUrl.value.trim();
      if (!task || !url) { addMsg("error", "Enter a website URL and a task."); return; }
      taskSubmitting = true;
      ws.send(JSON.stringify({ type: "TASK_START", task: task, url: url }));
      addMsg("user", task + "\nWebsite: " + url);
      updateComposer();
      return;
    }
    var reqId = activeHitl.request_id;
    if (answered[reqId]) return; // duplicate-submit guard
    var value = input.value;
    answered[reqId] = true;
    ws.send(JSON.stringify({ type: "HITL_RESPONSE", request_id: reqId, value: value }));
    addMsg("user", value || "(empty)");
    input.value = "";
    hideHitlInput();
  });

  captchaBtn.addEventListener("click", function () {
    if (!activeCaptcha || !ws) return;
    var reqId = activeCaptcha.request_id;
    if (answered[reqId]) return;
    answered[reqId] = true;
    ws.send(JSON.stringify({ type: "HITL_RESPONSE", request_id: reqId, value: "completed" }));
    addMsg("user", "✓ CAPTCHA marked solved — resuming.");
    hideCaptcha();
  });

  function onMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "STATUS") {
      if (["RUNNING", "EXECUTING", "COMPLETED", "ERROR", "IDLE"].indexOf(msg.state) !== -1) {
        // Another open dashboard/panel may have answered the pending question.
        activeHitl = null;
        activeCaptcha = null;
        captchaBtn.classList.add("hidden");
      }
      setStatus(msg.state, msg.message);
    } else if (msg.type === "AGENT_EVENT") {
      addMsg("event", "• " + (msg.message || msg.event));
      if (msg.event === "task_finished") setStatus("COMPLETED", msg.message);
      if (msg.event === "task_failed") setStatus("ERROR", msg.message);
    } else if (msg.type === "HITL_REQUEST") {
      setStatus("WAITING_FOR_USER", msg.question);
      showHitlInput(msg);
    } else if (msg.type === "CAPTCHA_REQUEST") {
      setStatus("CAPTCHA_DETECTED", msg.message);
      showCaptcha({ request_id: msg.request_id, message: msg.message });
    } else if (msg.type === "ERROR") {
      taskSubmitting = false;
      updateComposer();
      addMsg("error", "⚠ " + msg.message);
    } else if (msg.type === "TASK_ACCEPTED") {
      taskSubmitting = false;
      input.value = "";
      updateComposer();
    } else if (msg.type === "TASK_READY") {
      taskSubmitting = false;
      activeHitl = null;
      hideCaptcha();
      updateComposer();
    }
  }

  function connect() {
    var proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(proto + "//" + location.host + "/ws");
    ws.onopen = function () {
      conn.textContent = "🟢 connected";
      backoffMs = 1000;
      updateComposer();
    };
    ws.onmessage = function (ev) {
      try { onMessage(JSON.parse(ev.data)); } catch (e) { /* ignore */ }
    };
    ws.onclose = function () {
      conn.textContent = "🔌 reconnecting…";
      ws = null;
      taskSubmitting = false;
      updateComposer();
      panelState("DISCONNECTED");
      setTimeout(connect, backoffMs);
      backoffMs = Math.min(backoffMs * 2, 10000);
    };
    ws.onerror = function () { try { ws.close(); } catch (e) { /* ignore */ } };
  }

  function setupNovnc() {
    fetch("/api/config").then(function (r) { return r.json(); }).then(function (cfg) {
      taskInputEnabled = Boolean(cfg.task_input_enabled);
      document.getElementById("task-setup").classList.toggle("hidden", !taskInputEnabled);
      updateComposer();
      if (panelMode) return;
      if (cfg.browser_on_laptop) {
        document.querySelector(".browser-pane .pane-head").textContent = "Browser on laptop";
        novncFrame.classList.add("hidden");
        novncFallback.classList.remove("hidden");
        novncFallback.querySelector("p").textContent = "The agent is working in the Chrome window on your laptop.";
        novncHint.textContent = "Use that Chrome window to watch the run, sign in, or answer a site challenge. Agent Chat stays here.";
        document.getElementById("novnc-retry").classList.add("hidden");
        return;
      }
      novncFrame.src = cfg.novnc_iframe;
      novncHint.textContent = "If this panel stays black, the noVNC upstream is down. " +
        "Start Xvfb + headed Chromium + websockify on the server, or open it directly: " +
        (cfg.novnc_direct_hint || "");
      // If the iframe never paints anything useful we still keep it (RFB is
      // binary; load events don't prove health). The Retry button reloads it.
      setTimeout(function () {
        fetch("/api/status").then(function (r) { return r.json(); }).then(function (st) {
          if (!st.novnc_reachable) novncFallback.classList.remove("hidden");
        }).catch(function () { /* status endpoint is best-effort */ });
      }, 4000);
    }).catch(function () {
      novncFallback.classList.remove("hidden");
    });
    document.getElementById("novnc-retry").addEventListener("click", function () {
      novncFallback.classList.add("hidden");
      novncFrame.src = novncFrame.src;
    });
  }

  addMsg("agent", "Agent Chat ready. Questions and replies appear here.");
  setInterval(function () { panelState(ws && ws.readyState === WebSocket.OPEN ? currentState : "DISCONNECTED"); }, 2000);
  setupNovnc();
  connect();
})();
