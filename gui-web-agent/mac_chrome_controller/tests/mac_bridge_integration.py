"""Run the Mac Chrome bridge against local fixture pages in a disposable profile."""

import argparse
import contextlib
import http.server
import json
import logging
from pathlib import Path
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
try:
    import websocket
except ModuleNotFoundError:
    raise SystemExit("Install the test dependency with: python3 -m pip install websocket-client")

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import browser_bridge


def find_test_chrome():
    app = Path("/Applications/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing")
    if app.is_file():
        return app
    cache = Path.home() / "Library/Caches/ms-playwright"
    candidates = cache.glob("chromium-*/**/Contents/MacOS/Google Chrome for Testing")
    return max(candidates, default=None, key=lambda path: path.stat().st_mtime)


def until(check, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(.1)
    raise AssertionError("condition did not become true")


def check_native_viewport(folder, pid, url, expected):
    source = (root / "controller.swift").read_text().rsplit("do { try run() }", 1)[0]
    # The production CLI selects ordinary Chrome. Permit only this disposable
    # test browser in the helper, while exercising the same native functions.
    source = source.replace('(info[kCGWindowOwnerName as String] as? String) == "Google Chrome",',
                            '(info[kCGWindowOwnerName as String] as? String) == "Google Chrome for Testing",')
    source += r'''
let pid = pid_t(Int(CommandLine.arguments[1])!)
let items = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as! [[String: Any]]
let info = items.first { ($0[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid &&
    ($0[kCGWindowLayer as String] as? NSNumber)?.intValue == 0 &&
    (($0[kCGWindowBounds as String] as? NSDictionary).flatMap { CGRect(dictionaryRepresentation: $0 as CFDictionary) }?.height ?? 0) > 150 }!
let bounds = CGRect(dictionaryRepresentation: info[kCGWindowBounds as String] as! CFDictionary)!
let window = BrowserWindow(id: (info[kCGWindowNumber as String] as! NSNumber).uint32Value, ownerPID: pid, title: "Fixture", bounds: bounds)
var found: CGRect?
for _ in 0..<15 { found = webAreaBounds(window, url: CommandLine.arguments[2]); if found != nil { break }; usleep(100_000) }
guard let rect = found else {
    fputs("No website viewport; window=\(bounds)\n", stderr)
    let app = AXUIElementCreateApplication(pid)
    var q: [(AXUIElement, Int)] = [(app,0)]; var i = 0
    func v(_ el: AXUIElement, _ name: String) -> CFTypeRef? { var out:CFTypeRef?; return AXUIElementCopyAttributeValue(el,name as CFString,&out) == .success ? out : nil }
    while i < q.count && i < 800 {
        let (el,d) = q[i]; i += 1
        let role = v(el,kAXRoleAttribute) as? String ?? "?"
        if i < 25 { fputs("node \(i) depth \(d) \(role)\n", stderr) }
        if role == "AXWebArea" || role == "AXWindow" { fputs("\(role) pos=\(String(describing:v(el,kAXPositionAttribute))) size=\(String(describing:v(el,kAXSizeAttribute))) url=\(String(describing:v(el,kAXURLAttribute)))\n",stderr) }
        if d < 12, let children = v(el,kAXChildrenAttribute) as? [AXUIElement] { q += children.prefix(150).map { ($0,d+1) } }
    }
    exit(1)
}
var output: [String:Any] = ["x":rect.minX,"y":rect.minY,"width":rect.width,"height":rect.height,"window_width":bounds.width]
if CommandLine.arguments.count > 3 {
    let capture = try! captureWindow(window, output: URL(fileURLWithPath: CommandLine.arguments[3]))
    output["capture"] = ["width":capture.width,"height":capture.height,
        "bounds":["x":capture.bounds.minX,"y":capture.bounds.minY,"width":capture.bounds.width,"height":capture.bounds.height]]
    if CommandLine.arguments.count > 5 {
        try! click(window:window, capture:capture, imageX:Double(CommandLine.arguments[4])!, imageY:Double(CommandLine.arguments[5])!)
    }
}
let data = try! JSONSerialization.data(withJSONObject:output)
print(String(data:data, encoding:.utf8)!)
'''
    path = folder / "viewport-check.swift"
    path.write_text(source)
    binary = folder / "viewport-check"
    subprocess.run(["swiftc", "-module-cache-path", str(root / ".build/module-cache"), str(path), "-o", str(binary)], check=True)
    actual = json.loads(subprocess.check_output([str(binary), str(pid), url], text=True))
    assert abs(actual["width"] - expected["width"]) < 3, (actual, expected)
    assert abs(actual["height"] - expected["height"]) < 3, (actual, expected)
    assert actual["window_width"] - actual["width"] > 150, actual
    print("PASS macOS website viewport matches resized content with the actual side panel open", flush=True)
    return binary


@contextlib.contextmanager
def panel_dashboard():
    sys.path.insert(0, str(root.parent / "gui-web-agent/src"))
    from dashboard.hitl_bridge import DashboardHITLBridge
    from dashboard.server import DashboardServer
    from dashboard.task_runner import DashboardTaskRunner
    bridge = DashboardHITLBridge(input_fallback=False, hitl_timeout_s=10)
    dashboard = DashboardServer(bridge, port=0, browser_on_laptop=True)
    runner = DashboardTaskRunner(bridge)
    dashboard.task_submitter = runner.submit
    dashboard.serve_in_background()
    until(lambda: dashboard._httpd is not None)
    answers = []
    def execute(job):
        answer = bridge.ask_result("Which fixture colour should I use?")
        answers.append(answer)
        return {"success": answer == {"status":"answered","answer":"Blue"}, "answer":"Fixture task completed"}
    worker = threading.Thread(target=lambda: runner.run_next(execute, timeout=20), daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{dashboard._httpd.server_address[1]}", bridge, answers
    finally:
        dashboard.shutdown()

class Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            content = f"""<label>Name <input id="name"></label>
            <select id="meal"><option>Veg</option><option value="nv">Non Veg</option></select>
            <button id="network" onclick="fetch('/blocked?password=SECRET')">Network</button>
            <a id="download" href="/receipt">Receipt</a>
            <button id="session" onclick="localStorage.setItem('fixture-session', 'retained'); document.cookie='fixture=retained; Path=/'">Set fixture session</button>
            <iframe src="http://localhost:{self.server.server_port}/child"></iframe>"""
        elif path == "/child":
            content = """<input id="inside" aria-label="Iframe input"
            oninput="document.querySelector('output').textContent = this.value"><output></output>"""
        elif path == "/receipt":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", 'attachment; filename="sample-receipt.txt"')
            self.end_headers()
            self.wfile.write(b"only a local fixture")
            return
        else:
            self.send_response(403 if path == "/blocked" else 404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(content.encode())
    def log_message(self, *args): pass

class CDP:
    def __init__(self, url):
        self.ws = websocket.create_connection(url, timeout=15, suppress_origin=True)
        self.count = 0
    def call(self, method, _session=None, **params):
        self.count += 1
        payload = {"id": self.count, "method": method, "params": params}
        if _session:
            payload["sessionId"] = _session
        self.ws.send(json.dumps(payload))
        while True:
            result = json.loads(self.ws.recv())
            if result.get("id") == self.count:
                if "error" in result:
                    raise RuntimeError(result["error"])
                return result.get("result", {})
    def js(self, expression, *, user_gesture=False, session_id=None):
        result = self.call("Runtime.evaluate", expression=expression, awaitPromise=True,
                           returnByValue=True, userGesture=user_gesture, _session=session_id)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"].get("exception", result["exceptionDetails"]))
        return result["result"].get("value")
    def close(self):
        self.ws.close()

def transport(folder):
    runtime = str(folder / "transport")
    boot = ("import browser_bridge as b; from pathlib import Path; "
            f"b.RUNTIME=Path({runtime!r}); b.ADDRESS=b.RUNTIME/'chrome.sock'; "
            "b.host('chrome-extension://'+'a'*32+'/')")
    with subprocess.Popen([sys.executable, "-c", boot], cwd=root,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as host:
        try:
            def check_socket():
                if host.poll() is not None:
                    raise RuntimeError(host.stderr.read().decode())
                return Path(runtime, "chrome.sock").exists()
            until(check_socket)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(3)
                connection.connect(str(Path(runtime, "chrome.sock")))
                connection.sendall(b'{"command":"inspect","args":{"tab":8}}\n')
                size, = struct.unpack("=I", host.stdout.read(4))
                message = json.loads(host.stdout.read(size))
                assert message["command"] == "inspect" and message["args"] == {"tab": 8}
                response = json.dumps({"id":message["id"], "result":{"id":8,"frames":[{"frame":0}]}}).encode()
                host.stdin.write(struct.pack("=I", len(response)) + response)
                host.stdin.flush()
                assert json.loads(connection.makefile("rb").readline()) == {"result":{"id":8,"frames":[{"frame":0}]}}
            host.stdin.close()
            assert host.wait(timeout=4) == 0 and not Path(runtime, "chrome.sock").exists()
            print("PASS native messaging socket, framing, correlation and cleanup", flush=True)
        finally:
            if host.poll() is None: host.kill()


def integration(chrome, visible, side_panel=False):
    with tempfile.TemporaryDirectory(dir="/tmp") as temp, http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site) as site:
        folder = Path(temp)
        transport(folder)
        thread = threading.Thread(target=site.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{site.server_port}"
        extension = folder / "extension"
        shutil.copytree(root / "extension", extension)
        (extension / "fixture-panel-open.html").write_text('<button id="open">Open panel</button><script src="fixture-panel-open.js"></script>')
        (extension / "fixture-panel-open.js").write_text('document.getElementById("open").onclick = () => chrome.sidePanel.open({windowId:Number(new URL(location.href).searchParams.get("window"))});')
        with (extension / "worker.js").open("a") as worker:
            worker.write("""
    globalThis.fixtureAttach = async url => {
      const [tab] = (await chrome.tabs.query({})).filter(tab => tab.url === url);
      await attach(tab);
      session.port.onDisconnect.addListener(() => { globalThis.fixtureNativeError = chrome.runtime.lastError?.message; });
      return tab.id;
    };

    """)
        profile = folder / "user"
        flags = [
            "--enable-logging=stderr", "--log-level=1", "--no-first-run", "--no-default-browser-check",
            "--disable-background-networking", "--disable-sync",
            f"--user-data-dir={profile}", "--remote-debugging-port=0",
            f"--disable-extensions-except={extension}", f"--load-extension={extension}",
            origin + "/",
        ]
        if not visible and not side_panel:
            flags.insert(0, "--headless")
        if side_panel:
            flags.insert(0, "--force-renderer-accessibility")
        with (folder / "chrome.stderr").open("w+") as logs, subprocess.Popen(
            [str(chrome), *flags], stdout=subprocess.DEVNULL, stderr=logs
        ) as browser:
            try:
                def endpoint():
                    if browser.poll() is not None:
                        logs.seek(0)
                        raise RuntimeError(f"Chrome exited {browser.returncode}: {logs.read()[:2000]}")
                    path = profile / "DevToolsActivePort"
                    if path.exists():
                        values = path.read_text().splitlines()
                        if len(values) == 2: return values
                port, ws_path = until(endpoint)
                downloads = folder / "downloads"
                with contextlib.closing(CDP(f"ws://127.0.0.1:{port}{ws_path}")) as supervisor:
                    supervisor.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=str(downloads))
                    def targets():
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as response:
                            return json.load(response)
                    worker = until(lambda: next((t for t in targets() if t["type"] == "service_worker" and t["url"].endswith("/worker.js")), None))
                    page = until(lambda: next((t for t in targets() if t["type"] == "page" and t["url"] == origin + "/"), None))
                    with contextlib.closing(CDP(worker["webSocketDebuggerUrl"])) as js, contextlib.closing(CDP(page["webSocketDebuggerUrl"])) as web:
                        until(lambda: web.js("!!document.querySelector('#name')"))
                        extension_id = worker["url"].split("/")[2]
                        native_hosts = profile / "NativeMessagingHosts"
                        native_hosts.mkdir(exist_ok=True)
                        runtime = folder / "browser-rpc"
                        launcher = folder / "host.sh"
                        shutil.copy2(root / "browser_bridge.py", folder / "browser_bridge.py")
                        boot = (
                            f"import sys; sys.path.insert(0, {str(folder)!r}); "
                            f"import browser_bridge as b; from pathlib import Path; "
                            f"b.RUNTIME=Path({str(runtime)!r}); b.ADDRESS=b.RUNTIME/'chrome.sock'; b.host(sys.argv[1])"
                        )
                        launcher.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(boot)} \"$@\"\n")
                        launcher.chmod(0o700)
                        host = browser_bridge.HOST
                        (native_hosts / f"{host}.json").write_text(json.dumps({
                            "name": host, "description": "Local browser fixture",
                            "path": str(launcher), "type": "stdio",
                            "allowed_origins": [f"chrome-extension://{extension_id}/"],
                        }))
                        browser_bridge.RUNTIME = runtime
                        browser_bridge.ADDRESS = runtime / "chrome.sock"
                        until(lambda: js.js("typeof globalThis.fixtureAttach === 'function'"))
                        root_id = js.js(f"fixtureAttach({json.dumps(origin + '/')})")
                        try:
                            until(lambda: browser_bridge.ADDRESS.exists())
                        except AssertionError:
                            logs.seek(0)
                            print(js.js("globalThis.fixtureNativeError"))
                            print("\n".join(line for line in logs if any(k in line.lower() for k in ("native", "runtimeerror", "traceback", "python", "bridge", "permission", "error:")))[-4500:])
                            raise
                        def call(name, **args):
                            return browser_bridge.request(name, args)

                        def page_loaded(tab_id, path):
                            return any(frame["frame"] == 0 and frame.get("url") == origin + path
                                       and frame.get("ready") in {"interactive", "complete"}
                                       for frame in call("inspect", tab=tab_id)["frames"])
                        frame_data = until(lambda: (state if (state := call("inspect")) and len(state["frames"]) >= 2 else None))
                        top, child = sorted(frame_data["frames"], key=lambda frame: frame["frame"])
                        assert not top.get("unavailable") and not child.get("unavailable"), frame_data
                        assert call("query", frame=child["frame"], selector="#inside")["count"] == 1
                        assert call("fill", frame=child["frame"], document=child["document"], selector="#inside", value="iframe Value")["dispatched"]
                        child_after_fill = next(frame for frame in call("inspect")["frames"]
                                                if frame["frame"] == child["frame"])
                        assert "iframe Value" in child_after_fill["text"]
                        assert child_after_fill["focus"]["editable"]
                        assert child_after_fill["focus"]["value"] == "iframe Value"
                        assert call("fill", document=top["document"], selector="#name", value="Fixture name")["dispatched"]
                        assert web.js("document.querySelector('#name').value") == "Fixture name"
                        assert call("select", document=top["document"], selector="#meal", by="label", value="Non Veg")["dispatched"]
                        assert web.js("document.querySelector('#meal').value") == "nv"
                        top_after_select = next(frame for frame in call("inspect")["frames"]
                                                if frame["frame"] == 0)
                        assert top_after_select["focus"]["options"][1]["selected"]
                        assert call("stable")["stable"]
                        print("PASS inspect, query, and fill across iframe origins, top-frame fill and select, and DOM stability", flush=True)
                        assert call("click", document=top["document"], selector="#network")["dispatched"]
                        response = until(lambda: next((e for e in call("events")["events"] if e.get("status") == 403 and e["url"].endswith("/blocked")), None))
                        assert "SECRET" not in json.dumps(response)
                        assert response["url"] == origin + "/blocked"
                        print("PASS selector click and HTTP 403 event with the query string removed", flush=True)
                        assert call("click", document=top["document"], selector="#session")["dispatched"]
                        assert call("reload")["dispatched"]

                        def reloaded():
                            page = call("inspect")
                            return next((frame for frame in page["frames"] if frame["frame"] == 0
                                         and frame.get("ready") in {"interactive", "complete"}
                                         and frame["document"] != top["document"]), None)

                        current_top = until(reloaded)
                        assert web.js("localStorage.getItem('fixture-session')") == "retained"
                        assert "fixture=retained" in web.js("document.cookie")
                        try:
                            call("click", document=top["document"], selector="#network")
                            raise AssertionError("stale action was accepted")
                        except RuntimeError as e:
                            assert "Document has changed" in str(e), str(e)
                        print("PASS reload preserves the fixture cookie and localStorage, and blocks the old document ID", flush=True)
                        assert call("click", document=current_top["document"], selector="#download")["dispatched"]
                        until(lambda: (downloads / "sample-receipt.txt").is_file())
                        entries = until(lambda: call("downloads")["downloads"])
                        assert entries[0]["state"] == "complete" and entries[0]["tab"] == root_id, entries
                        copied = browser_bridge.save_download(entries[0]["id"], folder / "copied")
                        assert Path(copied["path"]).read_bytes() == b"only a local fixture"
                        try:
                            browser_bridge.save_download(entries[0]["id"], folder / "copied")
                            raise AssertionError("existing file was overwritten")
                        except FileExistsError:
                            pass
                        print("PASS attributed download completes and is copied without overwrite", flush=True)
                        new = call("open", url=origin + "/child")
                        assert new["id"] != root_id and new["window"] == frame_data["window"]
                        until(lambda: page_loaded(new["id"], "/child"))
                        child_target = until(lambda: next((t for t in targets() if t["type"] == "page"
                                                           and t["url"] == origin + "/child"), None))
                        with contextlib.closing(CDP(child_target["webSocketDebuggerUrl"])) as child_web:
                            # Chrome can skip history entries created without user activation.
                            assert child_web.js("navigator.userActivation.hasBeenActive", user_gesture=True)
                        call("navigate", tab=new["id"], url=origin + "/")
                        until(lambda: page_loaded(new["id"], "/"))
                        assert call("back", tab=new["id"])["dispatched"]
                        until(lambda: page_loaded(new["id"], "/child"))
                        assert call("forward", tab=new["id"])["dispatched"]
                        until(lambda: page_loaded(new["id"], "/"))
                        assert call("focus", tab=root_id)["active"] == root_id
                        assert call("close", tab=new["id"])["closed"] == new["id"]
                        try:
                            call("navigate", tab=99999, url=origin + "/")
                            raise AssertionError("unowned tab was accepted")
                        except RuntimeError as e:
                            assert "outside the attached session" in str(e), str(e)
                        print("PASS open in the same window, navigate, back, forward, focus, close, and reject an unrelated tab", flush=True)
                        if side_panel:
                            desktop_width = web.js("innerWidth")
                            launcher_url = f"chrome-extension://{extension_id}/fixture-panel-open.html?window={frame_data['window']}"
                            launcher_tab = js.js(f"chrome.tabs.create({{url:{json.dumps(launcher_url)}}})")
                            launch_target = until(lambda: next((t for t in targets() if t["url"] == launcher_url), None))
                            with contextlib.closing(CDP(launch_target["webSocketDebuggerUrl"])) as launch:
                                until(lambda: launch.js("!!document.getElementById('open')"))
                                launch.js("document.getElementById('open').click()", user_gesture=True)
                            panel_target = until(lambda: next((t for t in targets()
                                if t["url"].endswith("/sidepanel.html")), None))
                            js.js(f"chrome.tabs.remove({launcher_tab['id']})")
                            call("focus", tab=root_id)
                            with contextlib.closing(CDP(panel_target["webSocketDebuggerUrl"])) as panel:
                                until(lambda: "Chrome attached" in (panel.js("document.getElementById('bridge-state')?.textContent") or ""))
                                assert js.js("chrome.sidePanel.getOptions({}).then(options => options.path)") == "sidepanel.html"
                                until(lambda: call("inspect").get("side_panel_open"))
                                call("stable", quiet_ms=500, timeout_ms=5000)
                                native_probe = check_native_viewport(folder, browser.pid, origin + "/",
                                    web.js("({width:innerWidth,height:innerHeight})"))
                                panel.js(f"document.getElementById('dashboard-url').value={json.dumps(origin)}; document.getElementById('connect-form').requestSubmit()")
                                until(lambda: panel.js("document.getElementById('agent-chat').src") == origin + "/?panel=1")
                                panel.js("document.getElementById('dashboard-url').value='https://example.org'; document.getElementById('connect-form').requestSubmit()")
                                until(lambda: "127.0.0.1" in panel.js("document.getElementById('panel-notice').textContent"))
                                with panel_dashboard() as (dashboard_url, dashboard_bridge, answers):
                                    panel.js(f"document.getElementById('dashboard-url').value={json.dumps(dashboard_url)}; document.getElementById('connect-form').requestSubmit()")
                                    frame_target = until(lambda: next((target for target in supervisor.call("Target.getTargets")["targetInfos"]
                                        if target["type"] == "iframe" and target["url"].startswith(dashboard_url + "/")), None))
                                    session_id = supervisor.call("Target.attachToTarget", targetId=frame_target["targetId"], flatten=True)["sessionId"]
                                    def chat_js(expression):
                                        return supervisor.js(expression, session_id=session_id)
                                    until(lambda: chat_js("!!document.getElementById('task-url') && !document.getElementById('answer-input').disabled"))
                                    # No Fit click is needed, including after upgrading from a manual preference.
                                    assert panel.js("document.querySelectorAll('#fit-website,#zoom-out,#zoom-in,#reset-zoom').length") == 0
                                    js.js(f"chrome.storage.session.set({{['venusWebsiteView-'+{frame_data['window']}]:{{mode:'normal'}}}})")
                                    dashboard_bridge.set_status("EXECUTING", "Fixture action in progress")
                                    until(lambda: panel.js("taskState === 'EXECUTING'"))
                                    locked_zoom = js.js(f"chrome.tabs.getZoom({root_id})")
                                    rejected = panel.js("panelMessage('PANEL_VIEW', {action:'out',tab:websiteTab})")
                                    assert "disabled" in rejected["error"]
                                    assert js.js(f"chrome.tabs.getZoom({root_id})") == locked_zoom
                                    applied = call("prepare_view", tab=root_id)
                                    assert applied["changed"] and applied["mode"] == "auto" and applied["zoom"] < .95
                                    call("stable", quiet_ms=300, timeout_ms=3000)
                                    fitted = js.js(f"chrome.tabs.getZoom({root_id})")
                                    assert not call("prepare_view", tab=root_id)["changed"], "Repeated observation changed the fitted coordinates"
                                    until(lambda: web.js("innerWidth") >= desktop_width * .97)
                                    other_tab = js.js(f"chrome.tabs.create({{url:{json.dumps(origin + '/child')}, active:false}})")
                                    web.js(f"""const edge = document.createElement('button'); edge.id='fit-edge';
                                        edge.textContent='Right edge'; edge.style='position:absolute;top:200px;left:{desktop_width - 100}px;width:80px;height:40px';
                                        edge.onclick=()=>document.body.dataset.nativeFitClick='yes'; document.body.append(edge)""")
                                    call("stable", quiet_ms=300, timeout_ms=3000)
                                    actual = json.loads(subprocess.check_output([str(native_probe), str(browser.pid), origin + "/", str(folder / "fit.png")], text=True))
                                    top = next(frame for frame in call("inspect")["frames"] if frame["frame"] == 0)
                                    image_scale = actual["capture"]["width"] / actual["capture"]["bounds"]["width"]
                                    assert all(abs(actual[key] * image_scale - top["viewport"][key] * top["viewport"]["scale"]) < 10 for key in ("width", "height"))
                                    from agent.mac_venus import _screen_controls
                                    mapped = _screen_controls(top, {**actual["capture"], "content_bounds":actual})
                                    edge = next(control["bbox"] for control in mapped if control["text"] == "Right edge")
                                    call("focus", tab=root_id)
                                    subprocess.run([str(native_probe), str(browser.pid), origin + "/", str(folder / "click.png"),
                                                    str(edge["x"] + edge["width"] / 2), str(edge["y"] + edge["height"] / 2)], check=True, stdout=subprocess.DEVNULL)
                                    until(lambda: web.js("document.body.dataset.nativeFitClick") == "yes")
                                    # A fixed-width desktop layout must also fit without horizontal clipping.
                                    web.js(f"const wide=document.createElement('div'); wide.id='fixed-wide'; wide.style='width:{desktop_width * 1.5}px;height:40px'; document.body.append(wide)")
                                    for _ in range(4):
                                        result = call("prepare_view", tab=root_id)
                                        if not result["changed"]:
                                            break
                                        call("stable", quiet_ms=300, timeout_ms=3000)
                                    assert web.js("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1"), "Fixed-width content was still cropped"
                                    assert js.js(f"chrome.tabs.getZoom({root_id})") < fitted
                                    assert not call("prepare_view", tab=root_id)["changed"]
                                    # Report the browser zoom limit instead of looping forever on impossible widths.
                                    web.js("document.getElementById('fixed-wide').style.width='100000px'")
                                    call("prepare_view", tab=root_id)
                                    limited = call("prepare_view", tab=root_id)
                                    assert limited["fit_limited"] and not limited["pending"] and not limited["changed"]
                                    call("navigate", tab=root_id, url=origin + "/child")
                                    until(lambda: page_loaded(root_id, "/child"))
                                    call("prepare_view", tab=root_id)
                                    assert abs(js.js(f"chrome.tabs.getZoom({root_id})") - fitted) < .011, "New page was not fitted automatically"
                                    child = call("open", tab=root_id, url=origin + "/child")
                                    until(lambda: page_loaded(child["id"], "/child"))
                                    call("prepare_view", tab=child["id"])
                                    assert abs(js.js(f"chrome.tabs.getZoom({child['id']})") - fitted) < .011, "New task tab was not fitted automatically"
                                    call("focus", tab=root_id)
                                    call("close", tab=child["id"])
                                    call("navigate", tab=root_id, url=origin + "/")
                                    until(lambda: page_loaded(root_id, "/"))
                                    call("prepare_view", tab=root_id)
                                    call("stable", quiet_ms=1800, timeout_ms=3000)
                                    assert not call("prepare_view", tab=root_id)["changed"]
                                    assert js.js(f"chrome.tabs.getZoom({other_tab['id']})") == 1, "Automatic fitting changed an unrelated tab"
                                    js.js(f"chrome.tabs.remove({other_tab['id']})")
                                    dashboard_bridge.set_status("IDLE", "Fixture checks complete")
                                    until(lambda: panel.js("taskState === 'IDLE'"))
                                    print("PASS automatic fit needs no selection, handles fixed-width pages, stays stable, fits new pages and task tabs, rejects manual resizing, and preserves native click alignment", flush=True)
                                    chat_js(f"document.getElementById('task-url').value={json.dumps(origin)}; document.getElementById('answer-input').value='Read the fixture'; document.getElementById('answer-form').requestSubmit()")
                                    until(lambda: bool(dashboard_bridge.active_requests()))
                                    until(lambda: chat_js("!document.getElementById('attention-banner').classList.contains('hidden')"))
                                    until(lambda: "Your answer is needed" in panel.js("document.getElementById('panel-notice').textContent"))
                                    subprocess.run([str(native_probe), str(browser.pid), origin + "/", "/tmp/venus-sidepanel-full.png"], check=True, stdout=subprocess.DEVNULL)
                                    chat_js("document.getElementById('answer-input').value='Blue'; document.getElementById('answer-form').requestSubmit()")
                                    until(lambda: bool(answers))
                                    assert answers == [{"status":"answered","answer":"Blue"}]
                                    until(lambda: "Fixture task completed" in chat_js("document.getElementById('chat').innerText"))
                                print("PASS actual extension iframe starts a task, displays the paused question, accepts a reply, and reports the result", flush=True)
                            print("PASS native Chrome side panel opens, detects attached tab, connects locally, and rejects remote dashboard URLs", flush=True)
                        if visible:
                            input("Press Return to close the test browser. ")
            finally:
                if browser.poll() is None: browser.terminate()
                site.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", type=Path, help="path to the Chrome for Testing executable")
    parser.add_argument("--visible", action="store_true", help="show the temporary browser window")
    parser.add_argument("--side-panel", action="store_true", help="test the actual side panel in a headed disposable Chrome")
    options = parser.parse_args()
    chrome = options.chrome or find_test_chrome()
    if chrome is None or not chrome.is_file():
        parser.error("Chrome for Testing not found. Supply its executable with --chrome.")
    integration(chrome, options.visible, options.side_panel)
