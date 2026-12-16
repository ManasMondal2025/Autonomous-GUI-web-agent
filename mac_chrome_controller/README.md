# macOS Chrome controller — first browser test

The Swift CLI operates an **already open, ordinary Google Chrome window** using native macOS mouse, keyboard, and screen capture APIs. The optional Chrome extension provides DOM inspection, selector actions, tab management, and browser events through a local Python CLI. You choose each action. Start with the Swift CLI for desktop input or use the extension when you need information from Chrome.

## Build

```bash
cd /Users/manasmondal/Desktop/gui-new/mac_chrome_controller
mkdir -p bin
mkdir -p .build/module-cache
swiftc -module-cache-path .build/module-cache controller.swift -o bin/chrome-controller
```

In macOS **System Settings → Privacy & Security**, grant your terminal app **Accessibility** and **Screen Recording**, then restart the terminal. Check with:

```bash
./bin/chrome-controller permissions
./bin/chrome-controller list
```

Open regular Chrome yourself and navigate to the site. The list prints window IDs. Select the right window:

```bash
./bin/chrome-controller run WINDOW_ID
```

Before using a live site, paste this address into a spare tab in the existing Chrome window. Press Return and wait for **Native Controller Ready**.

```text
file:///Users/manasmondal/Desktop/gui-new/mac_chrome_controller/smoke_fixture.html
```

Run the check from Terminal with that window's ID from `list`:

```bash
./bin/chrome-controller smoke-test WINDOW_ID
```

The check uses the fixture you opened. If it asks you to bring that window forward, switch to it without clicking inside the test page. A passing run prints `PASS` and saves `captures/smoke-before.png` and `captures/smoke-after.png`. Reload the fixture before repeating the test.

To search in Chrome, use the window's ID:

```bash
./bin/chrome-controller search WINDOW_ID "Air India"
```

The controller leaves the Google results open in that window. It reuses a selected New Tab, including on retry. From a loaded page it sends Command-T once.

At the `chrome>` prompt:

```text
capture
click 500 300
capture
type Kolkata
key tab
scroll 400
type-private
quit
```

`capture` saves `captures/latest.png`. Open that PNG in Preview to read pixel coordinates, or watch the Chrome window directly. `click X Y` uses **PNG pixel coordinates** from the last capture. Capture again after a click, scroll, or window resize. The controller brings Chrome forward before input and stops if a different Chrome window is in front.

`type-private` reads text without echoing it in the terminal. This program does not save typed text, but screenshots may contain personal data. Keep or delete `captures/` accordingly.

The `run` prompt also supports `doubleclick X Y`, `hover X Y`, `hold X Y MS`, `drag X Y X2 Y2`, `scroll VERTICAL HORIZONTAL`, and shortcuts such as `key cmd+a`. Pointer coordinates come from the last PNG. Re-capture before the next pointer action.

## Chrome extension and browser commands

1. In the Chrome profile you want to use, open `chrome://extensions`, turn on **Developer mode**, and choose **Load unpacked**. Select `/Users/manasmondal/Desktop/gui-new/mac_chrome_controller/extension` and copy its extension ID.
2. In Terminal, register the local host. Replace `EXTENSION_ID` with the ID you copied.

   ```bash
   cd /Users/manasmondal/Desktop/gui-new/mac_chrome_controller
   python3 browser_bridge.py install EXTENSION_ID
   ```

3. Open an HTTP or HTTPS page in Chrome and click **Venus Mac Chrome Bridge** in the extensions menu. This opens **Venus Agent Chat** beside the website and attaches the tab if no session is attached. A badge of **ON** marks an attached tab. Clicking the icon again opens the panel; use **Detach** inside the panel to end an idle bridge session. If you see **ERR**, check the extension ID and the service worker's error console on `chrome://extensions`.
4. Run these commands in Terminal.

   ```bash
   python3 browser_bridge.py call tabs
   python3 browser_bridge.py call inspect
   python3 browser_bridge.py call stable '{"quiet_ms":300,"timeout_ms":5000}'
   python3 browser_bridge.py call events '{"after":0}'
   python3 browser_bridge.py call downloads
   ```

The extension operates on the attached tab and its descendants. Commands default to the active tab in that session. Pass `tab` explicitly when you want another attached tab. `open` creates one child tab in the same window. `navigate`, `back`, `forward`, `reload`, `focus`, and `close` work on the session's tabs. `close` is for child tabs. Session login and site storage stay in the Chrome profile you attached. Use a separate Chrome profile if you need separate state.

Use `inspect` to get the browser's `frame` and `document` IDs for the current page. Rectangles are expressed in CSS pixels relative to each frame. A `query` accepts `frame` and `selector`. `click`, `fill`, and `select` also require the last inspected `document`, so a command can't accidentally act on a replacement document after navigation. `fill` accepts `value`; `select` accepts `value` and `by` set to `label`, `value`, or `index`. Selector actions emit DOM events. Use the Swift CLI for OS input. Send `-` in place of a JSON argument to read the object from stdin.

Network events contain method, URL path, status, and failure or redirect details for attached tabs. They omit query strings, fragments, headers, and bodies. The event stream is a bounded in-memory buffer. Reuse the returned `cursor` as `after` to get new events after your previous read. Download entries require a matching unique active-tab referrer, and ambiguous downloads are omitted. `save-download ID DIRECTORY` copies an observed completed download without overwriting an existing destination.

Chrome controls access to protected pages and frames. The extension reports frames it cannot inspect and searches open shadow roots. A `stable` result means the frame stayed quiet over the requested interval. Verify the specific outcome after any action that changes the site. The browser bridge is available as a local Python `request(command, args)` API. The standard runner and benchmark harness use Playwright unless `--mac-controller` is selected.

## Run UI-Venus on ordinary Mac Chrome

### Chat beside the website

The extension now provides a Chrome side panel (Chrome 116 or newer). After updating these files, reload **Venus Mac Chrome Bridge** on `chrome://extensions`. The extension ID and native-host registration stay the same. The controller binary must be rebuilt after changes to `controller.swift`.

Keep the model server and model tunnel running, then start the local Mac task dashboard:

```bash
cd /Users/manasmondal/Desktop/gui-new/gui-web-agent
python3 scripts/run_task_dashboard.py --venus2 --method coordinate --mac-controller --mac-new-tab --venus-api-url http://127.0.0.1:18000/v1 --venus-model UI-Venus-2-9B --dashboard-host 127.0.0.1 --dashboard-port 3001 --venus-max-steps 120
```

Open any ordinary website and click the Venus extension icon. The website stays in the main Chrome area; the side panel accepts a website URL and a task. Click **Start task**. Agent questions appear in a yellow **Your answer is needed — agent paused** banner; reply through **Send answer**. For CAPTCHA or login handoffs, complete the requested step in the website and answer the question in chat. **Sound off / Sound on** controls an optional alert tone. Reopening the panel restores pending questions.

The panel defaults to `http://127.0.0.1:3001`; change this under **Connection** if the Mac dashboard uses another local port. No additional SSH dashboard tunnel is needed. The original standalone dashboard remains available at that local address.

The extension has its own local Git history in this directory. Source, extension icons, and tests are tracked; generated binaries, captures, and Python caches are ignored. Use `git log --oneline` to see snapshots and `git status --short` to see edits. The visual redesign can be reversed with `git revert` using its commit ID. The embedded chat theme lives in the adjacent `gui-web-agent` repository; `patches/dashboard-sidepanel-theme.patch` records that specific style change and can be removed with `git apply -R` from that repository.

The website is fitted automatically to the space beside chat before the agent takes its first screenshot of each new page or task tab. No Fit selection is needed. The controller accounts for the chat width and reduces the size further when the document has horizontal overflow, including pages with fixed desktop widths. Chat stays at its normal size. The panel displays **Automatic width fit** and the applied percentage; manual Fit, − / +, and Reset buttons have been removed. Old manual zoom preferences do not disable automatic fitting.

The chosen size stays fixed for that document unless the window layout changes or additional horizontal overflow needs fitting. Each adjustment happens at an observation boundary; the agent captures the settled layout before planning a click. If the layout changes while the model is planning, the old coordinates are discarded before input. Other tabs keep their own zoom. Reload the extension and restart the Mac dashboard after updating these files.

Fitting concerns page width. Long pages still scroll vertically; carousels keep their own navigation controls. The controller supports page zoom down to 25%; an unusually wide page that still exceeds the viewport at that limit is reported as needing horizontal scrolling.

The controller obtains the actual website viewport from macOS Accessibility when the panel is open, so either panel position can be mapped without treating the panel width as website content. Agent pointer and keyboard input is blocked from interacting with the chat panel. If viewport geometry cannot be verified, observation stops rather than using guessed coordinates.

Verify the actual side panel and local human-input flow in a disposable test profile with `python3 tests/mac_bridge_integration.py --side-panel`. That fixture browser explicitly enables renderer accessibility for the geometry check and never visits a shopping account.

Build the Swift binary after changes to `controller.swift`. On `chrome://extensions`, reload **Venus Mac Chrome Bridge** after changes to extension files, then attach it to any HTTP(S) tab (badge **ON**). Bring that Chrome window forward and get its ID with `./bin/chrome-controller list`. The requested website does not need to be open: the runner opens `--url` in a new tab when the attached tab has a different URL. Add `--mac-new-tab` to always start in a new tab, including when the requested URL is already active. Chrome must be running with a bridge session attached.

Run the agent **on the Mac**, from the project directory. The Venus model may still run on the Ubuntu server; make its API reachable on the Mac, for example with an SSH local port forward to port 8000.

```bash
cd /Users/manasmondal/Desktop/gui-new/gui-web-agent
python3 scripts/run_agent.py \
  --venus2 --method coordinate --mac-controller \
  --mac-window-id WINDOW_ID \
  --venus-api-url http://127.0.0.1:8000/v1 \
  --venus-human-input \
  --url https://www.airindia.com/en-in/book-flights/ \
  --task "Inspect the Air India flight search page and report what is visible. Ask before choosing a flight. Stop before payment." \
  --venus-max-steps 40
```

`--mac-window-id` is optional when the attached tab title identifies one Chrome window, or that window is already frontmost. The agent uses the extension for tab, frame, page text, and network observations. It captures the selected Chrome window and sends click, cursor movement, typing, scrolling, dragging, and shortcuts through the Swift native input controller. Coordinate actions use the entire Chrome-window screenshot, including the toolbar.

The run stops on an Air India 403/406/510 event or its Access Denied page. A model `Finished` action is verified only when `--venus-success-selector` (optionally with `--venus-success-text`) or `--venus-success-download` matches the current attached session. The payment boundary checks URL paths, SPA fragments and payment controls before sending input. Tasks that explicitly request Place Order after approval continue to the final review; the agent must ask for approval of the exact COD total and order details before one Place Order click. If the result is unclear, it stops without retrying. This first Mac agent path accepts Venus coordinate mode.

## Watch the bridge tests

Run the local integration test from `/Users/manasmondal/Desktop/gui-new/mac_chrome_controller` with `websocket-client` and Chrome for Testing available:

```bash
python3 tests/mac_bridge_integration.py --visible
```

The test uses a disposable profile and local fixture pages. Terminal prints each check as it passes, and the test window stays open until you press Return. Leave off `--visible` to run headlessly. Use `--chrome /absolute/path/to/executable` if the script cannot locate Chrome for Testing. The test harness uses Chrome's debug interface to set up the fixture and confirm results. It sends the browser operations under test through the extension and native messaging bridge.

For the first Air India comparison, use the same ordinary Chrome session that works manually. Prepare the search form in that window. Capture the form, use this controller to click **Search once**, then capture the result. If the site rejects that transition, record only the page title and error status. Avoid repeated submissions. This experiment cannot establish that native input will bypass a site restriction; it isolates the input method and browser environment.
