# Ubuntu Chrome controller

This folder provides a controller and Chrome extension for an
**ordinary, visible Google Chrome window in an Ubuntu X11 desktop session**.
The extension handles tabs, DOM inspection, frame queries, downloads, the chat side panel,
and automatic page fitting. `controller.py` captures the website through the
extension, aligns it to the visible X11 window, then sends native mouse and
keyboard events with `xdotool`. It refuses input when the screenshot cannot be
aligned reliably. The task loop and dashboard reuse the shared agent modules.

## Folder layout

The repository root contains the shared agent source and the Ubuntu controller.

```text
Autonomous-GUI-web-agent/
  src/
  ubuntu_chorme_controller/
    extension/
    browser_bridge.py
    controller.py
    venus_linux.py
    run_dashboard.py
```

## Requirements

- A real X11 desktop session running visible Google Chrome 116 or newer.
  `echo "$XDG_SESSION_TYPE"` should report `x11`; `echo "$DISPLAY"` should
  show the session display. Wayland-only sessions are not supported by this
  X11 driver. Chrome should be started normally, without remote-debugging
  flags. A visible Xvfb session can also work, but remote viewing then still
  needs your usual remote desktop tool.
- The UI-Venus model served at an OpenAI-compatible endpoint. If it is on the
  same Ubuntu machine, the default is `http://127.0.0.1:8000/v1`.
- The browser agent Python dependencies, plus this folder's
  `requirements.txt` and `xdotool`.

Start a Terminal inside that same Ubuntu desktop at the repository root:

```bash
sudo apt update
sudo apt install -y xdotool python3-venv
python3 -m venv .venv-ubuntu-controller
source .venv-ubuntu-controller/bin/activate
python3 -m pip install -r requirements-venus-browser.txt -r ubuntu_chorme_controller/requirements.txt
```

The model server can keep its own virtual environment. This controller talks
to the model over HTTP and does not need the model weights locally in its venv.

## Install the separate Ubuntu extension

1. Open `chrome://extensions` in ordinary Ubuntu Chrome.
2. Enable **Developer mode**, then **Load unpacked** and choose
   `ubuntu_chorme_controller/extension`.
3. Copy that extension's 32-character ID from its card.
4. Install the matching native messaging host:

```bash
cd ubuntu_chorme_controller
python3 browser_bridge.py install YOUR_32_CHARACTER_EXTENSION_ID
```

The host is installed only for the current Linux user under
`~/.config/google-chrome/NativeMessagingHosts`. It has its own host name and
runtime socket, separate from the Mac extension. Reload the Ubuntu extension
once after host installation. Open an ordinary HTTP(S) page and click the
**Venus Ubuntu Chrome Bridge** toolbar icon to attach the tab and open chat.

The side panel keeps Attach/Detach, Connection, and Status in one compact row.
Connection and Status open over the chat instead of reducing its height.
Reload the extension at `chrome://extensions` after updating it, then reopen
the panel.

## Local smoke test before the model

From `ubuntu_chorme_controller/`, with Chrome visible and the extension attached:

```bash
python3 controller.py permissions
python3 controller.py list
python3 browser_bridge.py call tabs
python3 smoke_test.py
```

The smoke test opens one temporary localhost tab, checks screenshot alignment,
clicks a button, types into a field, verifies `PASS`, and closes the tab. It
does not touch the model or an external website.

## Run tasks through the Chrome side panel

Run the dashboard from `ubuntu_chorme_controller/`.

```bash
source ../.venv-ubuntu-controller/bin/activate
python3 run_dashboard.py --venus-api-url http://127.0.0.1:8000/v1 --venus-model UI-Venus-2-9B --dashboard-port 3001 --venus-max-steps 120
```

Keep the terminal open. Enter the website URL and task in the extension's
**Agent Chat**. The agent opens the requested website in a new Chrome tab and
uses that same ordinary Chrome window. Questions and replies stay in the side
panel. The controller stops at payment controls and asks you to handle login,
OTP, and CAPTCHA in Chrome.

If more than one Chrome window is visible, run `python3 controller.py list`
and add `--ubuntu-window-id NUMBER` to the dashboard command. If the X11
window loses focus or moves during input, the controller stops that action;
return Chrome to the front and start a fresh task.

## What has been checked here

The Ubuntu code compiles, the extension scripts parse, and automated tests
verify screenshot alignment plus rejection of stale images. A live X11/Chrome
test is required on Ubuntu before trusting real-site actions.
