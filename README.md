<div align="center">

# Autonomous GUI web agent with visual grounding

**Give UI-Venus-2 a website and a task. Watch it work in a real browser, with Agent Chat beside the page.**

Mac Chrome · Ubuntu Chrome · Ubuntu virtual Chromium

[Quick start](#quick-start) · [Run modes](#choose-your-browser) · [Model connection](#connect-ui-venus-2) · [Troubleshooting](#troubleshooting)

</div>

![IRCTC browser automation demo](assets/IRCTC_gif.gif)

<div align="center"><sub>IRCTC demonstration: the agent reaches the payment step and stops. No payment is shown as completed.</sub></div>

## What you get

- **A task box next to the website.** Enter a URL and instruction in Agent Chat; answer agent questions there while watching the browser.
- **Three browser options.** Use ordinary Chrome on macOS or Ubuntu, or run Chromium inside a visible Ubuntu desktop through noVNC.
- **A separate model server.** The browser machine connects to an OpenAI-compatible UI-Venus-2 endpoint. Model weights and GPU software are not bundled here.
- **Human handoff.** Handle sign-in, OTP, CAPTCHA, and other site challenges in the visible browser when requested.
- **A clear payment boundary.** Write the stopping point into the task. For example: “Stop at the payment page; do not pay or confirm a purchase.”

```mermaid
flowchart LR
    U[You: website + task] --> C[Agent Chat]
    C --> A[GUI Web Agent]
    A <--> V[UI-Venus-2 API]
    A --> B{Browser mode}
    B --> M[Mac Chrome + native controller]
    B --> L[Ubuntu Chrome + X11 controller]
    B --> X[Virtual Chromium + noVNC]
    M & L & X --> C
```

## Quick start

Requirements: **Python 3.10+**, an accessible **UI-Venus-2-9B API**, and either macOS with Google Chrome or Ubuntu Linux. The Ubuntu native controller requires an **X11** desktop session. The virtual mode requires Ubuntu packages that the setup wizard can install with `sudo`.

```bash
cd /path/to/GUI_FINAL
chmod +x setup.sh
./setup.sh
```

The wizard chooses the local browser mode, creates `GUI_FINAL/.venv`, installs only that mode's Python dependencies, builds the Swift controller on Mac or installs Playwright Chromium for virtual mode, and guides Chrome extension registration where needed. It saves the selected API URL and mode in the Git-ignored `.env.local` file. It never downloads model weights or asks for an account password.

Check prerequisites later without changing files:

```bash
./setup.sh --check
```

### Folder map

| Path | Purpose |
| --- | --- |
| `gui-web-agent/` | UI-Venus-2 task loop and dashboard |
| `mac_chrome_controller/` | macOS Swift controller and Chrome side panel extension |
| `ubuntu_chorme_controller/` | Ubuntu X11 controller and separate Chrome side panel extension |
| `assets/IRCTC_gif.gif` | Short demo shown above |
| `setup.sh` | Guided local setup |

The spelling **`chorme`** is part of the existing Ubuntu folder name. Keep it unchanged because the runner refers to that path.

## Connect UI-Venus-2

Start the model server on your GPU machine and verify that its `/v1/models` response lists `UI-Venus-2-9B`. A local server typically uses `http://127.0.0.1:8000/v1`. Run vLLM in its **own server environment**, separate from this repository's `.venv`:

```bash
vllm serve /absolute/path/to/UI-Venus-2-9B \
  --served-model-name UI-Venus-2-9B \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.40
```

Adjust model length and GPU allocation to your machine. If the browser runs on your Mac and the model runs on a remote Ubuntu server, open an SSH tunnel **in a separate Mac Terminal** and leave it running:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18000:127.0.0.1:8000 \
  -p YOUR_SSH_PORT USER@SERVER
curl -fsS http://127.0.0.1:18000/v1/models
```

Enter `http://127.0.0.1:18000/v1` in the Mac setup wizard. For a browser on the same Ubuntu server as vLLM, use `http://127.0.0.1:8000/v1`. The browser machine only needs the API connection, not the model weights.

## Choose your browser

The setup wizard prints the command for your selected mode. These are the same commands, shown here for later runs. Run them from `GUI_FINAL` after setup:

```bash
cd /path/to/GUI_FINAL
source .venv/bin/activate
source .env.local
```

### 1. Ordinary Mac Chrome

Grant your Terminal app **Accessibility** and **Screen Recording** in macOS **System Settings → Privacy & Security**. In Google Chrome, open `chrome://extensions`, enable Developer mode, and load `mac_chrome_controller/extension` unpacked. Paste its extension ID into the setup wizard, then reload the extension. Open an HTTP(S) tab and click **Venus Mac Chrome Bridge** to attach it. The bridge badge should show **ON**.

```bash
cd gui-web-agent
python3 scripts/run_task_dashboard.py \
  --venus2 --method coordinate --mac-controller --mac-new-tab \
  --venus-api-url "$VENUS_API_URL" --venus-model UI-Venus-2-9B \
  --dashboard-host 127.0.0.1 --dashboard-port 3001 \
  --venus-max-steps 120
```

Enter the website and task in the Chrome side panel. The agent opens the requested website in a new tab. If the extension is already installed, you only need to reload it after replacing its files.

### 2. Ordinary Ubuntu Chrome

Run inside the **same Ubuntu X11 desktop** that displays Chrome. Verify `echo "$XDG_SESSION_TYPE"` prints `x11` and `echo "$DISPLAY"` is set. Load `ubuntu_chorme_controller/extension` through `chrome://extensions`, enter its ID into setup, reload it, and attach an ordinary HTTP(S) tab. This extension has a separate native host from the Mac extension.

```bash
cd ubuntu_chorme_controller
python3 controller.py permissions
python3 browser_bridge.py call tabs
python3 smoke_test.py
python3 run_dashboard.py \
  --venus-api-url "$VENUS_API_URL" --venus-model UI-Venus-2-9B \
  --dashboard-port 3001 --venus-max-steps 120
```

The smoke test should print `PASS` before you try a live website. Use the Chrome side panel for the URL, task, and replies.

### 3. Virtual Chromium on Ubuntu

The dashboard starts a visible browser on X display `:99` and serves it alongside Agent Chat. Setup installs Playwright Chromium; the display stack needs `Xvfb`, `x11vnc`, `websockify`, and noVNC.

```bash
cd gui-web-agent
bash scripts/dashboard_stack_start.sh
export DISPLAY=:99
python3 scripts/run_task_dashboard.py \
  --venus2 --method coordinate --no-headless \
  --deny-browser-permission-prompts \
  --venus-api-url "$VENUS_API_URL" --venus-model UI-Venus-2-9B \
  --dashboard-host 127.0.0.1 --dashboard-port 3000 \
  --venus-max-steps 120
```

Open `http://127.0.0.1:3000` on that Ubuntu machine. From another computer, use an SSH local forward and open `http://127.0.0.1:3000` there:

```bash
ssh -N -L 127.0.0.1:3000:127.0.0.1:3000 -p YOUR_SSH_PORT USER@SERVER
```

## Try a bounded task

In Agent Chat, set **Website** to `https://www.irctc.co.in/` and give a task such as:

> Find an available train for my route and date. Ask me for any missing passenger details; never invent them. Let me handle login, OTP, and CAPTCHA directly in the browser. Review the train, fare, and passenger details. Stop when the payment page appears. Do not click Pay, enter payment details, or complete a purchase.

The IRCTC demo above illustrates a booking flow. Actual availability, fares, challenge screens, and site behavior can change between runs.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `No browser attached` | Load the correct extension, register its ID, reload it, then click the bridge icon on an HTTP(S) tab. |
| Mac permissions denied | Enable Accessibility and Screen Recording for the Terminal app; restart that app and rerun `./setup.sh --check`. |
| Ubuntu controller cannot see Chrome | Use the same X11 `DISPLAY` session as Chrome; verify `controller.py list` and the attached tab. |
| Model unavailable | Check `/v1/models`, server process, and any SSH tunnel. The setup wizard does not start vLLM. |
| Virtual dashboard is blank | Confirm `DISPLAY=:99`, run `dashboard_stack_start.sh`, and check that port 3000 is forwarded to the machine running the dashboard. |
| Agent asks for human input | Complete login, OTP, or CAPTCHA in the visible browser, then reply through Agent Chat. |

For detailed controller behavior, see the [Mac controller guide](mac_chrome_controller/README.md), [Ubuntu controller guide](ubuntu_chorme_controller/README.md), and [agent guide](gui-web-agent/README.md).

## Publish this as one GitHub repository

These source folders currently include their **own local `.git` histories**. Git treats a directory containing another repository as an embedded repository. Make a clean export copy for a single GitHub repository; leave the working originals intact:

```bash
mkdir -p /path/to/GUI_FINAL-public
rsync -a --exclude='.git/' --exclude='.venv/' --exclude='.env.local' \
  --exclude='.build/' --exclude='bin/' --exclude='captures/' \
  --exclude='__pycache__/' --exclude='.DS_Store' \
  /path/to/GUI_FINAL/ /path/to/GUI_FINAL-public/
cd /path/to/GUI_FINAL-public
git init
git add .
git status --short
```

Review the staged files, especially the demo GIF, before creating a public commit. The GIF shows an IRCTC account and passenger name in the browser. If those details are private, replace or redact the demo before publishing.

---

<div align="center"><sub>Run locally · Keep the browser visible · Verify important actions before submitting them</sub></div>
