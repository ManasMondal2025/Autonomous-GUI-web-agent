<div align="center">

<img src="assets/venus-hero.svg" alt="Autonomous GUI web agent with visual grounding" width="100%">

<br>

<img alt="UI-Venus-2-9B" src="https://img.shields.io/badge/Model-UI--Venus--2--9B-885CF6?style=for-the-badge">
<img alt="Mac Chrome with Swift controller" src="https://img.shields.io/badge/macOS-Chrome%20%2B%20Swift-2476FF?style=for-the-badge&logo=googlechrome&logoColor=white">
<img alt="Ubuntu Chrome with X11 controller" src="https://img.shields.io/badge/Ubuntu-Chrome%20%2B%20X11-E95420?style=for-the-badge&logo=ubuntu&logoColor=white">
<img alt="Virtual Chromium with Playwright" src="https://img.shields.io/badge/Virtual-Chromium%20%2B%20Playwright-0E7490?style=for-the-badge">
<img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-24B6A8?style=for-the-badge&logo=python&logoColor=white">

# Autonomous GUI web agent with visual grounding

Give **UI-Venus-2** a website and a task. Follow its actions in Chrome or Chromium, and answer questions in Agent Chat beside the page.

**[🚀 Quick start](#-quick-start)** · **[🎬 Demo](#-demo-irctc-booking-flow)** · **[🧭 Browser modes](#-choose-your-browser)** · **[🔌 Model connection](#-connect-ui-venus-2)**

</div>

---

## 🎬 Demo: IRCTC booking flow

<div align="center">
<img src="assets/IRCTC_gif.gif" alt="IRCTC booking preparation in Chrome with Venus Agent Chat beside the page" width="95%">
<br>
<sub>2× playback · The agent reaches the payment step and stops · No payment is shown as completed</sub>
</div>

---

## ✨ What you can do

| | Capability | In practice |
| :---: | --- | --- |
| 💬 | **Chat beside the website** | Enter the URL and task, watch progress, and answer the agent without switching to Terminal. |
| 👀 | **Visible browser actions** | See clicks, typing, scrolling, and page changes in ordinary Chrome or virtual Chromium. |
| 🧑‍💻 | **Human handoff** | Handle sign-in, OTP, CAPTCHA, and site challenges directly in the browser when requested. |
| 🖥️ | **Three ways to run** | Mac Chrome, Ubuntu X11 Chrome, or an Ubuntu Chromium desktop through noVNC. |
| 🔌 | **Remote model support** | Connect the browser machine to a UI-Venus-2 API on a separate GPU server. |
| 🛑 | **Task boundaries** | State exactly where the agent should stop, such as the payment page or final review. |

> [!IMPORTANT]
> Model weights and GPU serving software are **not bundled**. This repository provides the browser agent, controllers, dashboard, and setup wizard.

## 🏗️ How it works

The native Chrome paths use a browser extension plus a local desktop controller. The virtual Chromium path uses Playwright inside a visible Ubuntu display. All three send screenshots and task context to the same UI-Venus-2 API.

```mermaid
flowchart LR
    U([Your website + task]) --> C[Agent Chat]
    C --> A[GUI Web Agent]
    A <--> V[(UI-Venus-2 API)]
    A --> B{Choose a browser}
    B --> M[Mac Chrome<br/>Swift controller]
    B --> L[Ubuntu Chrome<br/>X11 controller]
    B --> X[Virtual Chromium<br/>Playwright + noVNC]
    M & L & X --> C
    classDef person fill:#7356e8,color:#fff,stroke:#a794ff,stroke-width:2px;
    classDef agent fill:#123e6a,color:#fff,stroke:#29b9ed,stroke-width:2px;
    classDef model fill:#145e65,color:#fff,stroke:#58e0d4,stroke-width:2px;
    classDef browser fill:#fff3df,color:#663a10,stroke:#f7ab52,stroke-width:2px;
    class U,C person;
    class A,B agent;
    class V model;
    class M,L,X browser;
```

## 🚀 Quick start

Requirements: **Python 3.10+**, an accessible **UI-Venus-2-9B API**, and either macOS with Google Chrome or Ubuntu Linux. The Ubuntu native controller requires an **X11** desktop session. The virtual mode requires Ubuntu packages that the setup wizard can install with `sudo`.

```bash
git clone https://github.com/ManasMondal2025/Autonomous-GUI-web-agent.git
cd Autonomous-GUI-web-agent
./setup.sh
```

The interactive wizard chooses the browser mode, creates `.venv`, installs only that mode's Python dependencies, builds the Swift controller on Mac or installs Playwright Chromium for virtual mode, and guides Chrome extension registration where needed. It saves the selected API URL and mode in Git-ignored `.env.local`. It does not download model weights or ask for an account password.

Check prerequisites later without changing files:

```bash
./setup.sh --check
```

### 🗂️ Repository map

| Path | Purpose |
| --- | --- |
| `gui-web-agent/` | UI-Venus-2 task loop and dashboard |
| `mac_chrome_controller/` | macOS Swift controller and Chrome side panel extension |
| `ubuntu_chorme_controller/` | Ubuntu X11 controller and separate Chrome side panel extension |
| `assets/IRCTC_gif.gif` | Short demo shown above |
| `assets/venus-hero.svg` | README header graphic |
| `setup.sh` | Guided local setup |

The spelling **`chorme`** is part of the existing Ubuntu folder name. Keep it unchanged because the runner refers to that path.

## 🔌 Connect UI-Venus-2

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

## 🧭 Choose your browser

| Mode | What you see | Browser control | Task input |
| --- | --- | --- | --- |
| 🍎 **Mac Chrome** | Your ordinary Chrome window | Chrome bridge + Swift desktop controller | Chrome side panel |
| 🟠 **Ubuntu Chrome** | Your ordinary X11 Chrome window | Chrome bridge + X11 controller | Chrome side panel |
| 🟦 **Virtual Chromium** | Browser in noVNC dashboard | Playwright on display `:99` | Dashboard Agent Chat |

The setup wizard prints the command for your selected mode. These are the same commands for later runs. Start in the repository root:

```bash
cd /path/to/Autonomous-GUI-web-agent
source .venv/bin/activate
source .env.local
```

### 🍎 Ordinary Mac Chrome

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

### 🟠 Ordinary Ubuntu Chrome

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

### 🟦 Virtual Chromium on Ubuntu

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

## 🧪 Try a bounded task

In Agent Chat, set **Website** to `https://www.irctc.co.in/` and give a task such as:

> Find an available train for my route and date. Ask me for any missing passenger details; never invent them. Let me handle login, OTP, and CAPTCHA directly in the browser. Review the train, fare, and passenger details. Stop when the payment page appears. Do not click Pay, enter payment details, or complete a purchase.

The IRCTC demo above illustrates a booking flow. Actual availability, fares, challenge screens, and site behavior can change between runs.

## 🩺 Troubleshooting

| Symptom | Check |
| --- | --- |
| `No browser attached` | Load the correct extension, register its ID, reload it, then click the bridge icon on an HTTP(S) tab. |
| Mac permissions denied | Enable Accessibility and Screen Recording for the Terminal app; restart that app and rerun `./setup.sh --check`. |
| Ubuntu controller cannot see Chrome | Use the same X11 `DISPLAY` session as Chrome; verify `controller.py list` and the attached tab. |
| Model unavailable | Check `/v1/models`, server process, and any SSH tunnel. The setup wizard does not start vLLM. |
| Virtual dashboard is blank | Confirm `DISPLAY=:99`, run `dashboard_stack_start.sh`, and check that port 3000 is forwarded to the machine running the dashboard. |
| Agent asks for human input | Complete login, OTP, or CAPTCHA in the visible browser, then reply through Agent Chat. |

For detailed controller behavior, see the [Mac controller guide](mac_chrome_controller/README.md), [Ubuntu controller guide](ubuntu_chorme_controller/README.md), and [agent guide](gui-web-agent/README.md).

## 📌 Project notes

- Chrome side panels and the virtual dashboard are separate interfaces to the same agent workflow.
- Browser pages, prices, and challenge screens can change. The IRCTC GIF is one recorded demonstration.
- The demo displays an IRCTC account and passenger name. Review it before reposting outside this repository.
- The README contains no benchmark accuracy claim; a recorded demo is not an evaluation result.

---

<div align="center"><sub>Run locally · Keep the browser visible · Verify important actions before submitting them</sub></div>
