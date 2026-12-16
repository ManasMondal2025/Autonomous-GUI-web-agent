<h1 align="center">Autonomous GUI Web Agent</h1>

<p align="center"><strong>Give Chrome a task in plain English. Watch the agent work and answer questions beside the page.</strong></p>

<p align="center">
  <a href="#irctc-demo">IRCTC demo</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#evaluation">Evaluation</a>
</p>

The agent observes a browser window, uses **UI-Venus-2 9B** to choose an action,
then checks what happened before taking the next one. In desktop mode, the
Chrome side panel shows progress and lets you answer questions without leaving
the site. A separate Playwright runner supports isolated browser sessions and
repeatable evaluation.

## IRCTC demo

**Train search → passenger details → journey review → IRCTC iPay → stop before Pay & Book**

> [!NOTE]
> Demo recording slot. The intended walkthrough stops at IRCTC iPay before
> payment. A fare on screen is not a booked ticket or a PNR.

<!--
To publish the recording, put the redacted GIF at docs/media/irctc-demo.gif.
Replace the note above with:

![IRCTC walkthrough from train search to the iPay screen](docs/media/irctc-demo.gif)
-->

| What happens | What you see |
| --- | --- |
| Search a route and date | The agent shows options and asks which train and class to use. |
| Fill the passenger form | Missing details are requested in chat. Login, OTP, and CAPTCHA handoffs happen directly in Chrome. |
| Review the journey | The agent checks the itinerary, availability, and fare shown on the site. |
| Hand off on the payment page | The agent selects IRCTC iPay when requested, reports the displayed amount, and stops before **Pay & Book**. |

<details>
<summary><strong>Copy a demo prompt</strong></summary>

[IRCTC train search](https://www.irctc.co.in/nget/train-search)

> Prepare a one-way trip from Howrah Junction to Durgapur on [travel date].
> Verify the date before searching, show me the train options, and ask which
> train, departure, class, and quota to use. Ask for required passenger details
> and any paid options. Pause for me to complete login, OTP, or CAPTCHA in
> Chrome. Review the journey, continue to the payment page, and select IRCTC
> iPay. Report the displayed total and stop before Pay & Book.

</details>

## Quick start

### Connect a model endpoint

Use an OpenAI-compatible vision endpoint serving
[UI-Venus-2-9B](https://huggingface.co/inclusionAI/UI-Venus-2-9B).
If you already have one, use its base URL ending in `/v1` and the model name it
advertises. Otherwise, start it on your GPU server in its own vLLM environment.

```bash
vllm serve inclusionAI/UI-Venus-2-9B --host 127.0.0.1 --port 8000 --served-model-name UI-Venus-2-9B
```

<details>
<summary>Using a remote GPU server?</summary>

Run this on the computer where the agent will run and keep the tunnel open.
Replace `your-user@your-gpu-host` with your SSH destination.

```bash
ssh -N -L 18000:127.0.0.1:8000 your-user@your-gpu-host
```

The agent can now use `http://127.0.0.1:18000/v1`. If the endpoint requires a
bearer token, set `VENUS_API_KEY` in your local shell environment.

</details>

### Set up the browser agent

```bash
git clone https://github.com/ManasMondal2025/Autonomous-GUI-web-agent.git
cd Autonomous-GUI-web-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-venus-browser.txt
```

### Run in ordinary Chrome on macOS

1. Install the Xcode Command Line Tools if `swiftc` is unavailable, then build
   the native controller from the repository root.

   ```bash
   cd mac_chrome_controller
   mkdir -p bin .build/module-cache
   swiftc -module-cache-path .build/module-cache controller.swift -o bin/chrome-controller
   ./bin/chrome-controller permissions
   ```

2. Grant your terminal **Accessibility** and **Screen Recording** in macOS
   Privacy & Security. In `chrome://extensions`, enable Developer mode, choose
   **Load unpacked**, and select `mac_chrome_controller/extension`. Copy the
   extension ID and register the native bridge from inside the controller folder.

   ```bash
   python3 browser_bridge.py install YOUR_EXTENSION_ID
   ```

   Open any normal website and click **Venus Mac Chrome Bridge** to attach the
   tab. Verify the connection with `python3 browser_bridge.py call tabs`.

3. Return to the repository root and start the dashboard. Enter the site and task
   in Chrome's side panel or open [the local dashboard](http://127.0.0.1:3001).
   Use port `8000` below if your model runs on the same machine at that port.

   ```bash
   cd ..
   python -u scripts/run_task_dashboard.py --venus2 --method coordinate --mac-controller --mac-new-tab --venus-api-url http://127.0.0.1:18000/v1 --venus-model UI-Venus-2-9B --dashboard-host 127.0.0.1 --dashboard-port 3001 --venus-max-steps 120
   ```

<details>
<summary><strong>Playwright smoke test</strong></summary>

From the repository root, run a small browser test against Example Domain once
your model endpoint is reachable. Change the port if you use the SSH tunnel.

```bash
python -m playwright install chromium
python scripts/run_agent.py --venus2 --method coordinate --venus-api-url http://127.0.0.1:8000/v1 --url https://example.com --task "Open the page and report its heading." --venus-success-selector h1 --venus-success-text "Example Domain" --venus-max-steps 10
```

</details>

<details>
<summary><strong>Save a dashboard run</strong></summary>

This example enables the endpoint's thinking mode and requests temperature
zero. The terminal log contains raw model replies when reply logging is
enabled. The result file is updated after each completed dashboard run, so
start a new output folder for a separate recording session.

```bash
set -o pipefail
run_dir="artifacts/irctc-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
python -u scripts/run_task_dashboard.py --venus2 --method coordinate --mac-controller --mac-new-tab --venus-api-url http://127.0.0.1:18000/v1 --venus-thinking --venus-temperature 0 --venus-log-replies --result-json "$run_dir/result.json" 2>&1 | tee "$run_dir/terminal.log"
```

Keep raw run logs and browser captures local. Review the recording for names,
contact details, booking references, and tokens before adding the public GIF.

</details>

For Ubuntu desktop Chrome, see the [X11 controller guide](ubuntu_chorme_controller/README.md).
For native messaging and smoke tests on macOS, see the [Mac controller guide](mac_chrome_controller/README.md).

## How it works

```mermaid
flowchart LR
    Task["Task in Agent Chat"] --> Observe["Observe the browser"]
    Observe --> Decide["Model proposes one action"]
    Decide -->|Needs a choice| Ask["Pause for the user"]
    Ask --> Observe
    Decide -->|Browser action| Act["Carry out the action"]
    Act --> Verify["Check the observed result"]
    Verify -->|More work| Observe
    Verify -->|Done or blocked| Report["Report the outcome"]
```

The native Chrome path combines window screenshots, page observations from the
extension, and desktop input. The Playwright path can compare direct
coordinates with **Set-of-Mark** (SoM) grounding, where numbered labels point
to candidate elements on the screenshot.

| Folder | What it contains |
| --- | --- |
| [`src/`](src/) | Agent, dashboard, browser observation, grounding, and verification |
| [`mac_chrome_controller/`](mac_chrome_controller/) | Swift input controller, browser extension, and native messaging |
| [`ubuntu_chorme_controller/`](ubuntu_chorme_controller/) | X11 controller and Chrome extension |
| [`scripts/`](scripts/) | Dashboard launcher, model server helper, and evaluation commands |
| [`tests/`](tests/) | Agent, grounding, browser, and dashboard checks |

## Evaluation

- [Agent and experiment reference](docs/agent-reference.md) covers optional
  detectors, model configurations, and local regression suites.
- [Venus benchmark guide](docs/venus_benchmarks.md) covers WebVoyager,
  Online-Mind2Web, WebArena, and ScreenSpot.
- [Human handoff probe](docs/venus_hitl_probe.md) exercises how the agent requests
  and uses missing details.
- [Venus inference pack](venus_inference/README.md) documents portable smoke
  tests and model evaluation.

Run the focused offline checks from the repository root.

```bash
python -m pip install pytest
python -c 'import sys, pytest; sys.path.insert(0, "src"); raise SystemExit(pytest.main(sys.argv[1:]))' -q tests/test_dashboard_tasks.py tests/test_mac_controller_agent.py tests/test_venus_action_repair.py
```

Model weights and evaluation datasets are installed separately. The vendored
GUI-Actor inference code retains Microsoft's [MIT notice](src/models/vendor_gui_actor/LICENSE).
