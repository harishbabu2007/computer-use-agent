# Local Computer-Use Agent

A CLI-first autonomous agent that runs on **your** Windows 11 machine. It sees
the real desktop through Windows UI Automation and screenshots, and it controls
the real Google Chrome you already use — your profile, your tabs, your logins.
It does not ship a hidden browser and it never runs Playwright's bundled
Chromium.

- **Two providers only**: FreeLLMAPI (an OpenAI-compatible gateway you can
  point at any compatible endpoint) and Google Gemini, behind one
  provider-independent interface with capability-aware fallback.
- **Real execution**: pywinauto/UIA + pyautogui for the desktop, Playwright
  attached to real Chrome for the web.
- **Typed tools**: the model can only call registered tools. There is no shell,
  Python or file-system tool in v1.
- **Persistent sessions**: SQLite stores conversations, messages, tool
  executions, model usage and rolling summaries.
- **Safety first**: destructive actions require confirmation, an emergency
  hotkey stops the agent globally, and every log line is secret-redacted.

---

## Requirements

| Component | Requirement |
| --- | --- |
| OS | Windows 11, interactive desktop session (no admin rights needed) |
| Python | 3.12 |
| Package manager | [`uv`](https://docs.astral.sh/uv/) — no Conda, no global packages |
| Browser | Google Chrome (stable) already installed |
| Accounts | A FreeLLMAPI unified key (local router) and a Google AI Studio (Gemini) key — see [Models](#models) |

The project creates a local `.venv`; `uv.lock` is committed for reproducible
installs.

---

## Models

The agent uses exactly two providers, both behind one provider-neutral
interface:

| Provider | Default model | Role |
| --- | --- | --- |
| **FreeLLMAPI** | `auto` | Primary. A local, OpenAI-compatible `/v1` endpoint that routes across many free upstream models. |
| **Google Gemini** | `gemini-3.8-flash` | Second provider and the default vision model (the gateway is the backup); falls back to `gemini-3.5-flash-lite` after repeated quota errors. |

Routing is capability-aware: a request carrying an image is only sent to a
provider that advertises vision, tools are only offered to providers that
support them, and a failing provider is put on a short cooldown while the other
takes over. You can override the order with `ROUTING_POLICY` (see
[Configuration](#configuration)).

> Both keys are required at startup, even if you route everything to one
> provider. `doctor` and `doctor --online` tell you which side is misconfigured.

### Set up FreeLLMAPI

FreeLLMAPI is a local router that stacks the free tiers of ~87 providers behind
a single OpenAI-compatible endpoint on `http://localhost:3001/v1`. The agent
talks to it exactly like the OpenAI API.

1. **Install and start it.** Pick whichever fits your machine:
   - **Windows desktop app** (Microsoft Store, signed and self-updating) — the
     easiest option on Windows 11.
   - **Docker** — the `docker-compose.yml` in the repo, or
     `curl -fsSL https://freellmapi.co/install.sh | bash` from WSL/Git Bash.
   - **Node 20+** — run it from source.
2. **Open the dashboard** at <http://localhost:3001>. The first visit creates
   the local dashboard account; no separate signup is needed.
3. **Add provider keys** on the **Keys** page (Google, Groq, Cerebras,
   OpenRouter, …), then reorder the **Fallback Chain** to your taste.
4. **Copy the unified API key** from the Keys page header. It starts with
   `freellmapi-` and is the only credential the agent needs — upstream keys
   stay encrypted inside FreeLLMAPI.
5. **Configure `.env`:**

   ```dotenv
   FREELLMAPI_BASE_URL=http://localhost:3001/v1
   FREELLMAPI_API_KEY=freellmapi-your-unified-key
   FREELLMAPI_MODEL=auto
   FREELLMAPI_TIMEOUT_S=60
   ```

6. **Verify** both providers:

   ```powershell
   uv run computer-use-agent doctor --online
   ```

Keep the router running while you use the agent; it is a local service, not a
cloud endpoint. `FREELLMAPI_MODEL=auto` lets the router choose and adds a
per-task hint automatically (`auto:fast` for chat, `auto:smart` for planning and
actions, `auto:reliable` for verification and summaries). If you pin a concrete
model id instead, those suffixes are not applied.

For installation options, the full API reference and troubleshooting, see the
FreeLLMAPI repository: <https://github.com/tashfeenahmed/freellmapi>.

### Use any other OpenAI-compatible endpoint

The primary adapter speaks plain OpenAI Chat Completions, so the
`FREELLMAPI_*` variables are really a **gateway slot** — the name is historical.
Point them at any OpenAI-compatible server:

| Endpoint | `FREELLMAPI_BASE_URL` | Notes |
| --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` | set an `openrouter/...` model id |
| LiteLLM proxy | `http://localhost:4000/v1` | any model id your proxy exposes |
| LM Studio | `http://localhost:1234/v1` | local, `FREELLMAPI_API_KEY` can be any placeholder |
| Ollama | `http://localhost:11434/v1` | `FREELLMAPI_MODEL=llama3.2` or a vision model |
| vLLM / llama.cpp | `http://localhost:8000/v1` | your served model name |
| Corporate gateway | `https://ai.internal/v1` | whatever your team provides |

```dotenv
FREELLMAPI_BASE_URL=http://localhost:1234/v1
FREELLMAPI_API_KEY=lm-studio
FREELLMAPI_MODEL=qwen3-vl-30b
```

What the endpoint must support:

- `POST /v1/chat/completions` with `messages` and a Bearer token.
- **Tool / function calling** is strongly recommended — without it the agent
  can answer questions but cannot act.
- **Vision** (image inputs) only if you want screenshots sent. The agent never
  sends images to a model it does not know is vision-capable; if your model can
  see, make sure the gateway reports it.

Set `FREELLMAPI_MODEL` to the exact model id the endpoint expects. `auto` and
the `auto:<profile>` suffixes are FreeLLMAPI-specific; a plain server will
reject them. Streaming is used when available and falls back to non-streaming
responses.

---

## Quick start

```powershell
# 1. Install dependencies into the project-local .venv
uv sync --all-groups

# 2. Configure secrets
copy .env.example .env
notepad .env          # fill in FREELLMAPI_* and GEMINI_API_KEY (see Models above)

# 3. Verify the machine, Chrome and the config
uv run computer-use-agent doctor

# 4. Start the interactive shell
uv run computer-use-agent
```

`uv run python main.py` is equivalent to the console script.

The first launch creates `data/agent.db`, `data/screenshots/` and `logs/`.
Screenshots older than `SCREENSHOT_RETENTION_HOURS` are purged at startup, and
the directory is capped at 200 MB.

---

## Chrome setup

The agent always drives **real Google Chrome**. Three connection modes exist;
extension mode is the default and the only one that sees your normal sessions.

### 1. Extension mode (recommended)

1. Install the **Playwright Extension** from the Chrome Web Store:
   <https://chromewebstore.google.com/detail/playwright-extension/mmlmfjhmonkocbjadbfplnigmagldckm>
2. Install it **in the profile you actually use**. Check `chrome://extensions`
   while that profile is active, or look at the profile menu in Chrome.
3. Put the profile *directory* name or Chrome's display name in `.env`:
   ```dotenv
   CHROME_CONNECTION_MODE=extension
   CHROME_PROFILE_DIR=Default      # or Profile 1, Profile 3, iitj.ac.in, ...
   ```
   `uv run computer-use-agent doctor` lists the profiles it found with both the
   directory and the display name shown in Chrome. Display names work too when
   they are unambiguous.
   During a task the agent can also switch profiles itself: `browser_list_profiles`
   shows the profiles and `browser_connect_profile` reconnects to the one the
   user named (for example "college" or "iitj.ac.in"). Profile switching is
   extension-only, and it never falls back to CDP or an isolated launch.
4. You do not have to start Chrome first. To attach to a profile the agent
   always opens a **fresh** Chrome window through Windows:
   `chrome.exe --profile-directory=<dir> --new-window about:blank`. It detects
   the newly created window handle, moves **only that new window** to your
   current virtual desktop (pyvda/Win32) and focuses it before Playwright
   attaches. Existing Chrome windows on other desktops are never
   moved, reused or closed. `desktop_open_application` opens **any installed
   application** by Start Menu name (for example `Word`, `Excel`, `Spotify`),
   executable on `PATH` (`winword.exe`), full `.exe` path, or friendly alias
   (`chrome`, `notepad`, `explorer`, `calculator`, `paint`, `vscode`). There is
   still no shell and no free-form command line: apps are started with an
   argument vector, never through `cmd /c`. Newly opened apps are waited on for
   up to `APP_WINDOW_TIMEOUT_S` and their window handle is returned. Use
   `desktop_tile_windows` to place two distinct windows side by side or stacked,
   `desktop_snap_window` to snap one window to a half/quadrant/center or
   maximize/minimize/restore it, and `desktop_move_window` for exact pixel
   coordinates. These call Win32 window positioning directly instead of relying
   on focused Snap key presses, so they act on the named window. Once a window
   is open, its GUI is controlled through `desktop_focus_window`,
   `desktop_ui_tree`, `desktop_click`, `desktop_type_text`,
   `desktop_press_keys`, `desktop_drag`, `desktop_scroll` and
   `desktop_screenshot`. Windows APIs own app/window lifecycle; Playwright is
   still required for the page DOM because Chrome does not expose web-page
   content through Windows UI Automation. Desktop typing, key chords, clicks,
   scrolling and drags are paced like a human so real apps and file dialogs do
   not drop characters or miss modifier keys; tune the defaults with
   `DESKTOP_TYPE_INTERVAL_S`, `DESKTOP_KEY_DELAY_S`, `DESKTOP_MOUSE_MOVE_S`
   and `DESKTOP_ACTION_SETTLE_S`. `desktop_type_text(replace=true)` selects all
   existing text first, which is useful for dialog File name fields.
5. The connection opens a Playwright "connect" tab in that profile. Select the
   tabs to share and approve. The agent waits up to `CHROME_CONNECT_TIMEOUT_S`
   (default 120 s).
6. Optional: open the extension's options → **Manage clients**, generate a
   token, and set `PLAYWRIGHT_EXTENSION_TOKEN`. With a token, connections no
   longer require the approval page. Treat it as a secret.

Disconnecting only stops Playwright. The agent never closes your browser, and
shared tabs stay open (`close-tabs-on-disconnect=false`). Choosing or switching
a profile does not require confirmation; only the new window created for that
task is touched. If you switch virtual desktops while a task is still running,
the agent keeps working in its own Chrome window on the desktop where that
window was opened and does not drag your other Chrome windows after you.

### 2. CDP mode

Start Chrome yourself with a debugging endpoint:

```powershell
chrome.exe --remote-debugging-port=9222 --user-data-dir="C:\chrome-cdp-profile"
```

Then set `CHROME_CONNECTION_MODE=cdp` and `CHROME_CDP_URL=http://127.0.0.1:9222`.
Recent Chrome versions refuse `--remote-debugging-port` on the default profile,
so use a separate user-data directory. That profile will not have your everyday
logins.

### 3. Launch mode (last resort)

```dotenv
CHROME_CONNECTION_MODE=launch
CHROME_AUTOMATION_PROFILE_DIR=./data/chrome-profile
```

The agent launches the real `chrome.exe` with a dedicated automation profile.
Useful for testing, but it has no personal cookies or sessions. The agent owns
and closes this profile when it exits.

The fallback order is always `extension → cdp → launch`, starting from whichever
mode you configured.

---

## Using the CLI

### Interactive shell

```text
you › open Gmail and archive every newsletter from this week
```

While a task runs, model text streams live, each tool call is printed with its
risk level, and confirmations appear as `[y/N]` prompts. Reasoning is never
printed; only the model's user-facing text and tool activity are shown.

Slash commands:

| Command | Action |
| --- | --- |
| `/new [title]` | start a new conversation |
| `/sessions` | list conversations with ids and age |
| `/switch <id\|#>` | switch by id prefix or list number |
| `/rename <title>` | rename the current conversation |
| `/history [n]` | show the last `n` messages (default 20) |
| `/clear` | delete all messages in this conversation (confirmed) |
| `/delete [id\|#]` | delete this or another conversation (confirmed) |
| `/stop` | explains how to interrupt a running task |
| `/help` | command list |
| `/exit` | quit (Ctrl+D also works) |

Session references (`/switch`, `/delete`) accept an id prefix or the list
number printed by `/sessions`. A digit-only prefix of four or more characters is
treated as an id, so `/switch 944635` works even though it looks like a number.

### One-shot tasks

```powershell
uv run computer-use-agent run "Open https://example.com and report the main heading"
```

The exit code is `0` only when the agent reports success. This is convenient for
scheduled jobs and scripts.

### Diagnostics

```powershell
uv run computer-use-agent doctor
uv run computer-use-agent doctor --online   # also probes both providers
uv run computer-use-agent sessions
```

`doctor` checks Python, Windows, directory permissions, SQLite, provider config,
UIA/pyautogui, monitors, virtual desktops, Chrome, and whether the Playwright
Extension is installed in the configured profile.

---

## Safety

| Setting | Behaviour |
| --- | --- |
| `SAFETY_MODE=risky_only` *(default)* | Read-only tools run freely; caution and destructive tools ask for confirmation. |
| `SAFETY_MODE=destructive_only` | Read-only and caution tools (clicks, typing, scrolling, key presses) run automatically; only destructive tools (closing windows/tabs) ask for confirmation. |
| `SAFETY_MODE=always` | Every tool call asks for confirmation. |
| `SAFETY_MODE=never` | Never prompt; risky tools are **refused** rather than auto-approved. |
| `DRY_RUN=true` | Risky tools are refused; safe tools still run. Useful for demos. |

- **Ctrl+C** during a task requests a safe stop; the agent finishes the current
  step, records the outcome and returns to the prompt.
- **`ctrl+alt+shift+q`** is a global emergency stop. It sets the same
  cancellation flag from any application. Configure it with `EMERGENCY_HOTKEY`.
- The agent runs with your normal user privileges. It does not request
  administrator elevation.
- Closing windows or tabs is marked destructive and needs confirmation in
  `risky_only` and `destructive_only` modes (it is refused in `never`).
- Model text is rendered as plain text, so page content cannot inject Rich
  markup or terminal escapes.
- API keys and the extension token are redacted from console and JSONL logs.
- JavaScript evaluation in the page is disabled unless you set
  `BROWSER_ALLOW_JS_EVAL=true`; even then it remains a confirmed, gated tool.

---

## Vision modes

| `VISION_MODE` | Behaviour |
| --- | --- |
| `off` | No screenshots are captured or sent. UIA/DOM text only. |
| `on_demand` *(default)* | Screenshots only when a tool or the user explicitly asks. |
| `every_step` | Capture after observations and non-read-only actions. |

Screenshots are downscaled to `SCREENSHOT_MAX_EDGE` and stored as JPEG. The
observation text tells the model how to map image coordinates back to original
screen pixels, so clicks remain accurate after resizing. Images are only sent to
providers that advertise vision support.

---

## Sessions and memory

- Each conversation has a stable 8-character id and a title auto-derived from
  the first user message.
- Messages, model calls and tool executions are stored per session and task.
  Tool deduplication keys on `(session, task, tool_call_id)`, so a retried model
  turn cannot repeat an action that already ran.
- Only user messages and the final assistant message are persisted as
  conversation history. Intermediate tool chatter stays in the task's working
  context, keeping future tasks clean. Earlier turns are passed as clearly
  labelled background context, never as live instructions that could override
  the current task.
- When the context grows, older messages are summarised (provider-neutral,
  reliable task class) and injected into the system prompt. If summarisation
  fails, the agent falls back to deterministic truncation rather than failing
  the task.
- The context budget is controlled by `CONTEXT_BUDGET_TOKENS` and
  `CONTEXT_KEEP_RECENT_MESSAGES`.

---

## Configuration

Everything lives in `.env`; `.env.example` documents every key and `.env` is
git-ignored. Settings are validated at startup, and the error message lists
exactly which variables are missing.

Key groups:

| Group | Variables |
| --- | --- |
| FreeLLMAPI | `FREELLMAPI_BASE_URL`, `FREELLMAPI_API_KEY`, `FREELLMAPI_MODEL`, `FREELLMAPI_TIMEOUT_S`, `FREELLMAPI_FIRST_EVENT_TIMEOUT_S` |
| Gemini | `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` |
| Chrome / windows | `CHROME_CONNECTION_MODE`, `CHROME_PROFILE_DIR`, `CHROME_EXECUTABLE_PATH`, `CHROME_USER_DATA_DIR`, `CHROME_CDP_URL`, `CHROME_AUTOMATION_PROFILE_DIR`, `PLAYWRIGHT_EXTENSION_TOKEN`, `CHROME_CONNECT_TIMEOUT_S`, `CHROME_WINDOW_TIMEOUT_S`, `APP_WINDOW_TIMEOUT_S` |
| Desktop input pacing | `DESKTOP_TYPE_INTERVAL_S`, `DESKTOP_KEY_DELAY_S`, `DESKTOP_MOUSE_MOVE_S`, `DESKTOP_ACTION_SETTLE_S` |
| Budgets | `AGENT_MAX_ITERATIONS`, `AGENT_MAX_ACTIONS`, `AGENT_MAX_BATCH_ACTIONS`, `AGENT_MAX_RECOVERY_ATTEMPTS`, `AGENT_MAX_TASK_SECONDS`, `MODEL_REQUEST_TIMEOUT_S`, `MODEL_STREAM_IDLE_TIMEOUT_S`, `MODEL_TEMPERATURE`, `TOOL_TIMEOUT_S` |
| Perception | `VISION_MODE`, `SCREENSHOT_MAX_EDGE`, `SCREENSHOT_JPEG_QUALITY`, `UI_TREE_MAX_NODES`, `UI_TREE_MAX_DEPTH`, `UI_NAME_MAX_CHARS`, `OCR_ENABLED`, `BROWSER_ALLOW_JS_EVAL` |
| Memory | `DB_PATH`, `CONTEXT_BUDGET_TOKENS`, `CONTEXT_KEEP_RECENT_MESSAGES`, `SCREENSHOT_RETENTION_HOURS` |
| Safety/logging | `SAFETY_MODE`, `DRY_RUN`, `EMERGENCY_HOTKEY`, `LOG_LEVEL`, `LOG_DIR` |

`ROUTING_POLICY` accepts a JSON override of the task-type → provider order, for
example `{"vision":["gemini","freellmapi"]}`. Per-task FreeLLMAPI model suffixes
(`auto:fast`, `auto:smart`, `auto:reliable`) are applied automatically.

---

## Testing

```powershell
uv run pytest                        # unit tests (default; no real desktop/browser)
uv run pytest -m desktop             # opt-in: real UIA, screenshots, windows
uv run pytest -m browser             # opt-in: real Chrome (extension approval)
uv run pytest -m integration         # opt-in: live FreeLLMAPI + Gemini calls
uv run pytest -m e2e                 # opt-in: real end-to-end agent demos
uv run ruff check .                  # lint
uv run ruff format --check .         # formatting
```

The default run excludes every marker that can touch the desktop, Chrome or the
network. Live provider tests require a valid `.env` and spend a small amount of
quota. Browser tests may open a Chrome window and wait for tab approval.

Test layout:

```
tests/unit/          pure logic with fake backends and a scripted router
tests/integration/   real desktop, Chrome and providers (opt-in markers)
tests/e2e/           full agent demos (opt-in)
```

---

## Architecture

```
cli/            Typer commands, prompt_toolkit shell, Rich renderer, wiring
  app.py          entrypoint and subcommands
  interface.py    background event loop, event queue, confirmations
  commands.py     slash commands
  runtime.py      composition root
  render.py       streaming/tool/session rendering
  maintenance.py  screenshot retention
  hotkey.py       global emergency stop
  doctor.py       diagnostics

agent/          orchestration only (no SDK or Win32 imports)
  orchestrator.py bounded observe → model → tools → verify loop
  prompts.py      system prompt and session summary injection
  hooks.py        UI/persistence callbacks

models/         provider-neutral IR + two adapters + router
  schemas.py      ModelRequest/Response, parts, tool calls
  base.py         capability gates, error taxonomy, health
  freellmapi.py   OpenAI-compatible gateway adapter
  gemini.py       google-genai adapter
  router.py       capability-aware selection, fallback, cooldown, usage
  factory.py      the only module that constructs SDK clients

tools/          typed registry, safety gate, catalogue
  registry.py     validation, timeouts, dedupe, structured errors, recording
  agent_tools.py  desktop/browser/control tool definitions
  safety.py       confirmation policy and dry-run handling

computer/       execution backends
  desktop/        COM worker, UIA tree, mouse/keyboard, screenshots, VD
  browser/        real-Chrome controller, ARIA snapshots, locators
  chrome_detect.py installation/profile/extension discovery
  types.py        shared DTOs and backend error taxonomy

perception/     read-only observation formatting + vision policy
memory/         SQLite migrations, sessions, messages, context, summaries
config/         validated settings, defaults, routing policy
logsetup/       redaction, Rich + JSONL logging
```

Dependency direction is one-way: `cli → agent → models/tools/memory/perception →
computer/config`. The orchestrator never imports a provider SDK or a Windows
module; the tool registry never imports the orchestrator.

---

## Troubleshooting

**`Configuration is invalid`** — run the command it prints. At minimum set
`FREELLMAPI_BASE_URL`, `FREELLMAPI_API_KEY` and `GEMINI_API_KEY` in `.env`.

**Extension not detected** — install it in the exact profile named by
`CHROME_PROFILE_DIR`. `doctor` prints the profiles found and whether the
extension is present. Chrome must be running for extension mode.

**Chrome shows `mmlmfjhmonkocbjadbfplnigmagldckm is blocked`** — Playwright
asked Chrome to open the extension's `connect.html`, but that profile has no
enabled Playwright Extension, so Chrome refuses `chrome-extension://` pages.
Install the extension while the configured profile is active (or enable it at
`chrome://extensions`), then retry; close the dead tab. The agent checks this
before connecting and reports it instead of opening that page.

**Connection hangs on the approval page** — approve the tab selection in Chrome
within `CHROME_CONNECT_TIMEOUT_S`, or create an extension token and set
`PLAYWRIGHT_EXTENSION_TOKEN`.

**A task goes silent or aborts with "empty response"** — FreeLLMAPI must produce
its first stream event within `FREELLMAPI_FIRST_EVENT_TIMEOUT_S` (default 25 s,
enough for the gateway's own upstream failover); if it does not, the router
falls back to Gemini and benches FreeLLMAPI for 20 s. If every capable provider
is cooling down, the router still tries the one whose cooldown ends soonest
rather than returning an empty response. For streams that have started, gaps
between chunks are cut off after `MODEL_STREAM_IDLE_TIMEOUT_S` (default 30 s);
the first Gemini chunk is allowed up to `MODEL_REQUEST_TIMEOUT_S` because large
tool prompts can take time to think. Look for `timed out` or `stream sent no
data` in `logs/agent.jsonl`.

FreeLLMAPI token quota is unrelated to these timeouts: the local gateway routes
through free upstream models whose own keys can be rate-limited or slow, and
its failover between upstreams sometimes takes longer than the client timeout.

**Gemini says `429 RESOURCE_EXHAUSTED` / daily quota exceeded** — the Gemini
free tier has a per-day request limit per model (for example 20 requests/day for
`gemini-3.8-flash`). When that daily limit is detected, the agent immediately
switches to `GEMINI_FALLBACK_MODEL` (`gemini-3.5-flash-lite` by default, which
has its own quota) for the rest of the process instead of failing the task.
Enable billing on the Google AI Studio project if you need higher limits.

**Chrome uses the wrong profile or opens on another desktop** — when the task
names a profile, the agent passes it to `browser_connect_profile`, which always
opens a fresh `chrome.exe --profile-directory=<dir> --new-window about:blank`
window through Windows, moves/focuses only that newly created window on your
current virtual desktop, and only then attaches Playwright. Existing Chrome
windows are never moved. Name the profile explicitly (for example "use
iitj.ac.in") if the task is ambiguous.

**A new task seems to continue the previous task** — earlier conversation is
now sent to the model only as clearly-labelled background context in the system
prompt; the live message stream starts with the current user task. Unfinished
instructions from an earlier or cancelled task are not replayed as active
instructions. Use `/new` for a completely fresh session.

**`No Windows console found`** — run from Windows Terminal, PowerShell or
`cmd.exe`, not from a redirected/non-interactive process.

**Chrome's UI tree only shows a few frame buttons** — expected. Chrome renders
page content outside UIA; use the `browser_*` tools for web pages.

**Clicks land in the wrong place** — check `VISION_MODE` and the scale hint in
the observation. Prefer element ids / snapshot refs over raw coordinates.

**Provider errors / fallback churn** — `doctor --online` probes both providers.
A timeout puts a provider on a 20 s cooldown; while it cools the router prefers
the other provider, and when no provider is eligible it retries the soonest one
as a last resort.

**A task keeps asking for confirmation on every click** — that is the safety
gate under the default `SAFETY_MODE=risky_only`. Set
`SAFETY_MODE=destructive_only` in `.env` and restart the CLI so clicks, typing
and key presses run without prompting while closing windows/tabs still asks.
Use `always` for maximum prompting, or `never` for unattended runs where risky
actions should be refused outright.

---

## Limitations

- Windows 11 only; the desktop backend relies on Win32, UIA and pyautogui.
- One task runs at a time per shell. Sessions are isolated in storage, not
  concurrent execution.
- Logins, CAPTCHAs, MFA prompts and payment details still require a human. The
  agent will not invent credentials.
- OCR is optional (`uv sync --extra ocr` on Windows) and off by default.
- The model can still misjudge a page. Confirmation prompts, dry-run mode and
  the emergency hotkey are the guardrails; review risky steps.
- `desktop_open_application` can start any installed program (including
  terminals or store apps) by name or path. It never passes text through a
  shell, but treat arbitrary app launching and typing as real desktop actions
  under your normal user privileges.
- Real-provider tests and extension mode need accounts, keys and the Chrome
  extension; they are intentionally opt-in.

---

## License

Private project. Do not commit `.env`, tokens or screenshots.
