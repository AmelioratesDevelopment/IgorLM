<h1 align="center"><img src="assets/igorlm-lockup-96.png" alt="IgorLM" width="263"></h1>

<p align="center"><strong>Claude does the thinking. Igor does the reading.</strong></p>

<p align="center">A token saver for Claude Code. A local model on your own GPU reads the big
files and logs, a small vision model reads the images, and Claude gets a short answer instead,
cited by file and line where the source is a text file.</p>

<p align="center"><kbd>Free and open source (MIT)</kbd> <kbd>Ubuntu</kbd> <kbd>Windows 11</kbd>
<kbd>NVIDIA GPU with 16 GB+</kbd> <kbd>LM Studio</kbd></p>

<p align="center"><img src="assets/igorlm-hero.svg" width="100%" alt="An animated example, not
real output: Claude asks a question about a 3,000-line file, IgorLM answers with two cited line
ranges, and the file itself stays out of Claude's context."></p>

<p align="center"><a href="#quick-start">Quick start</a> · <a href="#how-it-works">How it works</a> ·
<a href="#what-it-doesnt-promise">What it doesn't promise</a></p>

IgorLM is an independent project, not affiliated with any television show, film or their
owners, nor with LM Studio, Anthropic or any similarly named project.

## Quick start

You need an NVIDIA GPU with 16 GB or more and Claude Code. Paste one line.

Windows 11, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/AmelioratesDevelopment/IgorLM/main/get-igorlm.ps1 | iex
```

Ubuntu, in a terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/AmelioratesDevelopment/IgorLM/main/get-igorlm.sh | sh
```

It checks the machine first and changes nothing until everything it needs is there. It asks
before it installs anything (Git or Python on Windows, LM Studio's engine when no LM Studio is
found), then installs IgorLM, asks it one real question to prove it works, connects Claude
Code and opens IgorLM's dashboard. Start a new Claude Code session afterwards and the tools
are there as `mcp__igorlm__*`.

To remove it again: `igorlmctl uninstall --all`. [Install](#install) has the details, the
step-by-step route and what each part does.

## The problem

When Claude needs to understand a large file, a long test run or a screenshot, it normally
pulls it into the conversation, up to Claude Code's own limits. There it fills the context
window and is sent again with every turn.

<table>
<tr>
<td width="50%" valign="top"><strong>Without IgorLM</strong><br>
What Claude reads lands in the conversation, fills the context window and is sent again
with every turn.</td>
<td width="50%" valign="top"><strong>With IgorLM</strong><br>
A model on your own machine reads it instead: on your graphics card, through LM Studio, for
files and command output. Claude gets a few lines back, with the file and line range they came
from when the source is a text file.</td>
</tr>
</table>

[Why](#why) has what was measured.

## How it works

<table>
<tr>
<td width="33%" valign="top"><kbd>01</kbd> <strong>Claude asks</strong><br>
IgorLM adds a set of tools to Claude Code. Instead of opening a 3,000-line file, Claude asks a
question about it.</td>
<td width="33%" valign="top"><kbd>02</kbd> <strong>Your graphics card reads</strong><br>
A model running on your own GPU through LM Studio reads the file or the log. The bulk never
enters Claude's context.</td>
<td width="33%" valign="top"><kbd>03</kbd> <strong>Claude gets the answer</strong><br>
A few lines come back: the answer and, for a text file, where it was found. Claude opens only
those lines if it needs the exact text.</td>
</tr>
</table>

Images are the exception to step 2. A second, small vision model describes them, and the
default setup runs it on the CPU, in an engine that IgorLM starts itself.

IgorLM runs in the background on your machine, shared by every Claude Code session: an MCP
server and its balancer, two small services, in front of [LM Studio](https://lmstudio.ai),
which runs the model. [Architecture](#architecture) has the diagram.

## What it covers

- **Read and summarise.** Source files, logs and other text files (`digest`).
- **Find things.** Where something lives in a codebase (`locate`, `search`).
- **Run noisy commands.** Tests, builds and the like, reported down to what matters
  (`run_and_digest`).
- **Describe images.** Screenshots and other images, put into words (`describe_image`).
- **Write the routine parts.** Boilerplate and commit messages (`draft`, `commit_message`).

[The tools](#the-tools) lists every tool and its limits.

## Install

IgorLM supports Ubuntu and Windows 11, with an NVIDIA GPU of 16 GB or more.

### One command

Have Claude Code. Then paste one line. On Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/AmelioratesDevelopment/IgorLM/main/get-igorlm.ps1 | iex
```

On Ubuntu, in a terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/AmelioratesDevelopment/IgorLM/main/get-igorlm.sh | sh
```

It downloads the code into `IgorLM` in your home folder with `git clone` and starts the
installer there, which sets everything up, downloads the models (about 17 GB the first time),
starts IgorLM and registers it with Claude Code. Start a new Claude Code session afterwards
and the tools are there as `mcp__igorlm__*`.

The installer works in three layers and says which one it is in:

1. **Checking this machine.** Everything IgorLM needs is asked for first: Python, the service
   manager, Git Bash on Windows, and [LM Studio](https://lmstudio.ai) with its server
   answering. Nothing of IgorLM's is changed in this part, and if something is missing the
   run ends here and names it. When no LM Studio is found it asks whether to install LM
   Studio's headless engine (llmster: the same engine, no window) with LM Studio's own
   installer; answer n to install the desktop app yourself and run the line again.
2. **Installing.** IgorLM itself: its Python environment, the models, the two services.
3. **Verifying that it works, then connecting Claude Code.** The installed IgorLM is asked
   one real question the way Claude Code will ask (`python -m igorlm.selfcheck`), and only
   after a right answer is Claude Code pointed at it. The last lines say whether IgorLM is
   ready and list anything left for you to do, and IgorLM's dashboard opens in your browser.

- It installs nothing without asking: on Windows a missing Git or Python (with `winget`),
  and on both systems LM Studio's headless engine when no LM Studio is found. On Ubuntu a
  missing git or Python is named, not installed. `IGORLM_LMSTUDIO_HEADLESS=yes` or `no`
  answers the LM Studio question ahead of time.
- If the run ends naming something that stands in the way (LM Studio not installed, say), see
  to it and paste the same line again. Every part is safe to run twice. A folder IgorLM is
  installed from is never changed by it (`igorlmctl update` updates an install); one that was
  only downloaded is brought up to date first.
- This is an install from a git clone: the newest code, not a signed release. For a release
  zip, or to do each step yourself, read on.
- To see what the installer would do first, set `IGORLM_GET_ARGS` to `--check` before the
  line; `IGORLM_GET_DIR` names another folder. To read the script before it runs, open the
  address in a browser: it is about a hundred lines.

### Step by step

This section is the Ubuntu install from a release; [On Windows](#on-windows), below, is the
same install there. You need Claude Code, Python 3.11 or newer as the system `python3`
(Ubuntu 24.04 ships 3.12; 22.04 ships 3.10, which the installer refuses), `unzip` and
`python3-venv`; [Prerequisites](#prerequisites) has the full list. It also needs
[LM Studio](https://lmstudio.ai) with its `lms` command and its server answering. When none
is found, `install.sh` offers at a terminal to install LM Studio's headless engine with LM
Studio's own installer, and ends before it changes anything if you decline (install the
desktop app, open it once, and run it again). The first install downloads about 17 GB of
models unless you already have them or pass `--skip-models`.

Download `igorlm-<version>.zip` from the
[releases page](https://github.com/AmelioratesDevelopment/IgorLM/releases), then:

```bash
unzip igorlm-<version>.zip && cd igorlm-<version>
./install.sh --check   # dry run: reports what is present or missing, changes nothing
./install.sh           # installs it, starts it and registers it with Claude Code
```

Start a new Claude Code session and the tools are there as `mcp__igorlm__*`; `igorlmctl doctor`
checks the install. [Quick setup](#quick-setup) says what the installer writes and what it
backs up first, and covers installing from a git clone, checking a download's signature by
hand, updates and rollback. `igorlmctl uninstall --all` takes it out again, and
[Uninstall](#uninstall) says what it removes and what it never does (LM Studio and its models).

### On Windows

The installer is one program for Linux and Windows: `install.sh` and `install.cmd` only start
it, and it takes the same flags and prints the same eleven steps on both. The
[one command](#one-command) above is the easy way in: from a machine that has only an NVIDIA
GPU with its driver and Claude Code, it asks before it installs a missing Git for Windows or
Python (with `winget`) and before it installs LM Studio's headless engine, and installs
nothing you decline. To do it by hand instead, on Windows 11 you need, before you start:

1. **An NVIDIA GPU of 16 GB or more with its driver**, so that `nvidia-smi` answers in a
   terminal. IgorLM never installs the driver.
2. **Python 3.11 or newer from [python.org](https://www.python.org/downloads/windows/)**, with
   "Add python.exe to PATH" ticked (or `winget install Python.Python.3.13`). `python --version`
   in a NEW terminal must print the version; if it opens the Microsoft Store instead, that is
   the Store's placeholder and not Python.
3. **[Git for Windows](https://git-scm.com/download/win)**. It brings Git Bash, which Claude
   Code's Bash tool and IgorLM's `run_and_digest` tool run their commands in. `install.cmd`
   ends before it changes anything when Git Bash is missing.
4. **Claude Code** (the `claude` CLI, or the VS Code extension).
5. **[LM Studio](https://lmstudio.ai)** with its server answering. This one the installer
   checks first and can bring: when no LM Studio is found, `install.cmd` offers at a terminal
   to install LM Studio's headless engine (llmster, no window) with LM Studio's own installer
   (`IGORLM_LMSTUDIO_HEADLESS=yes` or `no` answers ahead of time). Say no to use the desktop
   app: install it and open it once, which is what puts its `lms.exe` command in
   `%USERPROFILE%\.lmstudio\bin`, then run `install.cmd` again. An LM Studio that is installed
   but whose server is not running is started by the installer.

Then, in PowerShell or cmd:

```powershell
git clone https://github.com/AmelioratesDevelopment/IgorLM.git IgorLM
cd IgorLM
.\install.cmd --check   # dry run: reports what is present or missing, changes nothing
.\install.cmd           # installs it, starts it and registers it with Claude Code
```

Nothing asks for an administrator. What differs from Linux is only where things go:

- the two services are per-user **Task Scheduler** tasks, `igorlm-balancer` and `igorlm`, which
  start when you log on (their logs are in `%USERPROFILE%\.local\state\igorlm\services`);
- `igorlmctl` is a small launcher, `%USERPROFILE%\.local\bin\igorlmctl.cmd`. When that
  folder is not on your PATH the installer asks, and on a yes adds it to your own PATH
  setting (no administrator; `IGORLM_ADD_TO_PATH=yes` or `no` answers ahead of time);
- the dashboard is opened from the **Start Menu** entry "IgorLM";
- settings, state and the engine config are in the same places under your profile as on Linux
  (`%USERPROFILE%\.claude`, `.config\igorlm`, `.local\state\igorlm`).

With Claude Code installed as the VS Code extension only there is no `claude` command on
PATH. The extension ships its own copy of that program, and the installer registers the MCP
server through it (step 1 says which program it found). Where an editor's extension ships
none, step 9 says so and you add the server once in the Claude Code panel: type `/mcp`,
choose **Add server**, name `igorlm`, transport HTTP, URL `http://127.0.0.1:1236/mcp`, scope
User. The gate hooks and the doctrine are installed either way (the extension reads the same
`settings.json` and `CLAUDE.md`), and the gates let every call through until the server is
registered.

## Honest by design

It shows its work, including when it did not help.

- **Answers you can check.** For files and code, the model is told to cite a file and line
  range for every claim. The server then appends the cited lines as it read them from the
  file, and marks a citation it could not verify. An answer about a command comes with the
  exit code and the path to the full raw output.
- **It fails loudly.** When the model is not available, the call returns an error that tells
  Claude to do the work itself. When the input is too big for the local model, the answer is
  made from the part that fits and says so, on a line that starts with `⚠ INPUT TRUNCATED` or
  `⚠ OUTPUT TRUNCATED`. When even a cut input cannot fit, the call fails with an error.
- **Every job is logged.** Each job leaves one row in a ledger on your machine, with the bytes
  it read and the characters it returned. `savings_report` totals the rows into an estimate of
  the tokens kept out of Claude's context.
- **Losses count too.** A call that returned more than it read counts against the total.
- **It redirects, then steps aside.** Small Claude Code hooks stop Claude before it reads a
  large file, greps a whole tree or runs a test suite the expensive way, and name the IgorLM
  call to make instead. They let the call through when IgorLM is not running, when a file
  does not fit the local model, and when Claude repeats a line-range read because it needs
  the exact text; in Bash, a command marked `# direct: <reason>` runs as written.
  [Turning IgorLM hooks off](#turning-igorlm-hooks-off) says how to switch them off.
- **Small jobs stay small.** Short command output is passed straight through, with no model
  call.

## What it doesn't promise

- **Is it offline or private?** No. In the default setup the big material is read on your
  machine, but the answer still goes to Claude.
- **Does the local model change my code?** Not on its own. It reads, searches and summarises.
  One tool, `draft`, writes a file of boilerplate where Claude asks for one, and refuses to
  replace an existing file unless Claude says so. Judgment, design and the actual edits stay
  with Claude.
- **How much will it save?** That depends on your card, the model and the work. [Why](#why)
  has the measured figures, [What it saves, in dollars](#what-it-saves-in-dollars) says which
  numbers are measured and which are estimates, and `savings_report` reports your own.
- **What if the local model is down?** While the IgorLM daemon or its balancer is not running,
  the checks step aside and Claude works as usual. When they are running and the model does
  not answer, the call fails with an error that tells Claude to do the work itself.

## Why

Measured across 1,912 real Claude Code sessions / 154K messages (2026-08-12), replay-weighted
context exposure broke down as: images 21.9 GB, `Read` results 17.5 GB, `Bash` results
16.4 GB, everything else ~2.8 GB. That's what drives context compaction and gets re-billed
every turn. IgorLM keeps that material out of context entirely: it reads/runs/analyzes
server-side and returns only the distilled, cited answer — `mcp__igorlm__savings_report()`
reports the ledger for your own sessions. The ledger counts, for every call, the bytes it read
and the characters it returned; the tokens kept out of context are an estimate made from those
counts (by default a quarter of the bytes read, less a quarter of the characters returned),
signed (a call that returned more than it read counts against the total).

The local model also spends most of a response thinking rather than answering — measured
on an identical prompt: full reasoning cost 1,410 tokens to emit 3 tokens of answer (16s);
`reasoning_effort=none` answered directly in 157 tokens (2s), ~8× faster. IgorLM suppresses
reasoning by default (`fast`) for extraction work, and only reasons (`smart`) when a tool
call asks for judgment.

## Architecture

IgorLM is one persistent HTTP MCP daemon shared by every session on the machine. Its tools
read files, run commands, analyze images and draft text **server-side**, in that daemon,
which sits in front of an admission-controlling balancer that fronts one or more LM Studio
engines described entirely by your own config — nothing here names a machine. Another MCP
client that can register a remote Streamable HTTP server can connect to the same daemon
(`docs/clients.md`), but the installer sets up Claude Code only, and the hooks, the doctrine
and the cost report exist only for Claude Code.

```
Claude Code (or another MCP client that speaks Streamable HTTP)
        │  MCP over HTTP, one shared daemon
        ▼
igorlm.service      :1236   the MCP tools (this repo's igorlm/server.py)
        │  OpenAI-compatible completions
        ▼
igorlm-balancer.service  :1235   admission control + routing policy across engines
        │
        ▼
LM Studio (local, :1234) ── + optionally more engines and LM Link models (see docs/remote-engine.md)
```

## Prerequisites

Required (checked by `./install.sh`; on Windows by `install.cmd`, see
[On Windows](#on-windows) for that system's list). The installer checks all of these first,
before it changes anything, and a real run that lacks one ends there and names it:
- [LM Studio](https://lmstudio.ai) with its `lms` CLI at `~/.lmstudio/bin/lms` (override
  with `$IGORLM_LMS`), serving its API on `:1234` — installed LM Studio's GUI only and
  don't have `lms` yet? run `lms bootstrap` once to set up the CLI. When no LM Studio is
  found the installer offers, at a terminal, to install LM Studio's headless engine
  (llmster) with LM Studio's own installer (`IGORLM_LMSTUDIO_HEADLESS=yes|no` answers ahead
  of time); an installed LM Studio whose server is down is started. Set
  `IGORLM_SKIP_LMSTUDIO=1` when this machine runs no LM Studio of its own and its engines are
  other machines
- Python ≥ 3.11 (the engine config is read with the stdlib `tomllib`, added in 3.11 —
  there is no TOML *writer* in the stdlib at any version, which is why `backends.py`
  emits TOML from a hand-rolled template), both as `python3` on `PATH` and as
  `/usr/bin/python3`, which the `igorlm-balancer` service runs; `install.sh` refuses when
  either is older (`--claude-only` checks only the first). On Ubuntu 22.04,
  `/usr/bin/python3` is 3.10 even with a newer `python3` first on `PATH`, and the balancer
  unit always names `/usr/bin/python3`, so `install.sh` refuses on a stock 22.04. Use Ubuntu
  24.04 or newer (24.04 ships 3.12); on 22.04 IgorLM installs only once `/usr/bin/python3`
  itself is 3.11 or newer
- an NVIDIA GPU of 16 GB or more with its driver installed, so that `nvidia-smi` answers (on
  Ubuntu `sudo ubuntu-drivers install`, then reboot; IgorLM never installs the driver).
  `./install.sh` only notes a missing `nvidia-smi` and goes on, but setup check S11, "The
  NVIDIA GPU and driver are visible", is a blocking check and reads the card through it:
  without `nvidia-smi` S11 reads `not known`, the [setup checklist](#lm-studio-setup-checklist)
  does not read ready, and vision runs on the CPU
- a systemd **user** session (`systemctl --user status`; log in graphically, or
  `loginctl enable-linger $USER`)
- the `claude` CLI, to register the MCP server

Also needed, and not checked by `./install.sh` before it starts:
- `unzip`, to unpack a release zip (a git clone does not need it)
- the Python venv package (`python3-venv` on Ubuntu). A release install always builds its
  venv with `python3 -m venv` and `pip`, and a git install does when `uv` is not installed;
  without the package that step fails
- free disk: about 17 GB for the two models plus the install itself (its Python venv). Setup
  check S13 reads whether LM Studio's models folder has room for the approved chat model: what
  is still to download plus 2 GiB, and never less than the catalog entry's own floor (15,000
  MiB for the 16 GB chat model)

On Ubuntu the two packages are one command: `sudo apt install unzip python3-venv`.

**First-run download:** unless you already have both downloaded in LM Studio, `./install.sh`
downloads two models from Hugging Face via `lms get` — `qwen3.6-35b-a3b` (~14 GB, chat)
and `qwen3-vl-4b-instruct` (~3.3 GB, vision), ~17 GB and whatever that costs in time on
your connection. Pass `--skip-models` (see Quick setup) to skip the download and fetch
them yourself later, or point them at models you already have.

Optional:
- `uv` (a git install builds the daemon's venv with it, and falls back to `python3 -m venv` +
  `pip` without it; a release install does not use `uv`)
- `gnome-screenshot` — without it, `igorlm-describe --capture` can't take a screenshot;
  describing an image already on disk works either way
- [`clew-mcp`](https://pypi.org/project/clew-trace/) from clew-trace 2.1.0 or newer
  (`pipx install 'clew-trace>=2.1.0'`; clew-trace needs Python 3.10 or newer), for the
  `clew_digest` and `clew_explore` tools' structural code queries — without it, both fail
  loud and `search` simply runs without the dossier enrichment it can add. Both answer
  only for a repo clew has indexed. A question does not build an index: `clew_build(target)`
  does, as an explicit call, in the background, into clew's own state directory (nothing
  is written into the repo and no model is used). An older clew-trace still runs, but
  `doctor`, `igorlmctl setup` and every `clew_build` reply say so, with the upgrade
  command `pipx install --force 'clew-trace==2.1.0'`
- `doxygen` built with sqlite3 support (`sudo apt install doxygen`; check it with
  `doxygen -g - | grep GENERATE_SQLITE3`), on the PATH of the IgorLM daemon. clew needs it
  for EVERY build, Python-only repos included, so without it `clew_build` refuses and
  `doctor` says so; questions about a repo that is already indexed do not need it

## Quick setup

### New machine

```bash
git clone https://github.com/AmelioratesDevelopment/IgorLM.git IgorLM
cd IgorLM
./install.sh --check   # dry run — reports what's present/missing, changes nothing
./install.sh           # do it (idempotent — safe to re-run)
# ./install.sh --skip-models   # ...or skip the ~17 GB model download (see Prerequisites)
igorlmctl status       # service / port / registration / mode at a glance
igorlmctl doctor       # check + repair IgorLM's own requirements
```

`install.sh` builds the daemon's venv, writes a starter `~/.config/igorlm/backends.toml`
naming the approved chat model on this machine's LM Studio, installs and starts the
`igorlm-balancer` and `igorlm` systemd user services, installs an app-grid launcher (and, on a headless host
only, the Performance report's refresh timer, see below), registers the MCP
server with Claude Code (user scope, every project), and — unless you pass `--no-hook` /
`--no-doctrine` — registers five Claude Code hooks in `~/.claude/settings.json` (the Read,
Bash, PowerShell and clew gates under `hooks.PreToolUse` and the subagent briefing under
`hooks.SubagentStart`) and appends the IgorLM doctrine
to `~/.claude/CLAUDE.md` (see `docs/claude-instructions.md`). Both of those edits are
additive — the hooks are appended to whatever those two hook lists already hold, and the
doctrine sits between `IGORLM:BEGIN`/`END` markers — and before either file is rewritten
a timestamped copy is placed in `~/.local/state/igorlm/backups/`. It never overwrites an
existing `backends.toml`, and it exits `0` on a clean run, `2` if it finished with
collision warnings (a pre-existing install pointing elsewhere — re-run with `--force` to
replace it), or `1` if a step actually failed; `--check` always exits `0`. An unmarked
doctrine copy (a hand-pasted "Prefer IgorLM for token-heavy work" section) is refused,
not duplicated: the installer leaves the file alone and tells you how to remove the copy.
The Claude Code registration, hooks and doctrine come last: the installer first asks the
installed IgorLM one real question (`python -m igorlm.selfcheck`) and verifies the model files
against the catalog, and does not point Claude Code at an IgorLM that cannot answer. It ends
by opening the dashboard at a terminal.
`./install.sh --plugin` wires Claude Code through the IgorLM plugin instead of these two
files; see [Claude Code plugin](#claude-code-plugin).

### Install from a release (Ubuntu, no git)

Releases are published at
[https://github.com/AmelioratesDevelopment/IgorLM/releases](https://github.com/AmelioratesDevelopment/IgorLM/releases).
Each one carries three files: the signed zip `igorlm-<version>.zip`, its manifest
`manifest.stable.json` (the zip's sha256 and size) and the manifest's minisign signature
`manifest.stable.json.minisig`. Download the zip, unzip it anywhere and run one command:

```bash
unzip igorlm-<version>.zip && cd igorlm-<version>
./install.sh            # or ./install.sh --skip-models (see Prerequisites)
```

To check a download by hand first (optional; updates always check it), verify the manifest with
[minisign](https://jedisct1.github.io/minisign/) and one of the trusted release keys in
[`igorlm/release/keys/`](igorlm/release/keys/README.md) (key ids `20FD2C8990DA7052` and
`DBD1E76DC6288696`), then compare the zip's sha256 with the manifest's:

```bash
minisign -Vm manifest.stable.json -P <the base64 line of a .pub file in igorlm/release/keys/>
sha256sum igorlm-<version>.zip  # must equal archive.sha256 in manifest.stable.json
```

The installer copies the folder to `~/.local/share/igorlm/app/versions/<version>`, builds its
own venv there from `requirements.lock` (every dependency pinned with its sha256, downloaded
from PyPI), points `~/.local/share/igorlm/app/current` at it and installs from there: every
unit, hook and link names `.../app/current`. The unzipped folder is not used afterwards and can
be deleted. Nothing needs root and no account or token: a release install checks the public
releases anonymously.

```bash
igorlmctl update      # download, verify, install beside, switch, restart
igorlmctl rollback    # back to the version kept before the last update
```

The dashboard's Home tab does the same (Check for updates, Update IgorLM, Roll back, and the
release channel under "Release channel and access token"). An update checks the manifest's
signature against the keys built into IgorLM and the archive's sha256 before anything is
unpacked, and if the new version does not come up it switches back by itself. Only a
self-hosted private release channel needs a read-only token, stored once with
`igorlmctl release config --token-stdin` (mode 0600, never printed; `--clear-token` removes
it). A git install moves to releases with `igorlmctl migrate --to-release --channel stable
--source github --url https://github.com/AmelioratesDevelopment/IgorLM` (and back with
`igorlmctl migrate --to-git <checkout>`).

### Existing machine

```bash
igorlmctl update     # a release install: download, verify, switch, restart
                     # a git install: pull, reinstall, restart the units, doctor
igorlmctl install    # a git install, only if update warned about the doctrine in ~/.claude/CLAUDE.md
```

`update` does what the install's kind needs, and either way IgorLM's services are restarted,
so they run the new code. It never appends the doctrine to `~/.claude/CLAUDE.md`. On a git
install it refreshes a managed doctrine block that is stale and warns in one line about one
that is unmanaged or duplicated. See
[Keeping a host up to date](#keeping-a-host-up-to-date-and-sending-changes-back).

**The legacy tray.** Earlier versions shipped a Linux-only GTK indicator, the legacy tray; the
dashboard replaced it (open IgorLM from the app grid, or run `igorlmctl settings`). The
installer's step 8a retires the legacy tray on the first `update` or `install` onto this
version: it removes `~/.config/autostart/igorlm-tray.desktop` when that entry starts an
IgorLM legacy tray (an entry of the same name that starts anything else is left alone), and
stops this user's running legacy tray processes. `igorlmctl uninstall` also removes the
entry.

### First runs after install or update

- `igorlmctl cost` upgrades an older usage index in place: it rebuilds it once from the
  live transcripts and keeps the old file as `.v1.bak`. Months before the transcripts'
  coverage are marked partial.
- `igorlmctl effectiveness --build` runs the one-time cold index build (about 20–25 s).
- The evidence A/B's 14-day window starts per host, at that host's first `digest` or `search`.
- The capacity footer is on in `auto` from the first answer after the update (`igorlmctl
  footer off` turns it off); its A/B window starts at the first answer the footer would have
  been shown on. The balancer's `/status` only reports `waiting` once the balancer restarts
  (the update does that); until then the note has no `w waiting`. The report's `Gate retune`
  and `Footer A/B` blocks fill as transcripts settle after the update.
- `igorlmctl doctor` checks the vision engine. A CPU llama-server started by an older
  version keeps its old flags until it goes idle; the next call restarts it with the current ones.
- `cleanupPeriodDays` (how long Claude Code keeps transcripts, so how far back `cost` sees)
  is a per-host Claude Code setting.

## LM Studio setup checklist

IgorLM checks, read-only, that LM Studio is installed and that IgorLM can use it, and can
run three of the fixes for you, each only after you confirm it. The checklist is the same
wherever you see it:

```bash
igorlmctl setup            # every check, its status, and the fix for each one that needs it
igorlmctl setup --summary  # only the checks that want attention (install.sh prints this)
igorlmctl setup --json     # the same checklist as data
igorlmctl setup --fix S6   # run one fix IgorLM offers, after a y/N (S5/S6, S9; or A1-A3)
igorlmctl settings lmstudio   # the same checklist on the Settings page's LM Studio tab
```

`igorlmctl setup` exits `0` when everything needed is ready, `1` when a blocking check
fails, and `2` when nothing failed but a warning, a blocking `not known` or a blocking wait
remains. It works while the
daemon is down. `./install.sh` and `./install.sh --check` print the summary at the end, and
`igorlmctl doctor` shows one `setup` line taken from the last result.

| Id | Check | Blocking | The fix is |
|---|---|---|---|
| S0 | This OS is supported by setup | yes | instructions you follow |
| S1a | IgorLM has an engine configured | yes | instructions you follow |
| S1b | This machine's LM Studio is the one IgorLM uses | no | a link to the Settings tab that fixes it |
| S2 | LM Studio is installed | yes | instructions you follow |
| S3 | LM Studio has been opened once (its lms command exists) | yes | instructions you follow |
| S4 | lms is on your PATH | no | instructions you follow |
| S5 | LM Studio is running | no | a step IgorLM runs once you confirm (or instructions to do it yourself) |
| S6 | LM Studio's server answers | yes | a step IgorLM runs once you confirm (or instructions to do it yourself) |
| S7 | LM Studio is 0.4 or later | yes | instructions you follow |
| S8 | LM Studio's server listens on this machine only | no | instructions you follow |
| S9 | LM Link is off, or on only for IgorLM's own engines | no | a step IgorLM runs once you confirm (or instructions to do it yourself) |
| S10 | JIT model loading | no | instructions you follow |
| S11 | The NVIDIA GPU and driver are visible | yes | instructions you follow |
| S12 | LM Studio's runtime is the right one and new enough | yes | instructions you follow |
| S13 | There is room in the models folder for the approved model | yes | instructions you follow |
| S14 | The approved chat model is downloaded and verified | yes | a link to the Settings tab that fixes it |
| S15 | The approved model is in your list and loaded | yes | a link to the Settings tab that fixes it |
| S16 | The model, its settings and the runtime are the approved profile | no | a link to Home's Model configuration card (Use approved settings; a tested runtime in LM Studio) |
| S17 | LM Studio's owner | no | instructions you follow (`docs/shared-lmstudio.md`) |
| S18 | Model keeper | no | instructions you follow (`docs/shared-lmstudio.md`) |

Each check is `ok`, a warning, `needs a fix`, `waiting` (an earlier check must pass first),
`not known` (the fact could not be read: IgorLM never guesses), or `does not apply`.
"Blocking" means IgorLM cannot answer until the check is ok; a warning on a blocking
check is shown but does not stop setup reading "ready" (S12 warns, "Custom configuration: not
approved", when LM Studio's runtime is newer than the one the approved profile was tested on).
S8 reads the address LM Studio's server listens on: ok on this machine only, a warning when
"Serve on Local Network" has it listening on every interface; listening on a local bridge
only (the docker bridge, so containers reach it) is ok. S10 shows whether JIT model loading is
on (from LM Studio's server settings file) and its idle time (from its settings.json); on a
shared LM Studio, JIT on is a warning. IgorLM never changes either setting. S17 and S18
describe a shared LM Studio, one another program owns on this machine: its owner, and
IgorLM's model keeper. Both say "does not apply" where IgorLM owns LM Studio and no
`[lmstudio]` table is written (see `docs/shared-lmstudio.md`). S9 warns when discovery sees models
served by your other devices over LM Link; IgorLM does not yet read whether LM Link is on
while no device is using it. When one of IgorLM's own enabled engines is reached over LM
Link, LM Link being on is expected: S9 is ok and names that engine, and IgorLM refuses to
turn LM Link off while it uses it. S14's Verify of model files that are already on disk reads
their sha256 only (nothing is downloaded or loaded), so it does not need a test record for this
system; installing a download, and the approved-profile checks S12 and S16, still do.

**Every enabled engine must answer.** S6 and S7 ask each engine IgorLM would send work to:
the enabled entries of your list in Settings, or, before you have saved a list, the engines
your routing mode uses. Each engine has its own line under S6 and S7, with its label, its
address and what was found there. If one does not answer, S6 needs a fix and the checklist is
not ready, on every machine; the fix names that engine. If one answers only with the older
API, S7 needs a fix and names it. To stop an engine from counting, disable it in the Models
tab (`igorlmctl settings models`) and save. A list with no enabled engine is not ready
either. Each engine is asked for at most about a second, all at the same time, and an answer
is kept for 5 seconds, so `igorlmctl setup` and the Settings page can differ briefly about
an engine that has just gone down or come up. An engine reached over LM Link through this
machine's own LM Studio counts as answering whenever that LM Studio answers.

What the checklist never does:

- It changes nothing in LM Studio without your confirmation. Three steps can be run for you:
  start LM Studio's server (S5, S6: the same launcher IgorLM uses when it starts LM Studio
  on demand), turn LM Link off (S9), and turn it on again after IgorLM turned it off. Each
  first shows what IgorLM will run and how to undo it: in Settings a dialog whose default
  is Cancel, and in a terminal `igorlmctl setup --fix ID`, which asks `Run it? [y/N]`.
  `--fix` refuses without a terminal, and there is no `--yes`. If the check it fixes, or what
  would run, changed between what you saw and your confirmation, nothing runs and you are
  asked again. Every
  attempt, refusal and "no" is written to `~/.local/state/igorlm/setup-actions.jsonl`. After
  turning LM Link off or on, IgorLM re-reads what discovery shows; it does not yet read LM
  Link's own status.
- Setup never installs LM Studio or the NVIDIA driver, and never edits LM Studio's settings.
  Those fixes are instructions for you, with the official page to use. (The installer, once,
  offers to install LM Studio's headless engine before anything else is changed: that is
  [One command](#one-command), not this page.) The LM Studio tab shows
  LM Studio's version, its runtimes and their updates, and how to update LM Studio: from here IgorLM
  never installs LM Studio and never runs anything as administrator. "Check for updates" asks
  LM Studio which runtime versions it offers, after you confirm; downloading, selecting and
  removing runtimes from the tab is not built yet.
- On a machine where none of the engines IgorLM uses is on its own loopback address (S1b
  says so), setup runs no `lms` command of its own, not even to read a fact, and
  `igorlmctl setup` runs none at all; no setup action runs there either. The checklist
  reads ready there when every enabled
  engine answers, with a note that IgorLM does not manage LM Studio on that host. The
  Settings page's existing model listing is unchanged by setup.
- Setup supports Linux and Windows for now. On another OS every check reads `does not apply`.

Every result is also written to `~/.local/state/igorlm/setup-summary.json` (the time, the
counts and the failing check ids), except under `./install.sh --check`, which writes nothing.

## The tools

The MCP tools, all defined in `igorlm/server.py`. Every one reads/runs/analyzes on the
server and returns only a distilled, cited answer — the source material never reaches the
client.

| tool | use instead of | when |
|---|---|---|
| `locate(paths, question, max_hits=8, excerpt=false)` | a large ranged `Read` or `sed -n` view | "where is X": returns only verified `path:START-END  label` lines (absolute paths, a few words each, no prose), then you Read just those lines; `excerpt=true` also returns their text, verbatim (up to 40 lines); fast model, 60 s budget, 200 KB input cap, a larger input narrowed to keyword windows |
| `digest(paths, question, model="fast")` | `Read` | orientation reads — "how does X work", "where is Y handled", log/doc/config analysis; returns a compact, cited answer |
| `run_and_digest(script, question, timeout_s=120)` | `Bash` with large output | test suites, builds, log greps, diagnostic sweeps; returns exit code + distilled answer + the path to the full raw output on disk |
| `search(pattern, paths, question, regex=true)` | `grep -rn` / recursive `Grep` | "where is X used/handled/defined" sweeps (ripgrep server-side); answer lists relevant `file:line` hits, with a clew dossier attached automatically when clew is installed |
| `draft(instruction, out_path, context_paths=[])` | typing boilerplate | scaffolds, configs, docstrings, repetitive code from a decided spec — not novel core logic; refuses to overwrite an existing file unless `overwrite=true`; writes atomically |
| `describe_image(path, question)` | reading image files | screenshots, plots, photos already on disk — only the vision model's text answer returns, never image bytes (~100× cheaper than a pasted screenshot) |
| `clew_digest(question, target, subject="", search="")` | manual clew queries | structural code questions — who calls X, what X calls, threads/locks, requirements — through the [clew](https://pypi.org/project/clew-trace/) index; the 10–40 KB dossier JSON never enters context; fails loud if the repo isn't indexed and names `clew_build` |
| `clew_explore(question, target, model="fast", max_steps=8)` | chains of manual clew queries | multi-hop structural questions — "trace the path from X to where Y happens", "who ultimately calls Z", names you don't know yet: the local model walks search / dossier / callers / callees itself in one clew session (bounded steps, evidence and time); returns a grounded answer plus the path of a full transcript; answers citing files absent from the evidence are withheld; fails loud if the repo isn't indexed and names `clew_build` |
| `clew_build(target, wait_s=60, allow_large=false, cancel=false, force=false)` | running `clew index` yourself | builds the clew index of one repo, the only call that does: a git work tree or a `.clew.yaml` directory, never `/`, your home directory or a parent of it. Waits up to `wait_s` seconds, then returns `BUILDING` and continues in the background; re-call for status, `cancel=true` stops it. One build at a time. Cost: about a minute per 2,000 source files at first, several minutes and 2 to 5 GB of memory near 5,000, and it does not scale evenly; over 5,000 files it needs `allow_large=true`. An already indexed repo is not rebuilt, unless clew reports its index as empty or partial and you pass `force=true`. No model call, and no savings claimed in the ledger |
| `commit_message(repo_path=".", staged=true, hint="")` | writing the message yourself | a Conventional-Commits message drafted from the staged (or working-tree) diff; refuses loudly if the diff is over the local window |
| `doctor(fix=true)` | — | checks, and by default repairs, IgorLM's own requirements (balancer, LM Studio, chat + vision models); reports the active routing mode and any policy id gaps |
| `savings_report()` | — | token savings from the ledger — calls per tool and MB processed locally, both counted, and the Claude tokens kept out of context, estimated from the bytes read and the characters returned — today / last 7 days / all-time |
| `cost_report(days=30)` | — | what Claude usage actually cost and how much of it IgorLM offset, in USD — Claude's side measured from its own transcripts (cache-aware, per model), the offset an estimate (the ledger's estimated avoided tokens times the re-read amplification measured on this host), IgorLM's own energy cost subtracted; on a subscription the figures are labelled API-equivalent value, never savings; rates come from `~/.config/igorlm/pricing.toml` and the report states the date they were captured; `days=0` for all time; the first run indexes the whole transcript history (a minute or two on a large one), later runs read only new bytes |

`bin/igorlm-describe` is a small CLI wrapper around `describe_image` (with optional
`gnome-screenshot` capture) for text-only agents and test scripts that need to check what's
on screen without ever seeing a pixel.

**locate and the view gates.** `locate` asks the fast model where something is and keeps
only the ranges the server finds in the exact lines the model was fed (padded by 2 lines,
merged, at most `max_hits`; a range over 80 lines is marked `(wide)`); anything it cannot
verify is dropped and counted on one line. An input whose whole-file feed is over 40,000
chars (`IGORLM_LOCATE_NARROW_CHARS`) is narrowed first: the model sees only the ±30-line
windows around the question's keywords (identifiers, quoted strings and their parts, the
rarer keywords first), under their true line numbers, and the ranges are verified against
exactly those windows; with no keyword hit the whole files are fed as before, and a narrowed
pass that locates nothing is retried once on the whole files while 10 s of the budget is
left. `excerpt=True` appends the located lines themselves, read from the lines the model was
fed (at most 40 lines / 2,400 chars, inside an evidence fence; a range the cap cuts names the
Read that finishes it), so "show me the lines" needs no second call; it is off by default.
The ledger row says how it went (`narrow`: off, hit, none or retry, `narrow_chars`,
`full_chars`, `windows`, `excerpt`, `excerpt_chars`, `excerpted`). Three of the installer's
four PreToolUse hooks redirect
understanding-reads to it: the Read gate (`igorlm/gates/read_gate.sh`, a fail-open shim
around `read_gate.py`) denies a whole-file Read over 300 lines or 32 KB and a ranged Read
over 120 lines AND 6 KB; the Bash gate (`bash_gate.py`) denies a `sed -n`/`head`/`tail`/
`cat`/`nl`/`awk NR` view of a source file over the same size, and it is registered once
more for Claude Code's PowerShell tool (`powershell_gate.py`, matcher `PowerShell`; on
Windows most commands go through that tool), where the same rules read `Get-Content`/`gc`/
`type` with `-TotalCount`/`-Tail` or `| Select-Object`, `(Get-Content f)[a..b]`,
`Get-ChildItem -Recurse | Select-String`, `findstr /s` and test runs through a PowerShell
parser (`igorlm/gates/pwsh_grammar.py`, which lists what it reads and what it lets through:
when it is not sure a command is an expensive view, the command runs). 120 lines and 6 KB are the
defaults of a knob, not constants: `<state>/view-lines` and `view-bytes` (written by
`igorlmctl gates lines N` / `gates bytes N`; `gates reset` clears them), then
`IGORLM_VIEW_MAX_LINES` / `IGORLM_VIEW_MAX_BYTES`, are read on every decision, a bad value
is the default with a note, and every redirect quotes the number in force. Each redirect names
`locate` with `excerpt=True` first, so the verified lines come back in the same call. Both
gates share
`igorlm/view_policy.py` and let through instruction files (`.claude/`, `CLAUDE.md`,
`AGENTS.md`, `SKILL.md`), files modified in the last 20 minutes, ranges an IgorLM answer
cited in the last 30 minutes (±20 lines), files an IgorLM call failed on in the last 10
minutes and files over locate's input cap; the daemon tells the gates about cites and
failures through `~/.local/state/igorlm/gate-journal.jsonl` (paths and line numbers only).
To get the exact text of a denied Read range, repeat the identical Read within 2 minutes; in
Bash, append `# direct: <reason>` (also `# direct - <reason>` or `# direct (<reason>)`). The
reason is mandatory: a bare `# direct` is refused with a one-line fix-it (add a reason, or drop
the marker if no gate redirected the command), and `# directory` is not the marker. The
effectiveness and performance reports sort the reasons into categories (verbatim, edit, small,
side effect, IgorLM unfit, check, other, bare). The fourth PreToolUse hook, the clew gate
(`igorlm/gates/clew_gate.py`, matcher `mcp__(plugin_clew_)?clew__dossier`), denies a direct
clew `dossier` call in a clew-indexed repo and names the `clew_digest` call that answers it
server-side (`clew_explore` for a walk of depth 2 or more), in at most 400 chars. It lets the
dossier through when the repo (its `target` when that is a path, else the working directory)
is not indexed, when a `clew_digest` or `clew_explore` call on that repo failed or found
nothing in the last 10 minutes (the daemon journals a grant for it), and when the identical
call is repeated within 2 minutes, to get the verbatim body to edit or quote. While the
daemon or balancer is down every gate allows, a bare `# direct` included.
`touch ~/.local/state/igorlm/gates.off` turns all gates off; delete the file to turn them
back on. `clew_build` changes no gate rule: a repo it has built is an indexed repo, so the
clew gate then redirects a direct dossier there as it does for any other.

**Building a clew index.** `clew_build(target)` runs one clew `index` refresh in the daemon and
judges clew's own reply: a build that indexed no file, or whose doxygen failed, is reported as
FAILED even when clew calls it built, and an index clew marks partial is reported as built but
degraded. `clew_digest` and `clew_explore` answers from a degraded index carry a warning that
names the repair, `clew_build(target, force=True)`; `force` rebuilds only an index clew reports
as empty or partial, never a healthy one. While a build runs, questions about that repo are
told to retry shortly. `cancel=True` stops clew and, on Linux only, every process the build
started (doxygen and clew's parse workers, which would otherwise hold clew's build lock and
make the next build wait up to 180 s); elsewhere it stops clew alone and the reply says what
may still be running. A stopped build can leave a temp database, `clew.db.<pid>.tmp` (about
15 MB; no later build removes it, so one accumulates per stopped build), and doxygen's
database, `targets/<slug>/clew.doxygen/sqlite3/doxygen_sqlite3.db` (up to several hundred
MB; it is clew's doxygen cache, which the next build of that repo reuses when the sources
are unchanged and rewrites otherwise), in clew's state directory: the reply and the build's
transcript name each one the stopped build wrote, with its path and size, and IgorLM
removes nothing there. If the daemon is killed mid-build, the build's processes run on.
Without a `.clew.yaml`, clew indexes the whole repository, vendored trees included. Two
things clew decides and IgorLM only reports: on a large repo (near 5,000 files) clew's
incremental refresh can take two minutes, so the first question after an edit is answered
from the stale index and says so; and a new untracked file, or a deleted file, does not by
itself make clew call the index stale.

| variable | default | effect |
|---|---|---|
| `IGORLM_CLEW_BUILD` | `explicit` | `never`: `clew_build` refuses and the not-indexed messages point to clew's own `index(action='refresh')`, the contract before `clew_build` existed |
| `IGORLM_CLEW_BUILD_MAX_FILES` | `5000` | files (tracked, plus untracked and not ignored, outside dot directories) above which `clew_build` needs `allow_large=true`; the count overstates what clew indexes by about two times |

| variable | default | effect |
|---|---|---|
| `IGORLM_LOCATE_BUDGET_S` | `60` | locate's wall-clock budget (queueing, prefill and decode); past it the call fails loud |
| `IGORLM_LOCATE_MAX_INPUT` | `204800` | locate's input cap in bytes, and the size over which the view gates let a file through |
| `IGORLM_LOCATE_NARROW_CHARS` | `40000` | over this many chars of whole-file feed, locate feeds keyword windows that fit it instead; `0` turns narrowing off |
| `IGORLM_VIEW_MAX_LINES` | `120` | the view gates deny a Read range or Bash view of a source file over this many lines AND over `IGORLM_VIEW_MAX_BYTES` (`<state>/view-lines` wins; `0`, a negative number or text is the default, with a note) |
| `IGORLM_VIEW_MAX_BYTES` | `6144` | the byte floor of the same rule (`<state>/view-bytes` wins) |

**run_and_digest and small output.** When a script's combined output (stdout and stderr) is at
most `IGORLM_PASSTHROUGH_BYTES`, `run_and_digest` returns it as it is and makes no model call:
the exit code, the tag `(passed through: output under 2,000 bytes, no model call)`, the raw-output
path and the output itself, verbatim (`(no output)` when there is none); the question is sent
nowhere. A larger output is digested as before. The ledger row has `kind: "passthrough"`, no local
tokens and nothing avoided, and the performance report counts it as its own sub-row. There is no
call parameter: the schema is unchanged.

| variable | default | effect |
|---|---|---|
| `IGORLM_PASSTHROUGH_BYTES` | `2000` | outputs of at most this many bytes come back verbatim with no model call; `0` turns pass-through off; a malformed or negative value keeps the default |
| `IGORLM_BASH` | `bash` on PATH (Linux); Git for Windows' `bin\bash.exe` (Windows) | the bash that runs the script, as a full path. On Windows a bare `bash` is the WSL launcher, which is never used: without Git for Windows (and without this variable) the tool fails loud and says so. A path that is not a file means "no bash", never another one |

Paths and windows. The shared daemon (`--transport http`, as `install.sh` runs it) has its
own working directory, not your project's, so `digest`, `search`, `draft` and
`commit_message` refuse a relative path with an IGORLM ERROR that names that directory:
pass absolute paths (`~/x` counts as absolute). `search` names every given path that does
not exist on a `⚠ NOT SEARCHED` line instead of dropping it. When a request is bigger than
the engine's window, the engine rejects it with its own token count. `search`, `digest`,
`run_and_digest`, `clew_digest` and `draft` then retry once with their input cut to fit by
that count, and the answer's header says so on a line starting `⚠ INPUT TRUNCATED to fit the
model's window`.
If even that cannot fit, the call fails with an IGORLM ERROR that names the counts and how to
narrow the request.

Every answer ends with one bookkeeping line, `[ms:<call_id>]` (about 6 tokens). Every
IgorLM call, early refusals included, leaves exactly one row with that `call_id` in
`~/.local/state/igorlm/ledger.jsonl`; the doctor, savings and cost reports add no row
unless they raise, and a call IgorLM never receives (rejected arguments) has neither row
nor footer. The row also records the request's size and the answer's signals (flags,
`file:line` citations, the raw-output path). `igorlmctl effectiveness` reads your Claude
transcripts back, joins each answer to its row by that id, and reports what Claude did
next: whether it acted on the answer, re-read the cited file or fell back to grep.
`igorlmctl cost` shows the same section. `bin/igorlm-describe` prints answers without
the footer line.

**The capacity footer.** The tag may carry one more fact, `[ms:<call_id> · k of n engines idle
· w waiting]` (about 25 more tokens, at most 80 characters inside the bracket): counts only,
no instruction, never an engine name. `k of n` counts the balancer's engines that are healthy
and have a free slot, `w` the requests queued for one (the balancer's `/status` gained a
top-level `waiting` counter for it; an older balancer leaves `w` out). The daemon reads
`/status` at most every 2 s with a 0.5 s timeout, separately from its 60 s budget cache; when
the balancer does not answer, the tag stays plain. The mode is daemon-wide and needs no
restart: `igorlmctl footer [off|on|auto]` (also the dashboard's Home tab, and the
`IGORLM_FOOTER` env fallback, which a `<state>/footer` file overrides). `auto`, the default
during the first A/B, shows the note when an engine is idle or nothing is queued; `on` always;
`off` is exactly today's plain tag, and the balancer is not asked. Report tools (`doctor`,
`savings_report`, `cost_report`) are not IgorLM calls and keep the plain tag.

| variable | default | effect |
|---|---|---|
| `IGORLM_FOOTER` | `auto` | the footer mode when no `<state>/footer` file says otherwise: `off`, `on` or `auto` |
| `IGORLM_FOOTER_HOLDOUT` | `0.3` | the share of 30-minute time slots that get the plain tag while the A/B window is open; `0` turns the A/B off |
| `IGORLM_FOOTER_HOLDOUT_DAYS` | `14` | the window's length, from the first call the footer would have been shown on |
| `IGORLM_FOOTER_HOLDOUT_END` | — | an ISO date that ends the window explicitly |

The A/B is its own: stamp `~/.local/state/igorlm/footer-holdout.json`, arms by time slot (a
user sees one arm for half an hour, so what Claude does afterwards can be attributed to it).
Each row records `footer_arm` (`on`: shown; `holdout`: withheld although the mode said show;
`off`: the mode or the counts said stay quiet, or the balancer did not answer), `footer_shown`
and the counts it read (`footer_idle`, `footer_total`, `footer_waiting`). `igorlmctl
effectiveness` prints a `Footer A/B` block (also in `--json` as `footer_ab`, and in the HTML):
per arm the exposures (every event after a footer-bearing IgorLM result until the next one),
R4 (IgorLM calls per 100 direct reads inside them), PAR (the share of the next call-bearing
messages with two or more calls) and A1 (acted directly), `too early` until each arm has 100
exposures and 7 days have passed, and the exit rule at day 14: keep `auto` if the on arm's R4
is at least 1.2x the holdout's or its PAR 5 points higher, with A1 no more than 2 points worse;
otherwise set the mode to `off` (`on` stays available).

`digest`, `search`, `clew_digest` and `clew_explore` answers that cite `file:line` also end
with an evidence block, just before the footer. It holds the cited lines (±2 lines of
context), read verbatim by the server, not written by the model. digest quotes only what the
model was fed. search and the clew tools read from disk, inside the searched paths or the
repo root and never under `.git/`. They quote only files whose content the model was shown:
search's hit files, and the files clew's results name. Each excerpt is marked ✓ (the file
and lines were verified). A citation that could not be verified gets a `⚠ unverified` line
that gives the reason, for example `not in scope` or `not among the files the model was
shown`.

```
── evidence: cited lines, verbatim (read by the server, not the model) ──
✓ src/motor.c:40-44
40	static int motor_start(struct motor *m)
41	{
42	    if (m->state != MOTOR_IDLE)
43	        return -EBUSY;
44	    m->state = MOTOR_RUNNING;
⚠ unverified util.c:12: no such file
── end evidence ──
[ms:0a1b2c3d4e5f]
```

The block holds at most 10 lines per citation, and 40 lines or 2,400 chars in all. Anything
it leaves out is named in one `⚠ evidence capped:` line. Pass `evidence=false` when you need
only locations. Its chars are charged against the call's savings in the ledger.

| variable | default | effect |
|---|---|---|
| `IGORLM_EVIDENCE` | `1` | `0`, `false`, `off` or `no` turns evidence off server-wide (the kill switch) |
| `IGORLM_EVIDENCE_CONTEXT` / `_LINES` / `_CHARS` | `2` / `40` / `2400` | context lines per citation; lines and chars per block |
| `IGORLM_EVIDENCE_SCAN_BYTES` | 32 MiB | bytes one call may read from disk for evidence |
| `IGORLM_EVIDENCE_HOLDOUT` | `0` | share of calls held out (no block, no prompt sentence) while the A/B window is open; the default is `0` since 2026-11-06, so every call gets evidence and no window is stamped; set it (the first A/B ran at `0.2`) to hold calls out again |
| `IGORLM_EVIDENCE_HOLDOUT_DAYS` | `14` | the A/B window's length, from the first eligible call (at most 3,650) |
| `IGORLM_EVIDENCE_HOLDOUT_END` | — | an ISO date that ends the window explicitly |

The A/B window is stamped in `~/.local/state/igorlm/evidence-holdout.json` by the first
eligible call after deploy, and it closes by itself. The first window (2026-10-13 to 2026-10-27,
at `0.2`) has closed and the default fraction is now `0`, which touches no stamp: that stamp and
the `evidence_arm` rows stay readable, and the report keeps showing the window's A/B. Each call's ledger row records its arm
(`evidence_arm`: `on`, `holdout` or `off`), the chars the block added (`evidence_chars`),
its citation counts (`ev_cited`, `ev_ok`, `ev_unverified`, `ev_capped`), and
`evidence_error` when building the block failed. The answer is then returned without it.

`igorlmctl effectiveness` (terminal, `--json`, and the cost report's HTML) shows an
`Evidence A/B` line for digest, search, clew_digest and clew_explore. It reads each call's arm
from the call's joined ledger row:

- on and holdout are counted inside the window's dates;
- `pre` (rows without the field) is the baseline from before the window started;
- the line shows the on-minus-holdout re-read @10 difference, both n and the window's dates,
  and stays `too early` until each arm has 100 answers.

The daemon writes the window it acts on, including any `IGORLM_EVIDENCE_HOLDOUT_END`, into
the stamp. The report reads only the stamp, so the variable needs setting in the daemon's
environment only. The window's edges are counted in whole days (a known limitation). To end
the A/B early, set `IGORLM_EVIDENCE_HOLDOUT_END`: `IGORLM_EVIDENCE_HOLDOUT=0` stops
holding calls out, but the stamp keeps the old end, so the report would count the rest of
the window as `on`. Give every IgorLM server process (the daemon, and any stdio server)
the same holdout settings: each rewrites the stamp to its own window.

The same command's `Gate retune` block (`gate_retune` in `--json`) is what the view gates'
threshold is tuned against: the Read tool's reads by span (<=60, 61-120, >120 lines, whole file)
with the share of each band whose file is edited later, the re-read rate of `locate` excerpts
and its sample, the flip rule (a separate change lowers the default to 60 lines and 3,072 bytes
only when excerpts are re-read at most 25% of the time over at least 200 excerpts AND at most
35% of the 61-120 band is edited later) and its tripwires over the trailing 7 days: `insist`
over 20% of gate responses, R1 over 25%, `# direct` reasons of kind verbatim or edit over 1.5x
their earlier share. The rollback is `IGORLM_VIEW_MAX_LINES=120` or `igorlmctl gates reset`.

## The performance report

```bash
igorlmctl performance            # last 30 days, in the terminal (works headless)
igorlmctl performance --html     # the full page, in the browser (--no-open to just write it)
igorlmctl performance --json     # every figure, for scripting
igorlmctl performance --all      # all time (or --days N)
igorlmctl performance --full     # rebuild both transcript indexes from scratch first
igorlmctl performance --html --no-open --max-age 10   # for programs and timers: skip a fresh report
```

One report for both questions: how much IgorLM offsets Claude's spend, and how well Claude
uses it. Every run first brings both transcript indexes up to date. An index is rebuilt from
scratch when it is damaged, when the code that computes it has changed since its last full
rebuild (so the first run after an update can take about a minute), or with `--full`. A
rebuild keeps the days whose transcripts Claude Code has already deleted, and keeps one copy
of the old index as `<index>.pre-rebuild.bak`. The page has five sections: the headline
(spend, offset, share, savings windows, per month), Claude's use of IgorLM, IgorLM's own
latency, failures and inferred outage windows, the overflow past the first engine, and the data
coverage. Every figure is marked measured, estimate (≈ est., with its basis on hover) or
inferred. Claude's use includes a `# direct` reasons table: each reason category's count and
share, how many came before any redirect and how many after one, and the five most frequent
reasons (paths in them are replaced by `<path>` before the index stores them).

The dashboard's **Performance** tab shows the last report; its **Refresh** button rebuilds it in
a separate process, with progress on the tab, and the old report stays until the new one is
ready. `igorlmctl savings`, `igorlmctl cost` and the MCP tools are
unchanged, except that `igorlmctl savings` now leaves failed calls out of its today / 7 days /
all-time lines, as the MCP `savings_report` always did.

### Headless hosts: refreshing the Performance report

Nobody opens the dashboard on a host without a desktop, so nothing there builds the report, and a
program that wants one (a dashboard, say) needs a call that is safe to make at any time.
`igorlmctl performance --html` is that call:

- **`--max-age MIN`** skips the rebuild when the file at the path is a report younger than MIN
  minutes, built for the same window (`--days` / `--all`) by the same code. Every finished
  report ends with a stamp (an HTML comment) naming the window and the code that made it; a
  progress page or an error page has none, so it is never mistaken for a report. `--max-age 0`
  always rebuilds. It needs `--html` and cannot be combined with `--json` or `--full`.
- **One run at a time.** A run holds an exclusive lock on `PATH.lock`. A second call waits up to
  `--wait SEC` (default 30; 0 tries once), and one that waited for a run that built the report
  just returns that report.
- **A good report is never replaced by a progress page or an error page** by a run that opens no
  browser: the old report stays in place while it is rebuilt, and a failed rebuild leaves it as
  it was. (A run that opens the page still shows its self-refreshing progress page, and so does
  the very first run, when there is no report yet.)
- **No browser on a headless host.** Over ssh, or with no display, the report is written and
  not opened; `--no-open` does the same anywhere. `igorlmctl headless` prints why this shell
  counts as headless (exit 0), or prints nothing on the desktop (exit 1).
- **`--html` with `--json`** writes the report and prints the JSON.

| exit | meaning | stdout |
|---|---|---|
| 0 | the report at the path is current: built now, or skipped as fresh | the absolute path (with `--json`: the JSON) |
| 1 | the run failed, no section could be computed, or `PATH.lock` cannot be opened (a root-owned file left by `sudo`: remove it or chown it) | nothing |
| 2 | usage error | nothing |
| 3 | busy: another run held the lock for longer than `--wait` | the path, if a stamped report exists (it may be stale) |

stderr carries one line, `performance report: built|fresh|busy PATH (detail)`, plus the usual
warnings. A program calls it with the absolute path (`~/.local/bin` is not on `PATH` in a
non-login shell) and reads the file whatever the exit code:

```bash
/home/USER/.local/bin/igorlmctl performance --html --no-open --max-age 10   # prints the path; exit 0 current, 3 busy (the file may be stale), 1 failed
# then read /home/USER/.local/state/igorlm/performance-report.html ; give the call a 90 s timeout and read the file regardless of the exit code
systemctl --user list-timers igorlm-report.timer ; journalctl --user -u igorlm-report.service -n 20
```

**The timer.** On a headless host `install.sh` (its step 8b, so `igorlmctl update` too)
installs a systemd user timer, `igorlm-report.timer`, with a oneshot service. The first run
starts a minute after the timer does (an install, or a boot), and then one starts every 15
minutes, running `igorlmctl performance --html --no-open --max-age 10`. That keeps the report
at the default path current and both transcript indexes warm, so a program's own `--max-age 10`
call answers at once about two times in three and otherwise catches up in seconds. The very first
report on a new host is a cold index build (about a minute) that the timer does about two minutes
after the install; a program should not be the first caller. An update that changes the indexed
code costs one cold rebuild, which the installer starts at once rather than leaving it to
whoever asks next.

- `IGORLM_REPORT_TIMER=auto|on|off` (default `auto`: headless hosts only) and
  `./install.sh --no-report-timer` choose whether the timer is installed. A timer you masked with
  `systemctl --user mask igorlm-report.timer` is respected by every later install and update.
- The timer runs without you logged in only when the user manager lingers. The installer warns
  when it does not and never changes it: `loginctl show-user $USER -p Linger`, then
  `loginctl enable-linger $USER`.
- Tune the numbers with `systemctl --user edit igorlm-report.timer` (the interval) and
  `igorlm-report.service` (the `--max-age`); a drop-in survives the installer rewriting the
  unit files. Keep the service's `--max-age` shorter than the interval, or the timer skips its
  own output.
- Give each window its own path: a dashboard and the timer asking for different `--days` at the
  same path would keep rebuilding each other's report.
- `igorlmctl uninstall` removes both units.

## What it saves, in dollars

```bash
igorlmctl cost              # last 30 days, coloured, in the terminal
igorlmctl cost --all        # all time
igorlmctl cost --html       # charts, in the browser
igorlmctl cost --json       # every figure, for scripting
```

Also an MCP tool (`cost_report`); the dashboard's Performance tab carries these figures.
Claude's side is **measured**: the token counts come from the `usage` block of each API
response in its own transcripts (`~/.claude/projects/**/*.jsonl`), counted once per response,
per model and cache-aware, and are priced with the rates table (a cached table whose date the
report prints). IgorLM's offset is an **estimate**, and the report labels it an upper bound:
the ledger's estimated avoided tokens, priced at the input rate of the model that did the most
spending and multiplied by the re-read amplification (one cache write plus the re-reads, with
the re-read factor measured from the same transcripts). The ledger's estimate is a quarter of
the bytes a call read, less a quarter of the characters it returned, and four tools count less
than every byte: `describe_image` takes the vision model's own prompt-token count in place of
the image's bytes, `run_and_digest` counts at most 50 KB of a command's output, `search`
counts at most the 30,000 characters one grep of Claude's own would have shown, and `locate`
leaves out the ranges it sends Claude to read. A failed call counts nothing. IgorLM's own
cost is an estimate too: the time its calls took times the GPU wattage and the power price in
`pricing.toml`.

The terminal view is colour-coded with inline stacked bars and a month-by-month breakdown;
colour disappears when the output is piped or `NO_COLOR` is set, and every line is width-
capped so nothing wraps mid-number:

```
── IgorLM cost ── last 30 days · API-equivalent value · rates as of 2026-06-24 ─────
  Claude usage                                                   $17,597.98
    claude-opus-5        ████████████████████████████   63%     $11,152.85
    claude-fable-5-1     ██████████                     24%      $4,173.88
    claude-sonnet-5      ▏                               0%         $12.74

  IgorLM offset                                      2.4%             $423.04
  net                                                               $422.56

  per month   cost without IgorLM                     actual     avoided
    2026-07  ▏                                       $176.91           —
    2026-08  ██████████████████████████▏          $10,117.98      $64.14    0.6%
    2026-09  █████████████████████████████████▍   $12,873.48     $388.36    3.0%
    — = before IgorLM was installed (not a measurement of zero)
```

`--html` writes a **self-contained** page (inline SVG, no CDN, no framework — it opens on
an offline machine) with a stat-tile row, a stacked bar of spend by model, month-by-month
stacked bars of actual spend plus what IgorLM avoided, a table view, and hover tooltips.
It follows the OS light/dark setting and honours an explicit `data-theme` stamp.

Charting choices are deliberate rather than decorative: the categorical palette is
validated for colourblind separation and contrast in both modes before shipping; a hue
follows the **model**, never its rank, so changing the window never repaints the chart;
spend and offset share **one axis and one unit** (a second y-scale would invent a
relationship); a model with no configured rate is reported rather than counted as free;
and a month before IgorLM existed renders as **—**, never `$0.00`, because the absence
of a tool is not a measurement of zero.

Three things the report refuses to do, because a cost tool that flatters you is worse than
none:

- **It prices cache traffic properly.** Cache reads and writes were ~90% of that bill
  against 719 K tokens of fresh input. A tool that only counted input/output would be 90%
  wrong, not 10%.
- **It measures the amplification instead of inventing it.** Tokens IgorLM keeps out of
  context would have been cached and re-read — here 20.6 times, computed from your own
  cache-read/cache-write ratio. That is why the offset is $423 rather than the naive $101,
  and the multiplier is never a number this tool made up.
- **It tells you the unflattering part.** ~2% is the honest share, and the actionable
  finding is the re-read factor: shorter sessions and earlier compaction beat further
  offloading. It also subtracts what IgorLM itself costs in electricity, prints the date
  its rates were captured, and on a subscription says *API-equivalent value* — never
  "saved", because on a flat fee that money was never billed to you.

Rates and your power price live in `~/.config/igorlm/pricing.toml`
(`docs/pricing.example.toml` to copy; it works with no file at all). The first run indexes
the whole transcript history — a minute or two on a large one, 1.5 GB here — then caches
per-day totals in `~/.local/state/igorlm/usage-index.json` and reads only new bytes
afterwards (0.04 s on later runs).

## Self-healing: LM Studio and the GPU

When a chat call finds the local stack down, IgorLM heals it in order: it reaps orphaned
GPU engines, starts LM Studio if it is down, loads the chat model, starts the balancer, then
retries the call once. `doctor` reports each step and repairs in the background.

**Starting LM Studio.** IgorLM starts LM Studio only when it is installed (it reads LM
Studio's own `~/.lmstudio/.internal/*-install-location.json`), when an engine in
`backends.toml` is on this host (a loopback URL), and when no LM Studio process is running.
It never stops or kills a running LM Studio. If that process is running with its API off,
IgorLM only runs `lms server start`.
- The desktop app is started as a transient user unit, `systemd-run --user
  --unit=igorlm-lmstudio … --run-as-service`. The unit gets the user manager's
  environment, which holds the graphical session's variables, and has its own cgroup, so an
  IgorLM restart leaves it running. With no graphical session, IgorLM refuses and says
  why. A headless llmster install is started with `lms daemon up`.
- Failed attempts back off for 30 s, 2 min, 10 min, then every 30 min. The backoff is shared
  by every IgorLM process on the host and resets on success. `doctor` (fix=true) forces
  one attempt. While IgorLM is backing off or refusing, a call fails in seconds with the
  reason. It no longer waits about 120 s and fails with `Connection refused`.
- `doctor`'s `lm studio` line shows the state: what the last launch did (for example
  `signal SEGV after 1.1 s`) and when the next attempt is due. LM Studio's own output is in
  `journalctl --user -u igorlm-lmstudio`.
- While LM Studio is down, IgorLM does not run `lms` at all, because any `lms` command
  starts the app itself with the caller's environment.

**The chat model has the GPU first.** The chat model's load and the vision model's GPU
placement share one lock on the host (`~/.local/state/igorlm/gpu-placement.lock`). Vision
goes on the GPU only when the chat model is already loaded and enough VRAM is left after it.
Otherwise vision runs on IgorLM's own CPU engine. If a chat load runs out of GPU memory
while the vision model holds the GPU, IgorLM unloads that model (only that model, even if
you loaded it yourself), loads the chat model, and then places vision again. A 400
`Failed to load model "<chat model>"` from LM Studio triggers the same repair.

**The CPU vision engine checks host RAM before it starts.** IgorLM's own CPU vision engine
peaked at about 8.1 GB resident in a measured run. So before each start IgorLM reads
`/proc/meminfo`: the start needs 8192 MiB of MemAvailable with a reserve of max(2 GiB, 5 % of
RAM) still left over, and, while swap is nearly gone (under 512 MiB free), at least twice the
need available. A host that cannot hold it gets a refusal instead of a push into swap:
`describe_image` fails loud with the numbers (or answers through a vision model already loaded
in LM Studio), and doctor's `host RAM` line and the dashboard show the refusal. Close large
programs and the next `describe_image` checks again; a refusal is never remembered. An engine
that is already running is never stopped or refused for memory. When `/proc/meminfo` cannot be
read, the start goes ahead and doctor says the check was skipped. The check counts what
MemAvailable counts: memory it does not count as free (the ZFS ARC, for example) can make it
refuse wrongly, and a cgroup memory limit on the service is not seen at all.

| Variable | Default | Effect |
|----------|---------|--------|
| `IGORLM_LMSTUDIO_AUTOSTART` | `1` | `0`: never start LM Studio (detection and doctor still report) |
| `IGORLM_LMS_WAKE_GATE` | `1` | `0`: run `lms` even while LM Studio is down (lms may then start it itself); ignored where another system owns LM Studio (`[lmstudio] owner` in backends.toml) |
| `IGORLM_LMSTUDIO` | `http://127.0.0.1:1234/v1` | THIS machine's LM Studio API (loopback, or a local bridge address); its host then counts as this machine. A remote LM Studio is an `[engine.*]` url, never this variable |
| `IGORLM_CHAT_VRAM_HEADROOM_MB` | `1024` | VRAM left free for the chat model when vision shares the GPU |
| `IGORLM_LMSTUDIO_HOME` | the directory above `lms`'s `bin/` | where LM Studio's `.internal/` files are |
| `IGORLM_NVIDIA_SMI` | `nvidia-smi` | the GPU query tool (absent: 0 MiB free, so vision on CPU, and no orphan reaping) |
| `IGORLM_LMSTUDIO_CLEAR_STALE_LOCK` | off | `1`: before a second failed launch, rename a `llmster-pid.lock` that names a dead process (never deletes it) |
| `IGORLM_VISION_RAM_MB` | `8192` | the host RAM (MiB) a start of the CPU vision engine needs, read at each start: a positive whole number replaces it, `off` turns the check off; any other value keeps the default and doctor names it |

## Speed

Each engine serves one call at a time. A call that finds every engine busy waits in the
balancer's queue, and that wait counts against the call's own deadline (900 s for a chat; locate
has its own 60 s budget). While a call runs, IgorLM sends an MCP progress notification (a
heartbeat) every 15 s, saying which tool is running and for how long, so Claude Code's 300 s
no-progress timeout no longer aborts a slow call that is still working. The heartbeat stops when
the call returns, or once the call has run past its deadline (900 s, plus `timeout_s` for
`run_and_digest`), after which Claude Code's own idle timeout can end a stuck call.

| variable | default | effect |
|---|---|---|
| `IGORLM_HEARTBEAT_S` | `15` | seconds between heartbeats, clamped to 5-60 |

When calls queue because several sessions use IgorLM at once and the machine has more than
one engine, the `balanced` routing mode spreads them round-robin over the engines instead of
filling one first. Picking it is the user's runtime choice (the dashboard's Home tab or
`igorlmctl mode balanced`); IgorLM never switches modes by itself. Once a model list is
saved in [Settings](#settings-the-ordered-model-list), the same choice is the list's spread:
`least-busy` or `round-robin` instead of `fill-first`, set by the user in Settings or with
`igorlmctl models spread round-robin`, and likewise never changed by IgorLM.

## Routing modes

Routing mode is **daemon-wide**, not a per-call parameter — one IgorLM daemon serves
every session on the machine. It's stored in `~/.local/state/igorlm/mode`, read fresh on
every tool call (no restart needed), and switchable live from the dashboard's Home tab or:

```bash
igorlmctl mode                # list all modes, current one marked with *
igorlmctl mode remote-first   # switch (any mode name works)
```

The five modes are how IgorLM routes **until you save a model list** in
[Settings](#settings-the-ordered-model-list). After that save the list decides, the dashboard
hides its mode selector, and `igorlmctl mode <m>` refuses with "routing follows your
model list now: igorlmctl models / Settings". `igorlmctl models reset` returns to the
modes.

| mode | label | fast policy | smart policy |
|---|---|---|---|
| `local-first` (default) | Local first, overflow → the remote engine | `balanced-fast` | `balanced` |
| `remote-first` | The remote engine first, overflow → local | `balanced-remote-fast` | `balanced-remote` |
| `balanced` | Balanced (round-robin) | `balanced-rr-fast` | `balanced-rr` |
| `local-only` | Local only | `local-fast` | `local` |
| `remote-only` | The remote engine only | `remote-fast` | `remote` |

**Which of these five actually work depends on your `backends.toml`.** No mode is
unconditionally available: a mode is usable only when *both* its fast and its smart
policy id exist, which `routing_mode.available()` derives from `backends.policies_for()`
at runtime, not from a fixed list. `local-first` and `local-only` are the two that need
no `[engine.remote]` — but they still need a `*-fast` id, and that exists only while some
configured engine has a **fast method**: `suppresses_reasoning = true` (its runtime honours
`reasoning_effort`), or `suppression = "assistant-prefill"` (the balancer appends the model
family's empty think block; see `docs/remote-engine.md`):

- With `[engine.remote]` configured and reachable at its **own** API
  (`suppresses_reasoning = true`), or reached through LM Studio's **LM Link mesh** with an
  assistant prefill declared, all ten policy ids exist and all five modes are available.
  In the default `local-first` mode a fast call that finds local busy then goes to an
  idle remote at once, as smart calls always did.
- With `[engine.remote]` reached through the mesh and **no** prefill
  (`suppresses_reasoning = false` only), the `remote-fast` policy id cannot exist, so
  **`remote-only` is unavailable**; `remote-first` and `balanced` keep working, routing
  fast calls to local and smart calls to the remote engine.
- With no fast method on **every** configured engine — including a single-engine
  install, where `suppresses_reasoning = false` on `[engine.local]` is enough — no
  `*-fast` policy id is derivable at all, so **all five modes are unavailable** and every
  chat-path tool refuses rather than quietly answering "fast" work on a reasoning
  policy. Adding `[engine.remote]` cannot fix this; giving an engine a fast method is
  what fixes it.

`igorlmctl doctor`, `igorlmctl mode` and the dashboard all show which modes
are unavailable right now and *why* — the two causes need opposite fixes, so each names
the one that applies ("needs `[engine.remote]`" vs "needs a fast method").
Picking an unavailable mode is refused with that same fix, and so is a tool call whose
mode names a policy id your `backends.toml` cannot derive. Each check re-reads
`backends.toml`, so editing `backends.toml` ungreys a mode without restarting anything.

## Settings: the ordered model list

IgorLM, created by Blake Azuela, can route over any number of LM Studio models — this
machine's own and models that LM Studio's **LM Link** reaches on other machines — through
one ordered list. Open it from the dashboard (the IgorLM app-grid launcher), or:

```bash
igorlmctl settings            # print the page's URL (http://127.0.0.1:1236/settings) and open it
igorlmctl models              # the same list in the terminal: what is used, in which order
igorlmctl models order local box2   # rank order: the first enabled model serves first
igorlmctl models enable box2  # or: disable NAME
igorlmctl models spread least-busy  # fill-first | least-busy | round-robin
igorlmctl models vision auto  # auto | an instance identifier | off
igorlmctl models reset        # back to backends.toml + the routing mode
igorlmctl reload              # after editing models.json by hand
```

- **The list** holds every engine from `backends.toml` plus the models LM Studio offers
  (read from `lms ps`/`lms ls` through the daemon, and from `/api/v0/models`). Nothing
  discovered is ever enabled for you: you choose what may be used and in which order.
- **Spread** says how calls share the enabled models. `fill-first` fills rank 0 up to its
  `parallel` limit before rank 1 gets anything; `least-busy` sends a call to the model with
  the fewest calls in flight, in rank order on a tie; `round-robin` takes turns.
- **A save applies live.** It writes `~/.local/state/igorlm/models.json`
  (`$IGORLM_MODELS_FILE` overrides) and tells the balancer to reload; the page and the CLI
  say when the file was written but not applied, and why. `reset` moves the file to
  `models.json.bak`, which IgorLM never reads (restore it by hand if you want it back).
- **Identifiers.** A model must be named by its device-unique instance identifier (for
  example `desk-qwen3.6-35b-a3b`), never the bare model key, unless LM Studio proves the key
  exists on exactly one device: LM Studio's `/api/v0/models` lists a prefixed instance
  identifier and the bare key side by side, with no device field, and can answer a bare key
  from an LM Link peer. For the same reason the installer never picks a model from
  `/api/v0/models`, which has no device field: its first `backends.toml` names the approved
  chat model (or `$IGORLM_CHAT_MODEL`) on this machine's LM Studio, and says when `lms ls`
  finds no local copy of it. Every other choice is made here, where discovery knows each
  model's location.
- **Privacy.** Enabling a model on another machine, or one whose machine IgorLM cannot
  tell, sends your source material there; the page warns before such a save. Only a model
  on this machine can be the one the healer loads (`autoload`).
- **Fast work through LM Link** needs the assistant prefill, because the mesh strips
  `reasoning_effort` (see `docs/remote-engine.md`): Qwen3-family models get it by default,
  other families are smart-only with a warning.

The performance report counts a call as overflow when a saved list served it past its
first model (fill-first or least-busy), and shows the calls per engine. The page answers
only on loopback, refuses foreign `Host`, `Origin` and cross-site requests, and needs a
per-page token for every change.

### Settings on a server-only host

On a server you reach over SSH, with no desktop and no browser, `igorlmctl settings` and
`igorlmctl dashboard` print the page's address, open nothing, and say how to reach it.

The page works from your own machine through an SSH tunnel, with no new code:
`ssh -L 1236:127.0.0.1:1236 <server>`, then open `http://127.0.0.1:1236/settings` locally.
Never widen the daemon's bind (`--host 0.0.0.0`) to reach it remotely: the Settings guard
trusts the loopback bind, and a remote client could then claim a loopback `Host`.

In the terminal itself, the model list is `igorlmctl models` (order, enable, disable, spread,
vision, connection, reset: the commands above), the Model catalog is `igorlmctl catalog`, and
LM Studio's role, the keeper and a hold are `igorlmctl lmstudio`. They talk to the daemon's
Settings API on `127.0.0.1:1236` (or `$IGORLM_DAEMON_PORT`), the one the page uses, so every
rule about what may be saved stays in the daemon.

## `backends.toml`

Engine identity lives in exactly one place: `~/.config/igorlm/backends.toml` (override
the path with `$IGORLM_BACKENDS`). `install.sh` writes a starter file the first time
(`python3 -m igorlm.backends first-config`), and never touches it again once it exists —
hand edits stick. Its `[engine.local]` is this machine's LM Studio (`http://127.0.0.1:1234`)
running the approved chat model at its approved context (`$IGORLM_CHAT_MODEL` /
`$IGORLM_CHAT_CTX` override both), so it works as written. The installer never picks a
model from LM Studio's listing (IgorLM never guesses): when `lms ls` shows no local copy of
that model, step 5 says so, and you download it (Settings → Model catalog, or `lms get`) or
choose an LM Link peer in Settings (`igorlmctl settings`). When LM Studio is not running
during the install, the same file is written and IgorLM uses it once LM Studio runs. See
`docs/backends.example.toml` for a fully-commented template.

```toml
[engine.local]                       # this machine's engine; the healer loads it
url = "http://127.0.0.1:1234"
model = "qwen3.6-35b-a3b"
context_budget = 172032
parallel = 1
suppresses_reasoning = true

# [engine.box2]                      # optional — up to 16 named engines in all
# ... see "Adding engines and LM Link models" below
```

| key | required | default | meaning |
|---|---|---|---|
| `url` | yes | — | this engine's OpenAI-compatible API base |
| `model` | yes | — | the model id this engine serves under |
| `context_budget` | yes | — | loaded context length in tokens; must be a positive integer |
| `parallel` | no | `1` | concurrent requests admitted to this engine (the balancer's per-backend limit); must be a positive integer if given |
| `suppresses_reasoning` | no | `true` | whether this engine's runtime actually honours `reasoning_effort` — must be an unquoted TOML boolean; a quoted `"false"` is rejected, never silently coerced |
| `suppression` | no | — | a fast method for an engine whose runtime ignores `reasoning_effort` (e.g. one reached through LM Link); v1 accepts only `"assistant-prefill"`. Requires `suppression_prefill`; together with `suppresses_reasoning = true` it is rejected (two methods). Implies `suppresses_reasoning = false` when that key is absent |
| `suppression_prefill` | with `suppression` | — | the assistant message the balancer appends to fast requests routed to this engine: the model family's empty think block, e.g. `"<think>\n\n</think>\n\n"` for Qwen3 (a TOML basic string, so `\n` is a real newline) |
| `model_key` | no | — | the LM Studio model key to load when `model` is a different identifier; the healer then loads `lms load <model_key> --identifier <model>` (used on a shared LM Studio, see below) |
| `gpu` | with `model_key` | — | GPU offload for that keyed load: `"max"`, `"off"` or a number from 0 to 1 |

Up to 16 engines, each `[engine.<name>]` with a name matching `[a-z0-9][a-z0-9_-]*`, are
listed `local` first and then in file order. `local` is the name the healer and the
routing modes treat as this machine; `remote` is the second engine the five routing modes
know. Names shaped like policy ids (`ordered`, `balanced*`, `engine-*`) are rejected. A
missing or unreadable file, invalid TOML, a bad name or a bad field all raise a loud error
naming the exact file and key to fix. Until a model list is saved, `backends.toml` and the
routing mode decide everything; after it, the list in Settings decides which engines are
used and in which order, and `backends.toml` still supplies each listed engine's fields.

### A shared LM Studio

When another program starts this machine's LM Studio (a systemd unit, say) and other callers
use it too, add an `[lmstudio]` table naming that owner. IgorLM then never starts, quits,
restarts or signals LM Studio, unloads only its own models, and keeps its chat model loaded with
the model keeper. `igorlmctl lmstudio role` shows the role a machine has. See
**`docs/shared-lmstudio.md`** for the table, the keeper, holding LM Studio for a game, and a
step-by-step hand-off.

## Adding engines and LM Link models

A second engine named `remote` unlocks up to six more balancer policy ids and three more
routing modes, with no code change; any number of engines, including models that LM Link
reaches on other machines, can be ordered in Settings. There are two ways to reach another
machine, with very different consequences for fast work; see **`docs/remote-engine.md`**
for the full recipe, including the measured fact that decides which one to pick.

## Keeping a host up to date, and sending changes back

An IgorLM deployment is one of two kinds, and `igorlmctl update` does the right thing for
each. A **release install** runs a versioned copy under `~/.local/share/igorlm/app` and moves
between published, signed releases
([Install from a release](#install-from-a-release-ubuntu-no-git)):

```bash
igorlmctl version            # the installed release's version line
igorlmctl update --dry-run   # asks the channel, installs nothing: current, available, refused or
                             #   failed (records the answer; repairs an interrupted switch first)
igorlmctl update             # download -> verify -> build the new version's venv beside the old
                             #   -> stop -> switch -> ./install.sh --refresh -> start -> health check
igorlmctl rollback           # back to the previous version, which is kept; no download
```

If the new version does not come up, the update switches back by itself and says so. After a
good update the version before it is kept and older ones are removed, so `rollback` goes back
one step and refuses when no previous version is kept. When the newer version changed the
format of the saved settings, `rollback` asks for `--restore-state`, which puts back the
settings saved before the update. `update --stash` and `contribute` are for a git install and
say so here. On a release install `update --check` (and `-n`) is accepted as the same thing as
`update --dry-run`; a git install takes `--dry-run` or `-n` and refuses `--check` as an unknown
flag. Exit status: 0 done or already current, 1 failed, 2 refused.

A **git install is a git checkout**, so there is nothing to sync and no copies to reconcile:
the code you run is the code in the repo, and an experiment you make on a deployed host is
just an uncommitted change. The rest of this section is about a git install, where two
commands wrap that with guard rails.

```bash
igorlmctl version            # commit / branch / dirty / ahead-behind (as of last fetch)
igorlmctl version --fetch    # ...ask origin first
igorlmctl update --dry-run   # what would change, touching nothing
igorlmctl update             # fetch -> ff-only pull -> ./install.sh (--no-doctrine unless the doctrine block is stale)
                               #   -> restart units -> doctor
```

A fetch that fails (origin unreachable, or some refs not updated) stops `update` and
`update --dry-run` at once with `fetch FAILED: <git's reason> — nothing changed` and exit 1, so
nothing is ever pulled or installed from the refs an earlier fetch left. `version --fetch` then
still prints its facts line, says `fetch failed: …` on stderr and exits 1. Home's Update ends
**failed** with the same reason, and after a failed Check for updates its updates line reads
"Could not check for updates: <reason>" until a fetch works again.

`update` **refuses to run over local changes a pull could clobber** and tells you the two ways
out, because on a host you have been experimenting on, silently discarding that work is the
one unrecoverable mistake. That is every change to a tracked file (modified, staged or
deleted), and an untracked file only when an incoming commit creates that same path. Other
untracked files (a notes or log file) are listed as "left alone" and the update goes ahead:

```
  REFUSING: you have local changes that a pull could clobber:
      M igorlm/server.py
  either send them back   : igorlmctl contribute -m 'what changed'
  or set them aside first : igorlmctl update --stash
```

`--stash` sets them aside and restores them after the pull (untracked files included).
`update` passes `--no-doctrine` except in one case: when `~/.claude/CLAUDE.md` holds a single,
well-formed IgorLM block (both markers, no hand-pasted copy) whose text is older than this
checkout's, it lets the installer refresh that block (after a backup, path printed), so one
command also deploys a doctrine change. It never appends a doctrine, and it only warns, in one
line, when the doctrine is unmanaged, duplicated or malformed; `igorlmctl install` handles
those.

Sending an experiment back upstream:

```bash
igorlmctl contribute -m "feat: what I changed" [-b my-branch]
```

It shows the diff, **runs the full suite and refuses to push if anything is red**, commits
on a branch (default `contrib/<host>-<timestamp>`) and pushes it. The host stays on that
branch so your experiment keeps running; `version` and `status` both report when a host is
not on `main`, and after the branch is merged you go back with
`git checkout main && igorlmctl update`.

A host that does not have Claude Code installed — an engine box you only ever reach over
the network — installs and updates fine: the MCP registration, the five hooks and the doctrine
(steps 9-11) skip themselves, and the daemon still serves any MCP client on
`http://127.0.0.1:1236/mcp`.

**Bootstrapping a host that predates these commands** needs one plain pull to fetch the
tool itself, after which `update` drives everything:

```bash
ssh myserver 'cd ~/IgorLM && git pull --ff-only origin main'
```

For another machine, there is no agent and no custom transport — it is ordinary ssh:

```bash
ssh myserver 'cd ~/IgorLM && ./bin/igorlmctl update'
ssh myserver 'cd ~/IgorLM && ./bin/igorlmctl version'
```

## Registering with an MCP client

`./install.sh` registers IgorLM with **Claude Code** automatically (user scope, every
project, over Streamable HTTP at `http://127.0.0.1:1236/mcp`). A Claude Code session
already running when you install won't see it — start a new session to pick it up. For
Kilo Code and other MCP clients, see **`docs/clients.md`**.

## Claude Code plugin

IgorLM can reach Claude Code in one of two ways, chosen by one setting, the **wiring
mode** (`igorlmctl integration` shows it; `igorlmctl doctor` prints it on its `wiring`
line):

- **`settings`** (the default): `install.sh` writes this checkout's five hooks (the Read
  gate, the Bash gate once for the Bash tool and once for the PowerShell tool, the clew gate
  and the SubagentStart briefing) into `~/.claude/settings.json` and the
  doctrine block into `~/.claude/CLAUDE.md`, as described under [Quick setup](#quick-setup).
- **`plugin`**: the IgorLM Claude Code plugin (`claude-plugin/` in this repo) runs the same
  five hooks and has a sixth, a SessionStart hook that injects the same doctrine when a
  session starts (`startup`, `/clear`, `/compact`). `install.sh` then writes nothing into
  `~/.claude/settings.json` or `CLAUDE.md`, and takes out what an earlier settings-mode
  install put there.

The plugin carries no gate code. Its launcher finds your checkout through
`~/.local/state/igorlm/install.json` (written by every `install.sh` run) and runs that
checkout's own gates, so the plugin and the daemon are always the same version. The MCP
registration (`claude mcp add … igorlm`, step 9) is the same in both modes, and the tools
keep their `mcp__igorlm__*` names. Never use both ways at once: a plugin hook and the same
hook in `settings.json` would both run. The mode keeps that from happening: in `settings`
mode an installed plugin defers and says so at session start.

**Linux (Ubuntu) and Windows.** On Windows prefer `settings` mode: the plugin's hooks are
started through Git Bash there, which costs about 50 ms more on every gated call than the
hooks `install.cmd` writes, and they do nothing where Git for Windows is not installed.
macOS is not supported yet.

### Install with the Claude Code plugin

1. Clone IgorLM to a stable path, for example `~/IgorLM`. **Never clone it under
   `~/.claude/plugins/`**: Claude Code replaces that directory on plugin updates, which would
   take the daemon's venv with it. `install.sh` refuses to run from there.

   ```bash
   git clone https://github.com/AmelioratesDevelopment/IgorLM.git ~/IgorLM
   cd ~/IgorLM
   ./install.sh --check            # dry run: what is present or missing
   ./install.sh --plugin           # the daemon, the MCP registration, wiring mode plugin
   ```

2. Get a model: open **Settings → Model catalog** (`igorlmctl settings catalog`) and
   download one that fits your GPU, then check `igorlmctl setup` and `igorlmctl doctor`.
3. Add your clone as the plugin marketplace and install the plugin. Your clone *is* the
   marketplace, so Claude Code needs no git credentials and loads the plugin in place:

   ```bash
   claude plugin marketplace add ~/IgorLM
   claude plugin install igorlm@igorlm
   ```

   (or in a session: `/plugin marketplace add ~/IgorLM`, then `/plugin install
   igorlm@igorlm`). Then start a new Claude Code session.
4. Check: `/plugin` lists **igorlm** ("IgorLM, created by Blake Azuela") and `/hooks`
   shows its hooks as plugin hooks. `igorlmctl doctor` shows `wiring : plugin` with no
   warning once a session has started (the plugin records a heartbeat at each session start).

Use exactly one marketplace for IgorLM per machine: two copies of the same plugin from two
marketplaces register only one of them. The first time Claude calls a `mcp__igorlm__*`
tool you may be asked to allow it; that is expected (a plugin cannot pre-approve tools).

**Updating.** `igorlmctl update` updates the daemon, and with a local-checkout marketplace
the plugin too (it is the same checkout). Start a new session or run `/reload-plugins` so
Claude Code picks up a changed plugin. If you use the public repository as a *remote*
marketplace instead (`/plugin marketplace add AmelioratesDevelopment/IgorLM`; a private git
host must let Claude Code's background git authenticate without a prompt, with an ssh-agent key
or a stored HTTPS credential), auto-update for it is off by default (turn it on in `/plugin` →
Marketplaces, or run `/plugin marketplace update igorlm`), and after an update run
`/plugin update igorlm@igorlm` and restart. When plugin and daemon versions do not
match, the plugin stays inert and tells you at session start which side to update.

### Migrating an existing install to the plugin

On a machine that already runs IgorLM in `settings` mode:

```bash
igorlmctl update                        # this version: the pointer, the integration command
claude plugin marketplace add ~/IgorLM  # your existing checkout's path
claude plugin install igorlm@igorlm
igorlmctl integration plugin            # retire the settings.json hooks and the CLAUDE.md block
```

Then start a new Claude Code session. `igorlmctl integration plugin` backs up
`~/.claude/settings.json` and `~/.claude/CLAUDE.md` into `~/.local/state/igorlm/backups/`,
removes only the five hooks whose command is exactly this checkout's (anyone else's hooks stay),
removes only the managed block between the `IGORLM:BEGIN`/`END` markers, and only then sets
the mode. If `CLAUDE.md` holds a hand-pasted doctrine copy (unmarked, or next to the managed
block) it changes nothing and tells you what to remove by hand first. Run it from the checkout
whose hooks are registered: the hooks it retires are that checkout's.

To go back: `igorlmctl integration settings`. It runs `./install.sh --claude-only --settings`,
which writes the hooks and the doctrine block back as `install.sh` always has, and switches the
mode only once both are back; until then the plugin keeps running the gates. Earlier
`--no-hook`/`--no-doctrine` choices are not remembered. Remove the plugin afterwards with
`claude plugin uninstall igorlm@igorlm` (while it is installed in `settings` mode it only
defers).

### Turning IgorLM hooks off

- `touch ~/.local/state/igorlm/gates.off` turns the Read, Bash and clew gates off in either
  mode (delete the file to turn them back on). The doctrine and the subagent briefing stay.
- `/plugin disable igorlm@igorlm` (or `/plugin` → disable) turns everything the plugin
  does off: gates, briefing and doctrine. Single plugin hooks cannot be turned off one by one.
  If you remove the plugin for good, run `igorlmctl integration settings`, or no gates run
  at all (`igorlmctl doctor` warns when no plugin session has ever started, or none for
  7 days).
- `disableAllHooks` in your Claude Code settings turns the plugin's hooks off too.

The gates also stand aside by themselves in a session that cannot use the tools they point
to: while the daemon or the balancer is down, and while Claude Code has no IgorLM server
registered. The second is read from Claude Code's own `~/.claude.json` (only read, never
written): when that file names no MCP server at `127.0.0.1:1236`, every call passes and no
subagent is briefed. That is the state of a machine where the hooks are installed and the
server is still yours to add (Claude Code as an editor extension, with no `claude` command
for the installer to run); the gates start working as soon as the server is there. If you
register the server somewhere that file does not show (a managed configuration), set
`IGORLM_GATES_REGISTERED=1` in the environment Claude Code starts in.

### Managed Claude Code settings

If your Claude Code account is managed by your organization, two managed settings matter.
`allowManagedHooksOnly` blocks plugin hooks unless the managed settings force-enable this
plugin through `enabledPlugins`. `strictPluginOnlyCustomization` covering MCP servers blocks
the user-scope MCP registration `install.sh` makes (and settings-mode hooks as well). If
either applies to you, the IgorLM hooks or tools will not load; ask whoever manages your
Claude Code settings, and tell the IgorLM maintainer.

## Uninstall

```bash
igorlmctl uninstall --all    # take out everything IgorLM put on this machine
igorlmctl uninstall          # the plain form: registrations only, then it asks about the rest
```

Both forms first stop and disable the `igorlm` and `igorlm-balancer` services (systemd units
on Ubuntu, Task Scheduler tasks on Windows) and remove their unit files, the report refresh
timer and its service (one you masked stays), the legacy tray autostart entry
(`igorlm-tray.desktop`) and the launcher (the app-grid entry, or the Start Menu shortcut
"IgorLM"), and unregister the MCP server from Claude Code. They also remove this checkout's
five Claude Code hooks from `~/.claude/settings.json` (backed up first), the install pointer,
and the `~/.local/bin/igorlmctl` link when it points into this install (a link to anything else, or a
regular file, is kept and named). A later `install.sh` from another place also replaces a
leftover link into an IgorLM tree that is gone or that no install claims, without `--force`.
`igorlmctl` runs on the system Python (3.11 or newer), uninstall included: `bin/igorlmctl`
(and `bin\igorlmctl.cmd` on Windows) only start `igorlm/ctl.py`, the one implementation for
both systems, and say so when no Python is on `PATH`.

What is then left is IgorLM's own. The plain form lists it and, at a terminal, asks whether
to remove it too (default no); with nobody at a terminal it removes nothing more.
`--all` removes it after one yes (`--yes` answers that yes, which is how a script does it),
and `--keep` keeps it without asking. The list:

- `~/.local/state/igorlm/` — the savings ledger, the routing-mode state, the backups of your
  Claude Code files and the raw outputs `run_and_digest`/`search`/`clew_digest`/`clew_explore`
  keep as audit trails (bounded: the newest 200, none older than 7 days, 256 MiB in total —
  override with `IGORLM_RAW_KEEP_FILES` / `IGORLM_RAW_KEEP_SECONDS` / `IGORLM_RAW_KEEP_BYTES`;
  files written in the last 16 minutes, `IGORLM_RAW_BYTES_GRACE_SECONDS`, are spared by the
  byte budget, so the total can briefly go over it; one `search` keeps at most 64 MiB,
  `IGORLM_RAW_MAX_BYTES`). A plain uninstall keeps it, so a reinstall picks up where you left
  off; `--all` removes it
- `~/.config/igorlm/` — your `backends.toml`
- IgorLM's block in `~/.claude/CLAUDE.md` (between the `<!-- IGORLM:BEGIN -->`/
  `<!-- IGORLM:END -->` markers): only the block is removed and the rest of the file is as it
  was; a file that held nothing else is deleted
- `~/.local/bin`, when the `igorlmctl` link was all that was in it: the empty folder, and on
  Windows its entry in your own PATH setting
- IgorLM's own files: for a release install the app directory in force
  (`~/.local/share/igorlm/app/` on Linux, `%LOCALAPPDATA%\igorlm\app` on Windows, or
  `IGORLM_APP_DIR` if you set it; every installed version and its `.venv`), and for an
  install the one-command line downloaded the cloned repo directory itself. They are removed
  by a process of its own a moment after the command ends (leave that folder first if your
  terminal is in it). A clone you made yourself is never removed: it is yours, and the
  command says so. Nor is a release app directory that is not the one in force: it stays, is
  named, and you delete it by hand

`igorlmctl uninstall` never removes LM Studio or its models. It runs no `lms` command and
deletes nothing in LM Studio's folder, so LM Studio (the app, or the headless engine the
installer brought), the two models the install downloaded (about 17 GB) and any model you
downloaded from the Model catalog stay, and it prints where they are. They are LM Studio's
files: delete them in LM Studio (My Models), or remove their folders from its models folder
(`~/.lmstudio/models` unless LM Studio's settings name another). If you installed the IgorLM
Claude Code plugin, take it out with `claude plugin uninstall igorlm@igorlm`.

## Contributing and security

Bug reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Please report
a vulnerability privately, as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## License

IgorLM, created by Blake Azuela.

MIT — see [`LICENSE`](LICENSE).
