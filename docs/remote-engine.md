# Models and LM Link

IgorLM can use any number of LM Studio models: this machine's own, models that LM
Studio's **LM Link** reaches on your other machines, and engines reached through an SSH
tunnel. They are used in one **ordered list** that you edit in Settings (the dashboard,
`igorlmctl settings`, or `igorlmctl models` in a terminal). This
page covers that list, how LM Link models are named, what leaves the machine, and the two
ways to reach another machine, which differ in how it can serve "fast" (no-reasoning)
work.

## The ordered list

Until you save a list, IgorLM routes exactly as before: the engines in
`~/.config/igorlm/backends.toml` (`local`, an optional `remote`, up to 16 named engines
in all) and the routing mode (`igorlmctl mode`). The first save writes
`~/.local/state/igorlm/models.json` and from then on the list decides:

- **Order.** The enabled models in rank order; rank 0 serves first.
- **Spread.** `fill-first` fills rank 0 up to its `parallel` limit before rank 1 gets a
  call; `least-busy` sends a call to the model with the fewest calls in flight (rank order
  on a tie); `round-robin` takes turns. A model too small for a prompt is skipped for that
  call, and a model that drops out (an LM Link peer that went offline) cools down while the
  next one serves.
- **Entries.** Each engine in `backends.toml` is an entry (its fields stay in the TOML), and
  so is each model LM Studio offers: Settings lists them from `lms ps` / `lms ls` (run by
  the daemon, which knows which device holds each instance) and `/api/v0/models`. A
  discovered model is never enabled for you.
- **Applying.** A save tells the balancer to reload, and the page or CLI says whether it
  was applied, or written but not applied and why. `igorlmctl reload` applies a hand edit
  of `models.json`; `igorlmctl models reset` moves the file to `models.json.bak` (never
  read by IgorLM) and returns to `backends.toml` plus the routing mode.
- **Reports.** The performance report counts a call as overflow when it was served past the
  list's first model under `fill-first` or `least-busy` (under `round-robin` every model
  serves by spread), and shows the calls per engine.

## Identifiers: the instance, never the bare model key

LM Studio names a loaded model two ways. The **model key** (`qwen3.6-35b-a3b`) names the
download; the **instance identifier** names one loaded copy on one device, by convention
with a device prefix: `desk-qwen3.6-35b-a3b` on this machine, `remote-qwen3.6-35b-a3b` for a
peer. `/api/v0/models` has no device field: it lists a prefixed instance identifier and the
bare key side by side, and a bare key can be answered by this machine or by a connected
LM Link peer. So a model is always named by its instance identifier, and Settings refuses
a bare model key unless `lms` proves it exists on exactly one device. The installer never
guesses a model either: it writes a first `backends.toml` with one engine, this machine's
LM Studio, serving the approved chat model (`IGORLM_CHAT_MODEL`). It asks `lms ls --json`
whether that model is on this machine; when it is not, the installer says so and points you
to the Model catalog (or `lms get`) or to Settings to choose an LM Link peer. LM Link peers
are never written by the installer: you add them in Settings, where discovery knows each
model's location.

To declare an engine in `backends.toml` by hand, find the identifiers with:

```bash
lms ps --json | jq '.[] | {identifier, modelKey, deviceIdentifier}'   # null device = this machine
```

## Privacy: what leaves the machine

A model on another machine receives the source material of every call routed to it. An
entry whose device is not this machine, or cannot be told (its location reads `unknown`,
for example when its URL is not this host), is treated as LM Link for every privacy rule:
enabling it shows a warning before the save, and it can never be the model the healer
loads (`autoload` is for a model on this machine only). Settings and its API answer only on
loopback and refuse foreign `Host`, `Origin` and cross-site requests.

## Path 1 — LM Studio's LM Link mesh (primary, recommended default)

The easiest way to add a machine: no SSH setup, nothing to keep running yourself, and the
easiest for someone else to reproduce. If both machines run LM Studio with its LM Link
networking feature connected, the peer's loaded model shows up under its own instance
identifier right on your **local** LM Studio's own API — you never open a connection to the
remote host directly. Enable it in Settings (Qwen3-family models get the prefill below by
default; other families are smart-only, with a warning), or declare it in `backends.toml`,
which stays entirely on your own machine:

```toml
[engine.remote]
url = "http://127.0.0.1:1234"        # still your LOCAL LM Studio endpoint
model = "remote-qwen3.6-35b-a3b"     # the mesh's distinct id for the remote machine
context_budget = 172032
parallel = 1
suppresses_reasoning = false          # see "the measured fact" below — do not set true
suppression = "assistant-prefill"     # fast work through the mesh — see "the prefill"
suppression_prefill = "<think>\n\n</think>\n\n"   # Qwen3's empty think block
label = "second-box"                  # optional: how reports name this engine
```

`label` is optional and only names the engine in reports (`igorlmctl performance` and its
page say "second-box" instead of "remote engine"); it must be a non-empty string.

Confirm the peer's model is loaded and note its instance identifier (not the bare key,
see "Identifiers" above) before writing the config:

```bash
lms ps --json | jq '.[] | {identifier, modelKey, deviceIdentifier}'
```

### The measured fact

**LM Studio's LM Link mesh strips the `reasoning_effort` field in transit.** An identical
request, same runtime, sent two ways: **0** reasoning tokens when it reaches the engine's
own API directly, **145** reasoning tokens when proxied through the mesh. The mesh cannot
be made to suppress reasoning — this is not a configuration problem, it is what the mesh
does to the request.

Because of that, a mesh-reached engine's `suppresses_reasoning` must be `false`. Setting
it `true` for a mesh-reached engine would silently return full-reasoning answers under a
policy id whose whole point is "no reasoning" (`backends.py`'s A1.3 rule) — IgorLM
refuses to guess around this; you must say it plainly in the config, and `false` is what's
true of the mesh.

### Fast work through the mesh: the assistant prefill

One request-level switch **does** survive the mesh: a trailing assistant message holding
the model family's own empty think block. For the Qwen3 family that is
`"<think>\n\n</think>\n\n"` — the exact token sequence its chat template writes when
thinking is turned off. Measured through LM Link on 2026-10-14 (`tests/live_overflow.py`):

- **0 reasoning tokens** at 2.4K and at ~96.6K prompt tokens, `finish_reason` `stop`, no
  `<think>` in the content (a short two-sentence request without the prefill spent 603
  reasoning tokens; with it, 0);
- **tool calls still parse** after the prefill (two `clew_explore`-shaped turns returned
  `tool_calls` with 0 reasoning, and the tools-withheld final turn answered cleanly);
- the count is reported where every engine reports it,
  `usage.completion_tokens_details.reasoning_tokens`, and a streamed reply carries no
  reasoning deltas.

Declare it with two keys (`suppression = "assistant-prefill"` and `suppression_prefill`,
a TOML basic string so `\n` is a real newline). The **balancer** appends it, only to fast
requests it routes to that engine and only after routing; local requests are never
touched, and a request that already ends with an assistant message is never sent there.
`backends.py` rejects a bad combination by name (a prefill without its method, an empty
prefill, or `suppression` together with `suppresses_reasoning = true`).

**The prefill is model-family specific.** It works because Qwen3's template treats an
empty think block as "thinking done". Use the empty think block of the model the remote
machine actually serves; if it changes model family, change or remove the two lines.
Should a runtime update ever make the prefill stop working, nothing fails silently: the
ledger's `reasoning_tokens` shows it, `igorlmctl effectiveness` counts "fast rows that
reasoned", and a one-shot fast call (every tool but `clew_explore`, whose turns have no
empty-answer retry) that comes back empty after reasoning is retried once with room to
think (with a `⚠` note), so it still answers.

With the prefill the remote is a full peer: all ten policy ids exist, every routing mode
is available (`remote-only` included), and in the default `local-first` mode a fast call
that finds local busy goes to an idle remote at once instead of queueing — exactly what
smart calls already did. `doctor` shows each engine's method (`fast: assistant-prefill`).

**When the remote machine goes away.** LM Link drops an offline peer's model id, and LM
Studio then answers `400 model_not_found` for it. For a request whose policy could use
more than one engine (`balanced*`, i.e. the `local-first`, `remote-first` and `balanced`
modes, or a saved list with more than one enabled model), the balancer puts that engine
into its 30 s cooldown and answers 502, and IgorLM's one retry lands on the next engine,
so the call still answers. A request pinned to the remote (`remote-only` mode, or a list
whose only enabled model is the peer) gets LM Studio's own 400 instead: there is nowhere
else for it to go, and enabling a model on this machine is the fix.

### The consequence without a prefill, concretely

With `suppresses_reasoning = false` and no `suppression`, the engine has no fast method:
`backends.policies_for()` cannot construct a `remote-fast` policy id (a *pinned* fast policy
needs the pinned engine itself to suppress reasoning). That ripples into the routing modes
(`igorlm/routing_mode.py`):

- **`remote-only` becomes unavailable** — it needs both `remote-fast` and `remote`, and
  `remote-fast` doesn't exist. `igorlmctl mode` and the dashboard both grey it
  out.
- **`remote-first` and `balanced` keep working**, because their fast twins
  (`balanced-remote-fast`, `balanced-rr-fast`) are *unpinned* — satisfiable as long as
  `local` suppresses reasoning, which it does by default. In practice: fast calls land on
  local, smart (reasoning) calls reach the remote engine.
- `local-first` and `local-only` are unaffected either way.

A mesh-reached remote engine without a prefill serves **smart traffic only**.

## Path 2 — the engine's own API directly (SSH tunnel), for fast-on-remote

The other way to let the remote engine serve fast (no-reasoning) traffic — for a model
family with no usable prefill, say — is to reach its **own** HTTP API instead of the mesh,
where `reasoning_effort` arrives intact. One way is a local SSH port forward kept alive by
a user systemd unit.

**No such unit ships with this project.** Create it yourself, e.g.
`~/.config/systemd/user/igorlm-remote-tunnel.service`:

```ini
[Unit]
Description=SSH tunnel to the remote engine's own LM Studio API
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart=/usr/bin/ssh -N \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=15 \
    -o ServerAliveCountMax=3 \
    -L 127.0.0.1:1238:<engine-host-or-bridge>:1234 \
    <ssh-host>
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
```

Replace `<engine-host-or-bridge>` with the address the *remote* end of the SSH connection
uses to reach the engine's LM Studio API (often `127.0.0.1` if you're forwarding to the
same host you SSH into; a separate hostname/IP if the engine sits behind a bridge host),
and `<ssh-host>` with the SSH destination (an entry in `~/.ssh/config` works well here so
the unit doesn't need to carry user/key details). `1238` is an arbitrary local port,
chosen only to avoid the four ports IgorLM itself uses (1234 LM Studio, 1235 balancer,
1236 daemon, 1237 vision) — pick any free port you like.

```bash
systemctl --user daemon-reload
systemctl --user enable --now igorlm-remote-tunnel.service
```

### Verify

```bash
curl -s http://127.0.0.1:1238/v1/models | jq .
```

Then send a no-reasoning completion and check its `usage` for `reasoning_tokens: 0` — that
confirms `reasoning_effort` actually reached the engine (proof this request did **not**
take the mesh path):

```bash
curl -s http://127.0.0.1:1238/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<remote-model-id>","messages":[{"role":"user","content":"say hi"}],
       "reasoning_effort":"none","max_tokens":20}' \
  | jq '.usage'
```

### Configure

```toml
[engine.remote]
url = "http://127.0.0.1:1238"        # the tunnel's local end, not :1234
model = "<remote-model-id>"
context_budget = 172032
parallel = 1
suppresses_reasoning = true           # the engine's own API honours reasoning_effort
```

With this, `backends.policies_for()` builds all ten policy ids and all five routing modes
are available, `remote-only` included.

The engine may have any valid name (`[engine.box3]` beside an LM Link `remote`, say); the
routing modes know only `local` and `remote`, and the ordered list knows every engine.
Settings cannot discover a tunnel engine, because discovery reads the primary LM Studio
connection: declare it in `backends.toml`, and it appears in Settings as an entry with its
own URL, to enable and order like any other.

## Summary

| | LM Link mesh (Path 1) | SSH tunnel to the engine's own API (Path 2) |
|---|---|---|
| setup | none — both machines just need LM Link connected | a systemd user unit you create and run yourself |
| `url` in `backends.toml` | your local `:1234` | the tunnel's local port (e.g. `:1238`) |
| `suppresses_reasoning` | `false` (must be) | `true` (once verified) |
| fast method | `suppression = "assistant-prefill"` (model-family specific) | `reasoning_effort` (any model) |
| serves | fast **and** smart with the prefill; smart only without | fast **and** smart traffic |
| `remote-only` mode | available with the prefill; unavailable without | available |
| `local-first` fast work | overflows to remote with the prefill; stays local without | overflows to remote |
