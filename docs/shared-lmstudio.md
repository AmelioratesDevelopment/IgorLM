# A shared LM Studio: when another program owns it

Some machines run LM Studio for more than IgorLM. Another program starts it, often as a
systemd unit, and other callers use it too: containers, other machines over LM Link, an
embedding model someone else loads. IgorLM can still keep its own chat model loaded there.
It just never acts as the owner.

This page explains how IgorLM decides who owns LM Studio, what it never does on a shared
machine, how to describe the owner in `backends.toml`, how to hand model keeping over to
IgorLM safely, and the keeper lease contract for a watchdog that keeps running beside it.

The page is written for Linux, where the owner is usually a systemd unit. Windows has no
systemd: [On Windows](#on-windows) says what is the same there and what is not.

## The three roles

IgorLM gives each machine one LM Studio role. `igorlmctl doctor` shows it on the
`lm studio role` line.

| Role | When | What IgorLM does |
|---|---|---|
| `own` | An engine URL names this machine's LM Studio, and no other owner is configured or detected. | Starts, quits and loads, as on a normal desktop. |
| `shared` | An engine URL names this machine's LM Studio, and another program owns it. | Loads and unloads only its own models. Never starts, quits, restarts or signals LM Studio. |
| `view-only` | No engine URL names this machine's LM Studio. | Only calls it. |

An engine URL "names this machine" when its host is a loopback address (`127.0.0.1`,
`localhost`, `::1`), or the host of `IGORLM_LMSTUDIO` when you set that variable yourself.

The `[lmstudio]` table in `backends.toml` decides the owner. IgorLM also reads the cgroup of
the running LM Studio process. If LM Studio runs inside a systemd unit that is not IgorLM's,
the role becomes `shared` even without the table. Detection can only make a machine `shared`,
never `own`. Doctor then asks you to write the owner down.

Check the role a URL would get without changing anything:

```bash
igorlmctl lmstudio role
igorlmctl lmstudio role --url http://127.0.0.1:1234
```

## What IgorLM never does on a shared machine

- It never starts, quits, restarts, updates or signals LM Studio. Quit LM Studio, Stop
  everything and update jobs are refused with a message that names the owner.
- It never unloads a model it did not load. "Free until needed" and bench sessions touch only
  IgorLM's own instances.
- It never unloads a protected model outside a maintenance window (see below). On a shared
  machine the chat model is protected, because other callers use it.
- It runs no `lms` command while LM Studio's API does not answer, so `lms` never starts a
  second LM Studio by accident.
- It never uses `sudo`.

One exception: when the owner is a **user** unit (`user:<unit>`) and LM Studio is down with no
LM Studio process left, IgorLM may run `systemctl --user start <unit>`. It never runs
`restart`, and it never starts a system unit.

When LM Studio is down and IgorLM may not start it, calls fail quickly with the owner's name
and a recovery hint. Set your own hint with `recovery` (see below).

## The `[lmstudio]` table

Add it to `~/.config/igorlm/backends.toml`. Every key is optional. Older IgorLM versions
ignore the table.

```toml
[lmstudio]
owner = "system:lmstudio.service"                # who starts LM Studio here
keeper = "auto"                                  # "auto" | "on" | "off"
conflicting_units = ["system:model-watchdog.timer"]   # other programs that keep models loaded
external_hold_files = ["/run/model-watchdog.hold"]    # files that mean "do not load now"
recovery = "ask the admin to restart lmstudio.service"  # one line shown when LM Studio is down
protected_identifiers = ["my-embed-model"]       # never unloaded outside a maintenance window
```

| Key | Default | Meaning |
|---|---|---|
| `owner` | `"igorlm"` | `"igorlm"`, `"system:<unit>"`, `"user:<unit>"` or `"external"` (another program with no unit). |
| `keeper` | `"auto"` | `"auto"` runs the model keeper on a shared machine only. `"on"` also runs it on an own machine. `"off"` never runs it. |
| `conflicting_units` | `[]` | Units that also keep models loaded. While one is active, the keeper and bench sessions stand down. |
| `external_hold_files` | `[]` | Absolute paths. While one exists, IgorLM loads nothing. |
| `recovery` | — | One printable line, at most 300 characters. |
| `protected_identifiers` | `[]` | At most 16 `lms ps` identifiers (printable, no spaces) that IgorLM never unloads outside a maintenance window. The chat model of a shared machine is protected without being listed. |
| `[lmstudio.lease]` | absent | The keeper lease for a partner watchdog: see [Keeper lease contract v1](#keeper-lease-contract-v1). |

An invalid table never makes IgorLM the owner. IgorLM then treats LM Studio as owned by
another program, keeps the keeper off, and doctor and `igorlmctl setup` (S17) say what is
wrong.

## Loading under your own identifier

On a shared machine the chat model often runs under an identifier other callers use, not under
its model key. Give the engine both:

```toml
[engine.local]
url = "http://127.0.0.1:1234"
model = "chat-qwen3.6-35b-a3b"     # the identifier callers use
model_key = "qwen3.6-35b-a3b"      # the LM Studio model key to load
gpu = "max"                        # "max", "off" or a ratio from 0 to 1
context_budget = 172032
parallel = 1
```

IgorLM then loads with `lms load <model_key> --identifier <model> --gpu <gpu> ...`.
Without `model_key` nothing changes. `gpu` needs `model_key`.

## The model keeper

On a shared machine nothing else may keep IgorLM's chat model loaded. The keeper does. It is
a thread in the IgorLM daemon that checks once a minute, whether or not anyone calls
IgorLM. When the chat model is missing, it loads it. When it runs with the wrong context or
parallel, it reloads it.

The keeper stands down, and runs no `lms` at all, while:

- LM Studio's API does not answer (the owner restarts LM Studio, not IgorLM);
- the owner unit is starting or stopping;
- any hold is live: an IgorLM management job, a bench session, your own hold, or a file from
  `external_hold_files`;
- a unit from `conflicting_units` is active (with the keeper lease, a partner unit whose
  handshake is live does not count; see
  [Keeper lease contract v1](#keeper-lease-contract-v1));
- you used "Free until needed" and nothing has needed the model since;
- the chat model is missing and something else uses more than 1 GiB of GPU memory (a game).

A failed load waits 1, 2, 5, 15, then 30 minutes before the next try. At most 3 loads run in
any hour. Both limits survive a daemon restart.

```bash
igorlmctl lmstudio keeper            # what it did last, and the load it would run
igorlmctl lmstudio keeper --now      # check now, past the backoff and the hourly cap
```

Doctor and the Home tab show the same line, for example
`keeper     : healthy (40 s ago; shared, owner system:lmstudio.service)`.

## Holding LM Studio yourself

Need the GPU for something else, such as a game? Hold LM Studio. No `sudo` is needed.

```bash
igorlmctl lmstudio hold --for 2h --reason gaming
igorlmctl lmstudio release
```

While the hold lasts, IgorLM loads nothing, the keeper stands down, and IgorLM calls fail
with the hold's text. A hold ends by itself after at most 24 hours.

## Protected models and the maintenance window

A protected model is one IgorLM never unloads on its own: the identifiers in
`protected_identifiers`, and, on a shared machine, the chat model. "Free until needed" leaves
it loaded and says so, and a bench session that would unload it does not start. Each time
IgorLM keeps a protected model loaded instead of unloading it, it writes one journal line:

```text
igorlm: kept my-embed-model loaded (protected): open a maintenance window with `igorlmctl lmstudio window`
```

When the machine's owner agrees to a change, open a maintenance window:

```bash
igorlmctl lmstudio window --for 2h --reason "owner OK for a bench run"
igorlmctl lmstudio window --for 1h --at 22:00 --reason "owner OK for a repair"
igorlmctl lmstudio window              # status
igorlmctl lmstudio window --close
```

While the window is open, an action you start (a bench session, "Free until needed", a
management job) may unload a protected model. The window starts and stops nothing by itself.
A window lasts at most 12 hours, starts at most 24 hours ahead and needs a reason. There is
one window at a time: opening another replaces it, and the reply says which window it
replaced. Each change writes a journal line:

```text
igorlm: maintenance window opened: 20:00-22:00 (<reason>)
igorlm: maintenance window scheduled: 22:00-23:00 (<reason>)
igorlm: maintenance window replaced: 22:00-23:00 (<reason>)
igorlm: maintenance window closed: 20:00-22:00 (<reason>)
```

"opened" is a window that starts now and "scheduled" one that starts later (`--at`); no
further line is written when a scheduled window begins. "replaced" names the window that was
open or still to come, and comes just before the new window's line. A time on another day
carries its date.

A bench session needs a window that lasts until the session's end, and 15 minutes longer
when the benchmarked model is itself protected, because the restore unloads it after the
session ends. The model keeper never unloads a protected model, even inside a window: when
the chat model is loaded at another context or parallel, it stands down and doctor warns, and
you repair it by hand inside a window.

With the keeper lease configured, an open window also appears in the lease as `window_until`,
so a partner watchdog expects a protected model to be absent then (see
[Keeper lease contract v1](#keeper-lease-contract-v1)).

Protection covers unloads only. On a machine IgorLM owns, quitting, restarting or updating
LM Studio (an action you start) still drops every model, protected or not. On a shared machine
IgorLM refuses those actions anyway.

## What `igorlmctl setup` shows

- **S8** "LM Studio's server listens on this machine only". A server bound to a bridge
  address, such as the docker bridge `172.17.0.1`, is ok: only this machine and its
  containers or virtual machines reach it. A bridge with a physical network card in it is part
  of your network, so it still warns. One caveat: Linux answers on any of its addresses, so a
  device on your network that sends traffic for the bridge address to this machine could reach
  it too. If that matters, block the port in your firewall.
- **S10** "JIT model loading". On a shared machine, JIT on is a warning. A caller's request
  would load a model at LM Studio's default context, and the keeper would race it. Turn JIT off
  in LM Studio's server settings. IgorLM never changes them.
- **S17** "LM Studio's owner". The configured owner, the owner the cgroup shows, and whether
  the owner unit is active.
- **S18** "Model keeper". Whether the keeper runs, what it did last, and whether another
  keeper is active.

On an own machine without an `[lmstudio]` table, S17 and S18 show "does not apply". They never
block "ready".

## Bench sessions on a shared machine

A bench session swaps only IgorLM's own chat instance. Other programs' models stay loaded.
The session refuses to start when the candidate does not fit beside them, or while a
`conflicting_units` unit is active. Before it unloads anything, it says how long other callers
of the chat identifier will see "model not found".

## Handing model keeping over to IgorLM

Use this when another program keeps the chat model loaded today and IgorLM should take
over. Do each step as your own user. The other program's steps are done by whoever maintains
it. Keep a copy of `backends.toml` before you start.

1. **Update IgorLM** (`igorlmctl update`). This changes neither `backends.toml` nor LM
   Studio.
2. **Describe the owner.** Add the `[lmstudio]` table with `owner`, the other program's keeper
   in `conflicting_units`, and its hold file in `external_hold_files`. Add `model_key` and `gpu`
   to the engine. Leave the engine URL as it is. Run `igorlmctl restart`.
   Check: `igorlmctl doctor` shows the role and no table problem.
   `igorlmctl lmstudio role --url http://127.0.0.1:1234` says `shared`.
   Undo: restore the copy and restart.
3. **Switch the URL.** Point the engine at a loopback address (see the next section if LM
   Studio listens on a bridge address only). Run `igorlmctl restart`.
   Check: doctor shows `role: shared`; the keeper line says it stands down because the other
   keeper is active, and `would: healthy`; Quit LM Studio is refused and names the owner; an
   IgorLM call works; `igorlmctl setup` shows S17 ok and S18 warning about the other
   keeper.
   Undo: put the old URL back and restart.
4. **Watch for a day.** Look for any `lms daemon`, `lms server` or `systemctl` command in
   `journalctl --user -u igorlm --since yesterday`. There should be none.
5. **The other program stops keeping the chat model.** Its maintainer disables its keeper unit.
   Check: within a minute the keeper line and S18 say `healthy`.
   Undo: re-enable that unit. IgorLM's keeper stands down again by itself.
6. **Tidy up.** Once you use `igorlmctl lmstudio hold` instead of the other program's hold
   file, remove that file from `external_hold_files`.

The other program can keep restarting LM Studio when it crashes. IgorLM does not take that
over.

If the other program's watchdog must keep running, it does not have to stop keeping in step 5.
It can defer to IgorLM instead, through the keeper lease below.

## Keeper lease contract v1

Use this when another program's watchdog keeps running on the machine and should leave
IgorLM's chat model to IgorLM's keeper. IgorLM writes a **lease** file that says its
keeper is alive and in charge of named identifiers. The watchdog reads it on every run, writes
an **acknowledgement** (ack) file, and defers reloads of those identifiers while the lease is
fresh. Everything else stays the watchdog's job.

This section is the whole contract. A watchdog author can implement it without reading IgorLM
code.

> **Version note.** `[lmstudio.lease]` requires an IgorLM build with the handshake (IgorLM
> reads the ack before it acts): this release onwards. An earlier build writes the lease but
> never reads the ack. There, every claim beside an active partner times out after
> `ack_ttl_s`, and in that time neither side reloads the chat model. Do not add the sub-table
> on an earlier build.

### The rule both sides follow

At most one side acts on a kept identifier at any time. The watchdog defers only after it has
written an ack. IgorLM's keeper acts beside an active partner only after it has read an ack
that names its current claim. When either file is missing, stale or invalid, the keeper does
not act and the watchdog runs its own logic.

```text
 IgorLM keeper                         lease file              ack file              watchdog
 start: new claim C                ->  starting, C, seq 1
 tick: partner active, no ack      ->  claiming, C, seq 2
                                                                                     <- reads lease: fresh
                                                               C, deferring: true    <- writes ack, then defers
 tick: ack names C, fresh          ->  keeping, C, seq 3       (the keeper may now load and reload)
 stop / fault / not wanted         ->  stopping / released
                                                               deferring: false      <- stale or released: own logic
```

### Configure IgorLM: `[lmstudio.lease]`

```toml
[lmstudio]
owner = "system:lmstudio.service"
conflicting_units = ["system:model-watchdog.timer"]

[lmstudio.lease]
ack_file = "/run/model-watchdog-ack.json"
partners = ["system:model-watchdog.timer"]
```

| Key | Default | Meaning |
|---|---|---|
| `ack_file` | required | Absolute path of the ack the watchdog writes. |
| `partners` | required | A non-empty list of `"system:<unit>"` / `"user:<unit>"`. Each must also be in `conflicting_units`. Only these units may defer; any other active `conflicting_units` unit still stands the keeper down, and the lease says `released`. |
| `file` | `$XDG_RUNTIME_DIR/igorlm/keeper-lease.json` | Absolute path of the lease. With `XDG_RUNTIME_DIR` unset or not absolute: `/run/user/<uid>/igorlm/keeper-lease.json`. |
| `ack_ttl_s` | `300` | An integer from 60 to 1800: how old an ack may be and still count, and how long a claiming period waits for a matching ack. |

An unknown key or a bad value makes the whole `[lmstudio]` table invalid, with the effects
described under the table above. Without `[lmstudio.lease]` IgorLM writes, reads and runs
nothing new.

IgorLM reads `[lmstudio.lease]` when the daemon starts. After adding, changing or removing it,
run `igorlmctl restart`. Until then a keeper started without the sub-table writes no lease and
never treats a partner as deferring, and doctor says to restart.

### The lease file

IgorLM writes the lease atomically (a temporary file in the same directory, fsync, rename),
mode 0644, as one line of JSON of at most 4096 bytes. It creates only a missing final
`igorlm/` directory (0755) whose parent exists, and never any other directory. It never
writes the lease anywhere else when a write fails; the failure is one journal line.

The keeper writes the lease from its own thread only, never from a heartbeat thread, so a hung
keeper lets its lease expire. It writes:

- at daemon start (`starting`);
- at the end of every check, once a minute with ±10 % jitter;
- just before a load or reload (`loading`), and again just before that load's one retry, so the
  lease never lapses during a load;
- at a clean stop (`stopping`). After a `released` lease a stop writes nothing, so the release
  stands.

Where the lease is configured but the keeper is not wanted (keeper off, not eligible), the
daemon writes one `released` lease at start.

```json
{"schema": 1, "kind": "igorlm-keeper-lease", "claim": "9f2c4e7a1b3d5f60", "seq": 418,
 "written_at": 1764507600.4, "expires_at": 1764507846.4, "in_charge": true,
 "state": "keeping", "reason": "keeper healthy: example-chat is loaded",
 "models": [{"identifier": "example-chat", "context": 32768, "parallel": 1}],
 "hold_until": null, "window_until": null, "claimed_at": null, "keeper_pid": 123456,
 "keeper_started": 1764500000.0, "keeper_start_ticks": 81234567, "tick": 1764507600.0,
 "verdict": "healthy", "rule": "ok", "unit": "", "first_by": 1764500062.0,
 "error": "", "error_at": 0.0}
```

| Field | Type | Meaning |
|---|---|---|
| `schema` | int | `1`. |
| `kind` | str | `"igorlm-keeper-lease"`. |
| `claim` | str | 16 random hex characters. New at every daemon start and at the first in-charge write after a release. |
| `seq` | int | 1 for a new claim, then one more per write. |
| `written_at` | number | Unix time of this write. |
| `expires_at` | number | Unix time the lease ends (see Timing). |
| `in_charge` | bool | `false` only in state `released`. |
| `state` | str | One of the states below. |
| `models` | list | The identifiers the keeper is in charge of: objects with `identifier` (str), `context` and `parallel` (int or null). Empty when there are none. |
| `reason` | str | One printable line of at most 200 characters. The only field a watchdog should print. |
| `hold_until` | number or null | The end of an IgorLM hold, when known (state `held`). |
| `window_until` | number or null | The end of the maintenance window open now. |
| `claimed_at` | number or null | When the current claiming period began (state `claiming`); null in every other state. |
| `verdict`, `rule`, `unit`, `tick` | str, str, str, number (or null) | The keeper's last check: its verdict, the rule that decided it, the conflicting unit it stood down for, and when. |
| `keeper_pid`, `keeper_started`, `keeper_start_ticks`, `first_by` | int, number, int, number (or null) | The keeper process and its start: pid, start time, start time as the system counts a process's start (clock ticks since boot on Linux; 100 ns units since 1601 on Windows), and when its first check is due. |
| `error`, `error_at` | str, number (or null) | The last failed check's text and time. |

The first nine fields (`schema` to `models`) are required. A watchdog must ignore fields it does
not know; later v1 writers may add more. The fields after `models` are always written, null or
empty where nothing applies.

### The states

| `state` | `in_charge` | When | The watchdog |
|---|---|---|---|
| `starting` | true | The daemon started; no check has run yet. | defers |
| `claiming` | true | A partner unit is active and the handshake is not live: no matching ack yet, or one that went stale, names another claim or says it is not deferring, or the keeper's last lease write failed. The keeper does not act. | defers, and writes the ack |
| `keeping` | true | The keeper acts when needed: the model is healthy, it loads or reloads, it backs off after a failure, or it stands down for a moment (API down, owner unit starting, GPU busy, a protected model at another context or parallel). | defers |
| `loading` | true | A keeper load or reload is running. | defers |
| `held` | true | An IgorLM hold: a bench session, `igorlmctl lmstudio hold`, a management job, a file from `external_hold_files`, or "Free until needed". | defers; alerts past `hold_until` + 5 min |
| `stopping` | true | A clean stop; a restart claims again before this lease expires. | defers until expiry |
| `released` | false | The keeper is off or not eligible, has no target, hit its hourly load cap, a non-partner conflicting unit is active, or a claim timed out. | takes over at this run |

The keeper judges a claiming period on its once-a-minute check. The first check that finds the
period `ack_ttl_s` or older writes `released`, so a claim with no ack lasts from `ack_ttl_s` to
one check interval (60 ± 6 s) longer; with the default 300 s a laptop run measured 358 s. The
keeper claims again with a new claim on the first check at least 15 minutes (900 s) after the
release, so the retry can also come up to one check late. No ack brings a released lease back: an
ack that names the released claim changes nothing, and only an ack naming the new claim counts.
A live handshake ends the claiming period. If the handshake is lost later, the lease goes back
to `claiming` with the same claim and a new period starts.

Where the lease is configured, IgorLM asks every unit in `conflicting_units` with a read-only
`systemctl is-active` (5 s each). A partner whose state cannot be read counts as active and not
deferring, whatever its ack says, so the keeper stands down. A non-partner whose state cannot be
read counts as not active, as without the lease.

### Timing

`expires_at = (when the next write is due) + 120 s + 60 s`. The 120 s bounds one check's reads
(about 73 s observed); the 60 s is slack. `expires_at − written_at` is never more than 1800 s.

| Write | `expires_at − written_at` |
|---|---|
| daemon start | first check due (at most 66 s) + 180 s: at most **246 s** |
| end of a check, or `released` | 66 s (the longest jittered wait) + 180 s: **246 s** |
| before a load or reload, and before its retry | 1326 s (the longest attempt) + 180 s: **1506 s** |
| clean stop | **300 s**, or the expiry already written if that is later (a stop during a load) |

A whole load with its retry can take up to 2346 s, more than the 1800 s limit, so each attempt
gets its own `loading` lease. If the daemon dies during a load, the watchdog takes over within
about 1506 + 60 s plus one watchdog interval.

In short: the keeper writes about every 60 s; a lease is valid for at most 246 s (1506 s during
a load, 300 s across a restart) plus the watchdog's 60 s grace; the watchdog runs on its own
interval (every 2 minutes, for example); an ack counts for `ack_ttl_s` (300 s by default).

### What the watchdog must do (W1-W7)

The watchdog's settings: the lease path and the uid that owns it, the ack path, `GRACE_S` = 60,
and its own run interval. It runs as root and must be able to read `/run/user`: no
`ProtectHome=yes` or `ProtectHome=tmpfs`, and no `InaccessiblePaths` covering it.
`ProtectHome=read-only` is fine.

**W1. Read the lease safely on every run.** `lstat` it: a regular file (not a symlink), owned by
the lease uid, at most 4096 bytes. Open it with `O_NOFOLLOW` and parse the JSON. Classify:

- `MISSING`: it does not exist (its directory included).
- `MALFORMED`: any other read error; not a JSON object; `schema` ≠ 1 or `kind` ≠
  `"igorlm-keeper-lease"`; a required field missing or of the wrong type;
  `expires_at − written_at` > 1800 (exactly 1800 is valid); or `written_at` > now + 60.
- `RELEASED`: `in_charge` is false.
- `STALE`: now > `expires_at` + `GRACE_S`.
- `FRESH`: anything else.

Never print the file's content beyond `reason`, cut to 200 characters.

**W2. Remember the last FRESH expiry.** If this run reads `MISSING` or `MALFORMED`, but a lease
read `FRESH` earlier and its `expires_at` + `GRACE_S` is still in the future, treat it as
`FRESH` for deferring (and alert on `MALFORMED`). A lease that vanishes or is damaged never
hands control back sooner than its own expiry. `RELEASED` is the only immediate hand-back.

**W3. Write the ack before deciding**, atomically (a temporary file in the same root-owned
directory, then rename), mode 0644, at most 4096 bytes:

```json
{"schema": 1, "kind": "igorlm-keeper-lease-ack", "written_at": 1764507655.0,
 "claim": "9f2c4e7a1b3d5f60", "seq": 418, "deferring": true,
 "lease_status": "FRESH", "reason": "", "unit": "model-watchdog.timer"}
```

- `claim` and `seq` echo the lease, or are null.
- `deferring` is true exactly when the class after W2 is `FRESH`.
- `reason` says why not, when `deferring` is false: `lease stale since HH:MM`,
  `released: <lease reason>`, `malformed: <what>`, `missing`.
- **If the ack cannot be written, do not defer in this run**, and alert.

IgorLM accepts an ack only when it is a regular file (not a symlink) owned by root or by
IgorLM's user, at most 4096 bytes, a JSON object with `schema` 1 and that `kind`, a numeric
`written_at` no more than 60 s ahead of IgorLM's clock, a boolean `deferring`, and a `claim`
that is a string or null. `seq`, `lease_status`, `reason` and `unit` are for people and logs.
The keeper acts beside an active partner only while its lease is in charge (not `released`),
its own last lease write succeeded, and the ack is at most `ack_ttl_s` old, names its current
claim, and says `deferring: true`.

**W4. While deferring:**

- Do not load, unload or reload any identifier in `models`.
- Do not restart the LM Studio service when the only reason is that a kept identifier is
  absent, or loaded at another context or parallel, while the LM Studio daemon runs in its unit
  and the REST API answers.
- Keep doing everything else: adopting stray LM Studio processes into the unit; API and process
  liveness, and the service's own repair when the API does not answer or no LM Studio daemon
  runs; identifiers not in `models` (an embedding model, for example); your own hold file; and
  the boot load in the service's start, which the lease never affects. When such a repair or
  the boot load brings a kept model back at the right context and parallel, the keeper accepts
  it, whoever loaded it.
- While `state` is `loading`, do not count a slow model load as unhealthy when the API answers.

**W5. While not deferring**, run your own logic unchanged. `MISSING`: stay silent (IgorLM is
not keeping). `RELEASED`: log the lease's `reason`. `STALE`: alert once per claim ("IgorLM's
keeper lease expired at HH:MM; reloads resumed"). `MALFORMED`: alert, rate-limited.

**W6. Alerts while deferring** (recommended): a kept identifier absent, or at another context
or parallel, for more than 10 minutes while `state` is `keeping` or `claiming` (alert with the
lease's `verdict` and `reason`); `state` `held` past `hold_until` + 5 minutes. While
`window_until` is in the future, absence is expected: no alert.

**W7. Versioning.** A breaking change raises `schema`. A watchdog that does not know the new
value reads `MALFORMED` and resumes its own logic, which is the safe direction. Each side reads
only the v1 fields it knows.

### Match kept models by identifier

A watchdog and IgorLM must match a kept model by its **identifier**, never by its model key.
Over LM Link a remote machine's instance can carry the same model key, and LM Studio's REST
model list does not mark it as remote. Matching by key would read another machine's instance as
the local one. IgorLM's keeper reads that REST list on a shared machine and matches by
identifier, then confirms with one `lms ps` just before it loads.

### Hand-loading tools

Run any tool that loads models by hand, outside the LM Studio service's own start, inside a
hold: the machine's own hold file (listed in `external_hold_files`) or
`igorlmctl lmstudio hold`. Otherwise the keeper can load into the same moment.

### The maintenance window and the lease

A window opened with `igorlmctl lmstudio window --for/--at/--reason/--close` (see
[Protected models and the maintenance window](#protected-models-and-the-maintenance-window))
shows in the lease as `window_until` while it is open; a window scheduled with `--at` shows from
its start. A window never makes the keeper unload a protected identifier. So a kept model at
another context or parallel stays as it is (state `keeping`) until someone repairs it by hand
inside a window, and W6's alert reports it meanwhile.

### Who acts when

| Situation | The watchdog sees | The watchdog does | The keeper does |
|---|---|---|---|
| No `[lmstudio.lease]` | `MISSING` | its own logic | stands down while the partner unit is active |
| A new claim, before the watchdog's next run | `FRESH` `starting` or `claiming` | (not run yet) | nothing |
| Handshake live | `FRESH` | defers kept identifiers; everything else as usual | acts |
| `igorlmctl restart` | `stopping`, then `starting` with a new claim | defers throughout | acts once the new claim is acked |
| Daemon killed or hung | `FRESH` until expiry, then `STALE` | takes over after expiry + 60 s | — |
| Keeper fault (hourly cap) | `RELEASED` | its own repair | stops loading; IgorLM shows the fault |
| An IgorLM hold or bench session | `FRESH` `held` | defers; alerts past `hold_until` + 5 min | stands down |
| The watchdog stops writing acks | `FRESH` | its own logic | stands down, releases at the first check after `ack_ttl_s`, claims again 15 min later |
| IgorLM cannot read a partner's unit state | `FRESH` `claiming` | defers | stands down: the partner counts as active and not deferring |
| An ack IgorLM cannot read | `FRESH` `claiming` | defers | releases after `ack_ttl_s`; the watchdog acts at its next run |
| The lease cannot be written | `MISSING` or `STALE` | its own logic | does not act beside the partner; doctor warns |

IgorLM shows the lease and ack state in doctor, on the Home tab and in the setup check (S18).

## On Windows

IgorLM runs on Windows too, and a shared LM Studio works there with one owner value:

```toml
[lmstudio]
owner = "external"          # another program starts LM Studio here
keeper = "auto"
external_hold_files = ['C:\ProgramData\model-watchdog\hold']
protected_identifiers = ["my-embed-model"]
```

With it the role is `shared`, and everything on this page that does not need a unit works as
it does on Linux: IgorLM never starts, quits or signals LM Studio, the model keeper keeps the
chat model loaded, holds and the maintenance window work, and protected models stay loaded.

What is different:

- **No unit names.** `"system:<unit>"` and `"user:<unit>"` name systemd units, and Windows has
  none. A table that names one (in `owner`, `conflicting_units` or `[lmstudio.lease]`) is
  refused like any invalid table: IgorLM treats LM Studio as owned by another program, keeps
  the keeper off, and doctor, `igorlmctl lmstudio role` and setup's S17 say which key to
  change. Write `owner = "external"` instead. So on Windows IgorLM cannot read an owner's
  state, never starts an owner, cannot stand down for another keeper (`conflicting_units`),
  and has no keeper lease: all four need a unit. If another program also keeps models loaded
  on a Windows machine, give it a hold file and list it in `external_hold_files`.
- **Detection.** Windows has no cgroups. IgorLM detects a foreign owner there when LM Studio's
  process runs in the session Windows keeps for services (session 0: Windows services, and
  scheduled tasks that run whether or not anyone is logged on) while IgorLM runs in yours. It
  then shows `detected external` and the role is `shared`. An LM Studio that another program
  starts inside your own desktop session cannot be told from one you started yourself, so
  there the table is the only way to say it.
- **Paths.** Absolute paths need a drive (`C:\...` or `C:/...`). In TOML, write a Windows
  path in single quotes, or double its backslashes.

The keeper lease code itself is the same on both systems, and a lease or ack file is read
with the same care on Windows (see the table), but with no unit to name as a partner the
`[lmstudio.lease]` table cannot be configured there yet.

| The lease files' rule | Linux | Windows |
|---|---|---|
| Never read through a link | `O_NOFOLLOW` | The path is opened as itself; a reparse point (symbolic link, junction) is refused. |
| A file that would block is refused | A FIFO opens at once and is not a regular file. | A pipe or a device opens at once and is not a regular file. |
| Whose file it may be | root or IgorLM's user | The Administrators group, SYSTEM, TrustedInstaller, or IgorLM's user. A file you create from an elevated prompt (or as an administrator with UAC off) belongs to the Administrators group, not to you: it passes too, so IgorLM reads its own lease whether or not it runs elevated. |
| At most 4096 bytes | yes | yes |
| Who may write the lease | `igorlm/` is 0755 inside the user's 0700 runtime directory; the file is 0644. | No mode bits, and IgorLM sets no access rule. The directory and the file get the access list of the directory above and their creator as owner: under your profile that is you, SYSTEM and administrators. |
| Default place | `$XDG_RUNTIME_DIR/igorlm/` (in memory: gone after a reboot) | `%USERPROFILE%\.local\state\igorlm\` (on disk: after a reboot the old lease is still there, expired) |

## A loopback address for a bridge-bound LM Studio

If LM Studio listens on a bridge address only, give IgorLM a loopback address with a small
proxy. A systemd user socket and `systemd-socket-proxyd` do this without root:

```ini
# ~/.config/systemd/user/lmstudio-loopback.socket
[Socket]
ListenStream=127.0.0.1:1234

[Install]
WantedBy=sockets.target
```

```ini
# ~/.config/systemd/user/lmstudio-loopback.service
[Service]
ExecStart=/usr/lib/systemd/systemd-socket-proxyd 172.17.0.1:1234
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now lmstudio-loopback.socket
loginctl enable-linger "$USER"     # keep it running after you log out
```

Then use `url = "http://127.0.0.1:1234"` for the engine. The path of `systemd-socket-proxyd`
differs between distributions; `command -v systemd-socket-proxyd` or
`ls /usr/lib/systemd/systemd-socket-proxyd` shows yours.
