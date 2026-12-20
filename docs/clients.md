# Registering IgorLM with an MCP client

IgorLM runs as **one persistent MCP server** (`igorlm.service`, a systemd user
service) reachable over **Streamable HTTP** at:

```
http://127.0.0.1:1236/mcp
```

The daemon starts and stops independently of any client — `./install.sh` and
`igorlmctl` manage the service; a client just connects to the always-running port. Any
MCP client that supports a remote server over Streamable HTTP (not only a stdio process it
spawns itself) can register this URL directly, and every session on the machine shares the
one daemon, its routing mode (or, once one is saved, its ordered model list), and its savings
ledger.

## Claude Code

`./install.sh` (step 9 of 11) registers this automatically, user scope, every project:

```bash
claude mcp add --transport http -s user igorlm http://127.0.0.1:1236/mcp
```

Verify with `claude mcp get igorlm`, or `igorlmctl status`, which reports whether
Claude Code is registered and to what URL.

**A Claude Code session reads its registered MCP servers once, at startup.** A session
already open when you run `install.sh` (or `igorlmctl register`) won't see IgorLM —
start a new session to pick it up. Re-register at any time with:

```bash
igorlmctl register
```

(this also removes any older stdio-transport registration first, so switching from a
per-session stdio setup to the shared daemon is clean). To remove the registration:

```bash
claude mcp remove igorlm -s user
```

(`igorlmctl uninstall` does this as part of a full uninstall.)

The five hooks (the Read gate, the Bash gate for the Bash and for the PowerShell tool, the
clew gate and the subagent briefing) and the doctrine
reach Claude Code either through `~/.claude/settings.json`
and `~/.claude/CLAUDE.md` (the default) or through the IgorLM Claude Code plugin
(`./install.sh --plugin`, `igorlmctl integration plugin`); see "Claude Code plugin" in the
README. The MCP registration above is the same either way: the plugin declares no MCP server,
so the tools keep their `mcp__igorlm__*` names.

## Kilo Code and other MCP clients

The installer registers Claude Code only. Any other client you register yourself, and the
hooks, the doctrine and the cost report, which are made for Claude Code, do not apply to it.
The daemon serves Streamable HTTP only: a client that supports only the older SSE transport
cannot use this URL.

Most MCP clients that support Streamable HTTP remote servers expose a JSON config
with an `mcpServers` map — add an entry pointing at the same URL, for example:

```json
{
  "mcpServers": {
    "igorlm": {
      "url": "http://127.0.0.1:1236/mcp"
    }
  }
}
```

The exact settings file, its location, and the field name for the transport type (some
clients need an explicit `"type": "streamableHttp"` or `"transport": "http"` alongside
`url`; others infer it) vary by client and version — check that client's own MCP-server
documentation, or its in-app "MCP Servers" / "Add remote server" UI if it has one.
Everything IgorLM returns is plain text, so a text-only client gets full value from
every tool, `describe_image` included — it hands back only the vision model's text
description, never image bytes.

## Clients that can only spawn a local stdio server

This project ships only the HTTP daemon (`igorlm.service`); no stdio launcher script
is provided. If a client can *only* spawn a local stdio process rather than register a
remote URL, it can still reach the same tools by running the server directly — stdio is
`igorlm/server.py`'s default transport, so no flag is needed:

```
command: <this-repo>/.venv/bin/python
args:    ["<this-repo>/igorlm/server.py"]
```

This spins up a separate process per session instead of using the one shared daemon, so
each session's process independently probes and manages the local LM Studio stack (chat
model, vision model) rather than sharing one daemon's view of it — and it bypasses the
systemd service entirely, so `igorlmctl status`/`restart`/`logs` won't see it. Prefer
registering the HTTP URL above whenever the client supports it.

## Verifying registration

`igorlmctl status` reports the daemon's port, whether it's `UP`, and whether Claude
Code specifically is registered. For any other client, use that client's own tool-listing
or MCP-status view — once connected, IgorLM exposes the tools listed in the README's
tool table.

## OpenAI-compatible clients of the balancer

The balancer behind IgorLM (`igorlm-balancer.service`, `http://127.0.0.1:1235/v1`) is
itself an OpenAI-compatible endpoint: any chat client (Kilo Code included) can use it
directly, choosing a policy id such as `balanced` or `balanced-fast` as its model id (see
`igorlm/balancer.py` and `GET /v1/models`). Those clients share the engines and the
admission control with IgorLM.

Once a model list is saved in Settings (README, "Settings: the ordered model list"), the
balancer also serves `ordered` and `ordered-fast`, the list in rank order with its spread,
and the legacy unpinned ids (`balanced`, `balanced-remote`, `balanced-rr` and their `-fast`
twins) become aliases of them, so a client configured with `balanced` follows the list
without a change. A pinned id (`local`, `remote`, and `engine-<name>` once the list holds
three or more entries, each with its `-fast` twin) exists only for an entry the list
enables; a pin to a disabled entry is refused with a 400 that names
Settings. `igorlmctl models reset` restores the legacy ids' own meanings.

When `[engine.remote]` declares an assistant prefill (`docs/remote-engine.md`), every
`*-fast` id can be served by the remote engine too: least-busy routing sends a fast
request there when local is at its limit, and the balancer appends the remote's empty
think block to the forwarded messages. Two things follow for a client:

- A request whose last message is already `assistant` (a client continuing its own
  partial answer) is never sent to a prefill engine — appending a second assistant turn
  would change what it asks. It waits for local instead, and pinned to the remote
  (`remote-fast`) it is refused at once with a 400 that says why.
- Every response to an admitted request says who served it: `X-Balancer-Backend` (the
  engine's name, `local` or `remote` until a list is saved), `X-Balancer-Rank` (its index
  among the enabled entries that can serve the request) and `X-Balancer-Suppression`
  (`reasoning-effort`, `assistant-prefill`, or `none` for a reasoning policy). A refusal
  before admission (400, 413, 503) carries none of them.
