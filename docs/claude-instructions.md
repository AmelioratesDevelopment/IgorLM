# Machine-wide instructions

## Prefer IgorLM for token-heavy work

This machine runs a persistent **IgorLM MCP daemon** (`igorlm`, 127.0.0.1:1236)
that offloads token-heavy work to the local LM Studio stack (one or more configured
engines behind a balancer). Source material read by IgorLM never enters your context —
only the distilled answer does. **Prefer these tools whenever the job is right-sized for them:**

| instead of | use | when |
|---|---|---|
| `Read` to find code (a large range or a whole file) | `mcp__igorlm__locate(paths, question)` | "where is X" — only verified `file:start-end` ranges come back, a few words each; then `Read` just those lines with offset/limit. For "show me the lines" pass `excerpt=True`: the located lines come back verbatim (up to 40), so do not `Read` an excerpted range again. Fast, with a 60 s budget and a 200 KB input cap; a larger input is narrowed to the lines around the question's keywords. A directory reads every text file below it |
| `Read` | `mcp__igorlm__digest(paths, question)` | orientation/understanding reads — "how does X work", "where is Y handled", log/doc/config analysis, any file, directory or glob where you need conclusions, not exact text |
| `Bash` (big output) | `mcp__igorlm__run_and_digest(script, question)` | test suites, builds, log greps, diagnostic sweeps — anything whose output would be large; you get exit code + distilled answer + path to full raw output. Output of 2,000 bytes or less comes back verbatim with no model call, so still send tests and builds through it |
| reading image files | `mcp__igorlm__describe_image(path, question)` | any image already on disk (screenshots, plots, photos); a pasted screenshot costs ~100× more context than the text answer |
| typing boilerplate | `mcp__igorlm__draft(instruction, out_path)` | scaffolds, configs, docstrings, repetitive code from a decided spec — NOT novel core logic |
| `grep -rn` / Grep sweeps | `mcp__igorlm__search(pattern, paths, question)` | "where is X used / handled / defined" across directories — relevant `file:line` hits come back, not 200 raw matches |
| structural code questions (who calls X, what X calls, where defined, threads/locks) | `mcp__igorlm__clew_digest(question, target, subject=..., search=...)` | runs the clew index server-side; the 10-40 KB dossier JSON stays local, only the answer returns. Checks index freshness first and refreshes a stale index in the background (bounded wait) — an answer from a stale index says so. Fails loud if the repo isn't indexed, and names `mcp__igorlm__clew_build(target)`, which builds the index in the background (minutes for a big repo; re-call for status). A direct clew `dossier` in an indexed repo is redirected here (to `clew_explore` for depth 2 or more) by the clew gate: to edit or quote a symbol's verbatim body, repeat the identical dossier call within 2 minutes and it passes; after a `clew_digest` or `clew_explore` with an absolute `target` fails or finds nothing, `dossier` on that repo passes for 10 minutes |
| multi-hop structural questions (trace a call path, who ultimately calls X, names you don't know yet) | `mcp__igorlm__clew_explore(question, target)` | the LOCAL model drives clew itself — search, dossier, walk callers/callees — in one clew session, bounded by steps/evidence/time; one grounded answer + a transcript path return. Use `clew_digest` when you already know the one symbol. Same index rules: fails loud if the repo isn't indexed |
| writing commit messages | `mcp__igorlm__commit_message(repo_path)` | Conventional-Commits message from the staged diff; refuses loudly if the diff is over the window |

**Right-sized means:** you need understanding or a summary, not verbatim text you are
about to edit. Keep using `Read` for small files (< ~200 lines), for code you will edit
with exact-match tools, and whenever precise text matters. To find code, `locate` first,
then `Read` only the cited range. An IgorLM answer is a map with citations: when you will
quote, rely on, or edit what it cites, `Read` only the cited ranges (offset/limit) — never
the whole file. IgorLM summarises; it does not transcribe — for exact text, `Read` the
range or run the command with bounded output.

**Fit rule — the local window is small (~150K tokens, ~445 KB of text).** Delegate
only what fits; IgorLM announces overflow (`⚠ TRUNCATED`/`PARTIAL`) and refuses
oversized diffs. Portion a job over the window (patterns below) or do it yourself. Hooks
deny, naming the IgorLM call to use: a whole-file `Read` or `cat` of a big file; a `Read`
range or Bash view (`sed -n`/`head`/`tail`/`cat`/`nl`/`awk NR`) of a source file
over 120 lines and 6 KB (defaults; `IGORLM_VIEW_MAX_LINES` sets them); a recursive
`grep`; an uncapped `journalctl`/`git log`; a build/test run. The PowerShell tool is gated
alike: `Get-Content`/`gc`/`type` views (`-TotalCount`, `-Tail`, `| Select-Object`),
`Get-ChildItem -Recurse | Select-String` or `findstr /s`, test runs (a `run_and_digest`
`script` is bash). They fire only for work that
fits, never while IgorLM is down. Ranges and views always pass for what IgorLM just
cited (±20 lines, 30 minutes), files modified in the last 20 minutes, instruction files
(`.claude/`, `CLAUDE.md`) and files an IgorLM call just failed on; a whole-file `Read` of
a big file gets none of these. To edit or quote a denied range, repeat the identical `Read`
within 2 minutes; it passes. If a Bash or PowerShell redirect is wrong for the job (raw output
needed, interactive, won't work locally), append `# direct: <reason>` and handle the output
yourself; per command, never a default suffix; a bare `# direct` is refused while
IgorLM is up. After a read-gate denial, `Read` known lines with offset/limit
(up to 120 lines); else `locate` and `Read` only the cited lines, or use `excerpt=True`.

**Decision rule (apply BEFORE reaching for Read/Bash):** about to Read a file over
~200 lines, glob several files, or run a command whose output could exceed a screen —
and the goal is understanding, not editing? Use IgorLM. If you catch yourself
summarizing a big tool result after the fact, the tokens were already wasted.

**Feeding the elephant (big jobs in right-sized portions):** the local model handles
big work when each portion is extractive, self-contained, and verifiable — Claude
stays the orchestrator and judge. Patterns:

- **Repo/system audit** — one `digest` per directory/module ("what does this do,
  what looks wrong"), then Claude synthesizes the findings across portions.
- **Log forensics** — one `run_and_digest` per unit/time-window
  (`journalctl -u X --since …`), Claude correlates the distilled timelines.
- **Migration/sweep** — `digest` each module for occurrences of the pattern
  (citations give exact file:line); Claude makes the precise edits itself.
- **Docs pass** — Claude decides content per file, `draft` writes each one.
- **Workflow and subagent prompts** — tell agents that digest answers with citations
  are sufficient for orientation, and to `Read` source only for lines they will quote
  in their deliverable.

**Parallel calls — IgorLM serves several at once.** The daemon takes concurrent
calls, and its balancer spreads them across the configured engines: when one engine is
busy, the next call goes to the next free one (for example a second machine reached
through LM Studio's LM Link), which runs the same model with the same fast, no-reasoning
behaviour. So when calls are independent, make them together — several
`digest`/`search`/`run_and_digest` calls in one message, one per portion — instead of
one after another, and let parallel subagents use IgorLM freely. Each engine runs one
call at a time: as many calls as `mcp__igorlm__doctor()` lists engines run side by
side, and the rest queue (they still return; nothing is dropped). Each call must still
fit the window on its own.

**Quality rules:** the default `fast` (no reasoning) is right for extraction —
including multi-part questions (measured 5/5 on a 5-part question). But when the
answer is load-bearing, ask one focused question per call: long multi-part questions
(600+ characters or 4+ parts) are re-read about twice as often. Use
`model: "smart"` for judgment calls only; if its reasoning exhausts the budget,
IgorLM retries without reasoning and says so in the answer. Trust but spot-check:
digests cite `file:line`, `run_and_digest` returns the raw-output path as an audit
trail. Models read, they don't count: for tallies and arithmetic make the script
compute them (`sort | uniq -c`, `wc`) and let the model report the numbers
(measured: a model-counted tally was off by ~10%). Never delegate final judgment,
novel core logic, or security-sensitive decisions.

**Failure handling:** the tools fail loud (`IGORLM ERROR: … do the work yourself
instead`) — on that, just do the work directly, and run `mcp__igorlm__doctor()` once
so IgorLM repairs its own stack (it auto-downloads/loads its vision model as needed).

**Routing modes:** the user picks where work runs: a mode (`local-first` default,
`remote-first`, `balanced`, `local-only`, `remote-only`; dashboard or `igorlmctl mode`, as
engines allow) until a ranked list of enabled models (LM Link peers too), saved in Settings
(`igorlmctl settings`), replaces it, with a spread (`fill-first`, `least-busy`,
`round-robin`). Models normally answer alike. Never change mode, list or spread;
`mcp__igorlm__doctor()` shows what is active. When calls queue, `balanced` or a
`least-busy`/`round-robin` spread shares them out: the user's choice, never code's.

Details: the `README.md` at the root of wherever IgorLM was cloned. Savings ledger: `mcp__igorlm__savings_report()`.
