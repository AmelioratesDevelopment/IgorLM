## IgorLM on this machine (subagent briefing)

IgorLM is an MCP server that does token-heavy reading on a local LLM. The source stays
out of your context; only a distilled answer with `file:line` citations comes back. Its
tools are deferred: load one with ToolSearch (`select:mcp__igorlm__locate`) before the
first call. Use them for orientation, sweeps, logs and build or test output:

- `mcp__igorlm__locate(paths, question)`: WHERE something is. Only verified
  `file:start-end` ranges come back, a few words each; then Read just those lines. Add
  `excerpt=True` to get their text too, and do not Read an excerpted range again.
- `mcp__igorlm__digest(paths, question)`: how X works across files, globs, docs,
  configs or logs, when you need conclusions rather than exact text.
- `mcp__igorlm__search(pattern, paths, question)`: where X is used or defined across
  directories. Use it, never a recursive grep.
- `mcp__igorlm__run_and_digest(script, question)`: test suites, builds and log greps.
  You get the exit code, the verdict and the path to the full raw output.
- `mcp__igorlm__clew_digest(question, target, subject=...)`: who calls X, what X calls
  and where X is defined, in a clew-indexed repo.
- `mcp__igorlm__clew_explore(question, target)`: multi-hop structure, such as tracing a
  call path or finding names you do not know yet.
- `mcp__igorlm__describe_image(path, question)`: any image already on disk.

Rules:

1. Code you will edit, or quote verbatim in your deliverable, you Read directly. IgorLM
   summarises; it does not transcribe. Small files (under about 200 lines) are fine to Read.
2. To find code, locate first, then Read only the cited ranges (offset/limit). A digest
   answer with its evidence block is enough for orientation.
3. Hooks may deny a big Read or line range, a recursive grep, a test run or a clew dossier
   and name the IgorLM call to make instead. Need that exact text anyway? Repeat the same
   call. In Bash or PowerShell (gated alike), append `# direct: <reason>`;
   a bare `# direct` is refused.
4. On `IGORLM ERROR`, do the work yourself.
5. IgorLM serves several calls at once across its engines: make independent calls
   together in one message, not one after another.
