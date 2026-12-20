#!/usr/bin/env python3
"""powershell_gate.py — the shell gate as the PreToolUse hook on Claude Code's PowerShell tool.

WHY THIS FILE EXISTS. On Windows, Claude Code offers a PowerShell tool (tool name
`PowerShell`; on by default there, opt-in on Linux and macOS with
CLAUDE_CODE_USE_POWERSHELL_TOOL=1 and `pwsh`), and where it is offered shell commands go
through it. A hook that matches only `Bash` never fires for those calls: `Get-Content big.py`,
a `Get-ChildItem -Recurse | Select-String` sweep or a test run passed ungated, and IgorLM's
redirect did not happen.

There is no gate in this file. The rules, the escape hatches and the messages are
bash_gate.py's, and what a PowerShell command line holds is read by pwsh_grammar.py; this
script only starts that one gate for the PowerShell tool. It is a script of its own, and not
a wider matcher on the Bash hook, because a hook is identified by what it starts
(igorlm/claude_config.py): a new row with its own command is added by the installer's
existing "ensure" step on a machine that registered the Bash gate before this row existed,
with no entry of ours rewritten and none left stale, and `igorlmctl uninstall` removes it by
the same rule. (The hook table is also read as `event|matcher|command|...` lines by the bash
callers, so a matcher cannot hold a `|`.)

Fail-open like every gate: without the package (this file copied alone), on any error, and
while IgorLM is down, the command runs. Exit 0 always.
"""
import os
import sys

# The package is imported with the repo root appended to sys.path, after the stdlib.
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
try:
    from igorlm.gates import bash_gate
except Exception:
    bash_gate = None


def main():
    """Run the shell gate for one hook input; the input's own tool_name picks the parser,
    and PowerShell's is the one used when it names none."""
    if bash_gate is not None:
        bash_gate.main(bash_gate.POWERSHELL)


if __name__ == "__main__":
    main()
