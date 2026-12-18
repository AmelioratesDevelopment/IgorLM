# IgorLM plugin for Claude Code

IgorLM, created by Blake Azuela. This plugin connects Claude Code to the IgorLM daemon
installed on this machine: the Read, Bash and clew gate hooks, the SubagentStart briefing,
and the IgorLM doctrine injected at session start. It carries no gate code of its own. Its
launcher finds your IgorLM checkout through `~/.local/state/igorlm/install.json` and runs
that checkout's gates, so the plugin and the daemon never disagree. It needs the daemon:
clone IgorLM to a stable path (never under `~/.claude/plugins/`) and run
`./install.sh --plugin` there. Linux only for now. See the IgorLM README, "Install with
the Claude Code plugin", and `LICENSE` (MIT).
