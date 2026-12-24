"""What a gate can know about the Claude Code it runs under: whether IgorLM's MCP server is
registered with it.

  has_server(port)   False only when Claude Code's own file can be read and names no MCP
                     server at this machine's daemon port; True otherwise

Why a gate asks. A gate denies a tool call and tells Claude to call an `mcp__igorlm__*` tool
instead. That is only help when the session has those tools, which it has when the IgorLM
server is registered with Claude Code (the installer's step 9: `claude mcp add`). The hooks
and the registration are separate steps, and one can be there without the other: Claude Code
installed as an editor extension only has no `claude` command for the installer to run, so
the hooks are installed and the server is the user's to add through `/mcp`; and a user can
remove the server at any time. Measured 2026-12-21 on such a Windows machine, in a real
session after a real install: every large read and recursive search was denied with advice to
call a tool the session did not have. An unregistered server is, for the session, the same as
a daemon that is down, so a gate lets the call through (fail open, as for every other reason
a gate cannot help).

How it is read. Claude Code keeps the servers it knows in `.claude.json` in the user's home
(in $CLAUDE_CONFIG_DIR when that is set): user scope at the top, project and local scope under
each project. The file is Claude Code's own and is only read here, as bytes, for the text of
the server's address at this machine (`:<port>/mcp`): a hook must stay fast, the file is
hundreds of kilobytes, and searching it costs a fraction of a millisecond where parsing it
would cost tens. The answer errs towards "registered": a file that is missing or cannot be
read (a fresh home, a test's throwaway home), a server registered some other way (a project's
`.mcp.json`, checked in the hook's working directory; a managed configuration, which
IGORLM_GATES_REGISTERED=1 declares) and the address appearing anywhere in the file all read
as registered, and the gates then do what they always did.

Stdlib only, and importing it loads nothing but `os`: every hook imports it.
"""
import os

FILE = ".claude.json"
PROJECT_FILE = ".mcp.json"
CONFIG_DIR_ENV = "CLAUDE_CONFIG_DIR"
DECLARED_ENV = "IGORLM_GATES_REGISTERED"      # "1": registered in a way this cannot read
MAX_BYTES = 64 * 1024 * 1024                  # more than Claude Code ever writes there


def _mentions(path, needle):
    """Whether the file holds `needle`; None when it is not there or cannot be read."""
    try:
        with open(path, "rb") as f:
            return needle in f.read(MAX_BYTES)
    except OSError:
        return None


def has_server(port, env=None, cwd=None):
    """Whether Claude Code has an MCP server at this machine's `port` (module docstring):
    False only when its file is readable and holds no `:<port>/mcp`."""
    env = os.environ if env is None else env
    if env.get(DECLARED_ENV) == "1":
        return True
    needle = f":{int(port)}/mcp".encode()
    folder = env.get(CONFIG_DIR_ENV) or os.path.expanduser("~")
    found = _mentions(os.path.join(folder, FILE), needle)
    if found is None or found:
        return True
    return bool(_mentions(os.path.join(cwd or os.getcwd(), PROJECT_FILE), needle))
