"""A clew-trace install as real files, for the suites that read clew's version
(bug_bench_unverified_citations, CLEW_TESTED and D2).

Not a stand-in: the production reader (clew_state.clew_version) reads these files exactly as
it reads a pipx install. The script's shebang names `<venv>/bin/python`, which is never
created, so nothing here is ever run. Stdlib and igorlm.hostos only; imported by stdlib and
venv suites alike.

installed_clew() is the Linux shape (a `#!` script in <venv>/bin). installed_clew_launcher()
is the Windows shape: <venv>\\Scripts\\clew-mcp.exe, a console-script launcher laid out as
pip writes one, with the dist-info under Lib\\site-packages. Both are plain files, read the
same on either system. installed_clew_here() is the shape of the system the suite runs on:
the one whose clew-mcp that system takes for a program (hosttools.is_program), for a test
in which the daemon must also DETECT the clew it reads the version of.
"""
import io
import os
import zipfile

from igorlm.hostos import WINDOWS      # the repo root is on sys.path of every suite

SITE = "lib/python3.12/site-packages"


def installed_clew(parent, version, layout=SITE):
    """A pipx-style clew-trace install of `version` under `parent`: <venv>/bin/clew-mcp
    whose shebang names <venv>/bin/python, and the dist-info of `version` under `layout`
    (None: no dist-info at all). Returns the clew-mcp path."""
    venv = os.path.join(parent, f"clew-{version}")
    os.makedirs(os.path.join(venv, "bin"), exist_ok=True)
    exe = os.path.join(venv, "bin", "clew-mcp")
    with open(exe, "w") as f:
        f.write(f"#!{venv}/bin/python\nimport sys\n")
    os.chmod(exe, 0o755)
    if version is not None:
        info = os.path.join(venv, *layout.split("/"), f"clew_trace-{version}.dist-info")
        os.makedirs(info)
        with open(os.path.join(info, "METADATA"), "w") as f:
            f.write(f"Metadata-Version: 2.1\nName: clew-trace\nVersion: {version}\n\nbody\n")
    return exe


def installed_clew_here(parent, version):
    """A clew-trace install of `version` under `parent` in the shape this system has one
    (installed_clew on Linux, installed_clew_launcher on Windows). Returns the clew-mcp
    path: a file this system takes for a program, though it is never started."""
    return (installed_clew_launcher if WINDOWS else installed_clew)(parent, version)


def installed_clew_launcher(parent, version):
    """A Windows clew-trace install of `version` under `parent`, as files:
    <venv>/Scripts/clew-mcp.exe laid out as pip (distlib) writes a console-script launcher:
    the launcher program, then the line `#!<venv>/Scripts/python.exe` (quoted when the
    path holds a space, ended CRLF), then a zip archive holding `__main__.py`; and the
    dist-info under Lib/site-packages. The launcher program itself is a placeholder (`MZ`
    and padding): the file is read, never started. Returns the clew-mcp.exe path."""
    venv = os.path.join(parent, f"clew-{version}")
    scripts = os.path.join(venv, "Scripts")
    os.makedirs(scripts, exist_ok=True)
    python = os.path.join(scripts, "python.exe")
    line = f'"{python}"' if " " in python else python
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("__main__.py", "import sys\n")
    exe = os.path.join(scripts, "clew-mcp.exe")
    with open(exe, "wb") as f:
        f.write(b"MZ" + b"\0" * 4096 + b"#!" + line.encode("utf-8") + b"\r\n"
                + archive.getvalue())
    info = os.path.join(venv, "Lib", "site-packages", f"clew_trace-{version}.dist-info")
    os.makedirs(info)
    with open(os.path.join(info, "METADATA"), "w", encoding="utf-8") as f:
        f.write(f"Metadata-Version: 2.1\nName: clew-trace\nVersion: {version}\n\nbody\n")
    return exe
