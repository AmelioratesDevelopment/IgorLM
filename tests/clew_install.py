"""A clew-trace install as real files, for the suites that read clew's version
(bug_bench_unverified_citations, CLEW_TESTED and D2).

Not a stand-in: the production reader (clew_state.clew_version) reads these files exactly as
it reads a pipx install. The script's shebang names `<venv>/bin/python`, which is never
created, so nothing here is ever run. Stdlib only; imported by stdlib and venv suites alike.
"""
import os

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
