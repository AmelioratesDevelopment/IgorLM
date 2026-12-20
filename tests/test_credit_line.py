#!/usr/bin/env python3
"""feature_claude_code_plugin decision D-8: the author credit in every status display.

"IgorLM, created by Blake Azuela" is shown in the about, settings and status displays. It
is a voluntary credit (the licence is plain MIT); this suite keeps it where it is shown. The
Settings page carried it first (settings_page.html's footer); D-8 adds one line each to
`igorlmctl status` and `igorlmctl doctor` (that command is `server.py --doctor`, so the
line lives in server.doctor()).

How each surface is checked, without touching the live stack:
  * status: the REAL bin/igorlmctl, copied into a temp checkout and run with a temp HOME and
    a PATH of harmless tools only (no systemctl, claude, curl, ss, git or python3), so none of
    its probes can reach the user's units, LM Studio, the balancer or the daemon.
  * doctor: server.py's syntax tree. Running doctor() probes LM Studio and the balancer, and
    the stand-ins that would avoid that are not approved for this change, so the test pins the
    shape instead: doctor() has one return, and the credit is appended just before it, after
    every other line (the head lines other suites pin by index stay where they are).
  * one definition site (plugin plan P-0c): the credit text appears in exactly one source
    file, igorlm/credit.py. Python surfaces import it, the Settings templates carry a
    {{CREDIT}} marker that settings_page fills from it, and `igorlmctl status` reads it
    out of credit.py. The rendered page is pinned by test_settings_tabs (venv).

MOCKING (RULE 5): none.

Run: python3 tests/test_credit_line.py
"""
import ast
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CREDIT_TEXT = "IgorLM, created by Blake Azuela"       # the author credit, verbatim
CTL = os.path.join(ROOT, "bin", "igorlmctl")
SERVER = os.path.join(ROOT, "igorlm", "server.py")
CREDIT_PY = os.path.join(ROOT, "igorlm", "credit.py")
SETTINGS_PAGE = os.path.join(ROOT, "igorlm", "settings_page.html")
ABOUT_PANEL = os.path.join(ROOT, "igorlm", "settings_panels", "about.html")
README = os.path.join(ROOT, "README.md")
CREDIT_MARKER = "{{CREDIT}}"
# The shipped surfaces that could carry a copy of the credit: the package (code and
# templates), the CLI, the shell libraries and the installer. Documentation (README, docs/)
# carries the credit on purpose and is not a definition site.
SOURCE_DIRS = ("igorlm", "bin", "lib")
SOURCE_FILES = ("install.sh", "install.cmd")
# What igorlmctl's preamble and do_status need to run at all; nothing here can reach a
# service. Every probe do_status makes (systemctl, claude, ss, curl, python3, git) is absent.
HARMLESS_TOOLS = ("dirname", "readlink", "mktemp", "rm", "cat", "tr", "head", "grep")


def parse(path):
    with open(path, encoding="utf-8") as f:
        return ast.parse(f.read(), filename=path)


def function(tree, name):
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(found) == 1, f"want one def {name}, found {len(found)}"
    return found[0]


def names_credit(node):
    """True when `node` reads the shared CREDIT constant (as CREDIT or credit.CREDIT)."""
    return any((isinstance(n, ast.Name) and n.id == "CREDIT")
               or (isinstance(n, ast.Attribute) and n.attr == "CREDIT") for n in ast.walk(node))


def imports_credit(tree):
    """True when the module imports the constant from igorlm.credit."""
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "igorlm.credit":
            return any(a.name == "CREDIT" for a in n.names)
        if isinstance(n, ast.ImportFrom) and n.module == "igorlm":
            if any(a.name == "credit" for a in n.names):
                return True
    return False


def read(path):
    """The file's text; undecodable bytes (a stray binary in the tree) become U+FFFD."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def source_files():
    """Every text file under SOURCE_DIRS plus SOURCE_FILES (caches and binaries skipped)."""
    for name in SOURCE_FILES:
        yield os.path.join(ROOT, name)
    for top in SOURCE_DIRS:
        for folder, dirs, files in os.walk(os.path.join(ROOT, top)):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in files:
                if not name.endswith((".pyc", ".png", ".svg", ".ico")):
                    yield os.path.join(folder, name)


def run_status(tmp, with_credit=True):
    """`igorlmctl status` from a temp copy of the real script (and, unless `with_credit` is
    False, of igorlm/credit.py, which status reads), isolated as the docstring says."""
    work = os.path.join(tmp, "work")
    os.makedirs(os.path.join(work, "bin"))
    shutil.copy2(CTL, os.path.join(work, "bin", "igorlmctl"))
    if with_credit:
        os.makedirs(os.path.join(work, "igorlm"))
        shutil.copy2(CREDIT_PY, os.path.join(work, "igorlm", "credit.py"))
    tools = os.path.join(tmp, "bin")
    os.makedirs(tools)
    for tool in HARMLESS_TOOLS:
        found = shutil.which(tool)
        assert found, f"{tool} is not installed"
        os.symlink(found, os.path.join(tools, tool))
    home = os.path.join(tmp, "home")
    os.makedirs(home)
    r = subprocess.run([os.path.join(work, "bin", "igorlmctl"), "status"], cwd=work,
                       env={"PATH": tools, "HOME": home, "IGORLM_SKIP_SERVICES": "1"},
                       capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout, r.stderr


def d8_the_credit_constant_is_the_credit_text():
    """D-8: one shared constant holds the credit's exact wording (the README quotes it)."""
    from igorlm.credit import CREDIT
    assert CREDIT == CREDIT_TEXT, CREDIT
    assert CREDIT_TEXT in read(README), "the constant must be the README's credit wording"


def p0c_the_credit_text_has_one_definition_site():
    """P-0c: across the shipped sources the credit text appears in igorlm/credit.py only,
    once, and no other module binds a top-level CREDIT of its own."""
    holders = sorted(os.path.relpath(p, ROOT) for p in source_files()
                     if CREDIT_TEXT in read(p))
    assert holders == [os.path.join("igorlm", "credit.py")], \
        f"the credit text must live only in igorlm/credit.py, found in {holders}"
    assert read(CREDIT_PY).count(CREDIT_TEXT) == 1, "credit.py states the text once"
    rebinders = []
    for path in source_files():
        if not path.endswith(".py") or path == CREDIT_PY:
            continue
        for node in parse(path).body:
            targets = node.targets if isinstance(node, ast.Assign) else (
                [node.target] if isinstance(node, ast.AnnAssign) else [])
            if any(isinstance(t, ast.Name) and t.id == "CREDIT" for t in targets):
                rebinders.append(os.path.relpath(path, ROOT))
    assert not rebinders, f"modules that define their own CREDIT: {rebinders}"


def p0c_catalog_panel_and_settings_page_take_the_credit_from_credit_py():
    """P-0c: catalog_panel (the About API's `credit`) imports the shared constant, and the
    Settings page's footer and About panel carry the {{CREDIT}} marker that settings_page,
    which imports the constant, replaces when it assembles the page."""
    for module in ("catalog_panel", "settings_page"):
        tree = parse(os.path.join(ROOT, "igorlm", f"{module}.py"))
        assert imports_credit(tree), f"{module}.py must import CREDIT from igorlm.credit"
    page = read(os.path.join(ROOT, "igorlm", "settings_page.py"))
    assert f'"{CREDIT_MARKER}"' in page, "settings_page must replace the {{CREDIT}} marker"
    assert f"<footer>{CREDIT_MARKER}</footer>" in read(SETTINGS_PAGE), "the footer credit"
    assert f"<strong>{CREDIT_MARKER}</strong>" in read(ABOUT_PANEL), "the About panel credit"


def d8_status_ends_with_the_credit_line():
    """D-8: `igorlmctl status` prints the credit once, as its last line, after every
    existing line (the header first, the checkout line just before the credit)."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, err = run_status(tmp)
    lines = out.splitlines()
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert lines and lines[0].startswith("── IgorLM"), out
    assert out.count(CREDIT_TEXT) == 1, f"want the credit exactly once:\n{out}"
    assert lines[-1] == "  " + CREDIT_TEXT, f"the credit must be the last line:\n{out}"
    assert lines[-2].startswith("  checkout  : "), f"the checkout line stays just before it:\n{out}"


def p0c_status_without_credit_py_says_so():
    """P-0c edge case: a checkout missing igorlm/credit.py still gets a full status (exit
    0, the checkout line intact) and a last line naming the missing file, not a blank."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, err = run_status(tmp, with_credit=False)
    lines = out.splitlines()
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert lines[-2].startswith("  checkout  : "), out
    assert lines[-1] == "  credit    : unreadable (igorlm/credit.py)", out


def d8_doctor_ends_with_the_credit_line():
    """D-8: server.doctor() returns one report whose last line is the credit. It has a single
    return, the statement right before it appends CREDIT to the report lines, and the return
    joins those same lines; server.py takes CREDIT from igorlm.credit."""
    tree = parse(SERVER)
    assert imports_credit(tree), "server.py must import CREDIT from igorlm.credit"
    doctor = function(tree, "doctor")
    returns = [n for n in ast.walk(doctor) if isinstance(n, ast.Return)]
    assert len(returns) == 1, f"doctor() must have one return, found {len(returns)}"
    final, before = doctor.body[-1], doctor.body[-2]
    assert final is returns[0], "the single return must be doctor()'s last statement"
    assert ast.unparse(final.value) == "'\\n'.join(lines)", ast.unparse(final)
    call = before.value if isinstance(before, ast.Expr) else None
    assert isinstance(call, ast.Call) and ast.unparse(call.func) == "lines.append", \
        f"the statement before the return must append the credit: {ast.unparse(before)}"
    assert len(call.args) == 1 and names_credit(call.args[0]), ast.unparse(call)


TESTS = [d8_the_credit_constant_is_the_credit_text, d8_status_ends_with_the_credit_line,
         d8_doctor_ends_with_the_credit_line,
         p0c_the_credit_text_has_one_definition_site,
         p0c_catalog_panel_and_settings_page_take_the_credit_from_credit_py,
         p0c_status_without_credit_py_says_so]

if __name__ == "__main__":
    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
