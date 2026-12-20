# Contributing

Thanks for helping. Bug reports, fixes and small features are all welcome.

## Reporting a bug

Open an issue with what you ran, what you expected and what happened instead. Two commands
collect most of what is needed; check their output for anything private before you paste it:

```bash
igorlmctl doctor          # IgorLM's own requirements, and what it repaired
igorlmctl setup --summary # the LM Studio checks that want attention
```

A security problem is not an issue: report it privately as [SECURITY.md](SECURITY.md) says.

## Making a change

1. Fork the repository on GitHub and clone your fork. IgorLM runs on Linux (Ubuntu, or another
   Linux with systemd) and on Windows 11 (with Git for Windows); either is fine to develop on.
   Python 3.11 or newer.
2. Build a venv for the test suites that import the daemon:

   ```bash
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt        # Linux
   ```

   ```powershell
   python -m venv .venv; .venv\Scripts\pip install -r requirements.txt       # Windows
   ```

3. Write the test first. Suites are plain Python files, `tests/test_*.py`, each with a `TESTS`
   list of functions; `tests/run_all.py` collects them. A test runs against real code: a test
   double (a fake server, a stub, a monkeypatched function) needs a good reason, stated in the
   test's docstring.
4. Make the change, then run everything:

   ```bash
   ./run-tests.sh                   # Windows: run-tests.cmd
   python3 tools/release/scrub.py   # 0 findings: no home paths, private addresses or secrets
   ```

   On a machine where IgorLM is installed, run them with a throwaway home, so that nothing
   can reach your real `~/.config/igorlm` or `~/.claude`: `HOME=$(mktemp -d) ./run-tests.sh`
   (on Windows, set `USERPROFILE` and `HOME` to an empty folder in that terminal first).
5. One code base serves both systems. A feature or a fix is written once and must work on
   Linux and on Windows: the pull request's checks run every suite on Ubuntu and on Windows,
   on Python 3.11 and 3.13. What differs between the systems (services, processes, paths,
   how a program is started) lives in `igorlm/hostos/`: a module outside it does not grow a
   Windows branch of its own. `tests/windows_pending.txt` lists the suites that do not pass on
   Windows yet: a suite on it is not run there, and one that starts to pass must come off it.
6. Keep the gate-side modules (the hooks Claude Code runs, listed in `tests/test_repo_layout.py`)
   to the Python standard library: they run on the system Python (`python3`; `python` on
   Windows), not the venv.
7. Open a pull request that says what changed and why, and how you tested it.

## How pull requests are merged

This repository is published from the maintainer's own development repository: each release
is exported here as one commit and one tag. A pull request is therefore reviewed here, in
public, and then applied upstream by the maintainer with your authorship kept (`git am` of the
pull request's patch). It appears here with the next release, and the pull request is closed
with a pointer to that release. Please do not be surprised that it is closed rather than
merged: your commit is in.

## Licence

IgorLM is released under the [MIT License](LICENSE). By contributing you agree that your
contribution is released under the same licence. There is no contributor licence agreement to
sign.
