#!/usr/bin/env bash
# Every suite, with the interpreter it needs: tests/run_all.py (stdlib only) owns the suite
# list, finds the venv (IGORLM_VENV, ./.venv, then the main checkout's .venv) and never
# reports success for a suite it did not run. --allow-skip opts in to exit 0 with skips.
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$ROOT/tests/run_all.py" "$@"
