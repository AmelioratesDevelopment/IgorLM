@echo off
rem Every suite, on Windows: the same runner ./run-tests.sh starts (tests/run_all.py),
rem in Python's UTF-8 mode.
python -X utf8 "%~dp0tests\run_all.py" %*
