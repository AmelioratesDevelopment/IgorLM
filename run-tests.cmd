@echo off
rem Every suite, on Windows: the same runner ./run-tests.sh starts (tests/run_all.py).
python "%~dp0tests\run_all.py" %*
