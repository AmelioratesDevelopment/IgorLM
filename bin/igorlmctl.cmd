@echo off
rem igorlmctl: the launcher of IgorLM's control command on Windows (bin\igorlmctl is the one for
rem systems that start a file by its #! line). The command itself is igorlm\ctl.py, the
rem same code on both systems. This file only starts that file on the system's Python
rem (python.org's installer names it python), in UTF-8 mode, with the same arguments, in
rem the caller's own directory.
setlocal
python -X utf8 "%~dp0..\igorlm\ctl.py" %*
set "IGORLM_LAUNCH_RC=%ERRORLEVEL%"
rem 9009: cmd.exe found no python, or found the Store's "install Python" stub.
if "%IGORLM_LAUNCH_RC%"=="9009" goto nopython
exit /b %IGORLM_LAUNCH_RC%
:nopython
echo igorlmctl: Python 3.11 or newer is needed, and python is not on PATH ^(https://www.python.org/downloads/windows/^) 1>&2
exit /b 127
