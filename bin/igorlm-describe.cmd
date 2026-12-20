@echo off
rem igorlm-describe: the launcher of IgorLM's screenshot-and-describe command on Windows (bin\igorlm-describe is the one for
rem systems that start a file by its #! line). The command itself is igorlm\describe.py, the
rem same code on both systems. This file only starts that file on the system's Python
rem (python.org's installer names it python), in UTF-8 mode, with the same arguments, in
rem the caller's own directory.
setlocal
python -X utf8 "%~dp0..\igorlm\describe.py" %*
set "IGORLM_LAUNCH_RC=%ERRORLEVEL%"
rem 9009: cmd.exe found no python, or found the Store's "install Python" stub.
if "%IGORLM_LAUNCH_RC%"=="9009" goto nopython
exit /b %IGORLM_LAUNCH_RC%
:nopython
echo igorlm-describe: Python 3.11 or newer is needed, and python is not on PATH ^(https://www.python.org/downloads/windows/^) 1>&2
exit /b 127
