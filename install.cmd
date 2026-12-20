@echo off
rem install.cmd - set up IgorLM (local-LLM offload for Claude Code) from THIS checkout, or
rem from an IgorLM release, on Windows. On Linux: install.sh.
rem
rem   install.cmd            do everything (idempotent - safe to re-run)
rem   install.cmd --check    report what is present / missing, change nothing
rem   install.cmd --help     every flag and environment variable, and what an install touches
rem
rem This file only finds Python and starts the installer. The installer itself is
rem igorlm\installer.py, ONE program for Linux and Windows: every step, flag, message and
rem exit code is there, so a fix made once applies to both systems.
rem
rem Requires Python 3.11 or newer as `python` on PATH. Nothing here asks for an administrator.
setlocal
python -c "import sys" >nul 2>nul
if errorlevel 1 goto nopython
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto oldpython
pushd "%~dp0" || exit /b 1
python -X utf8 -m igorlm.installer %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%

:nopython
echo python was not found on PATH (or it is the Microsoft Store placeholder, which only
echo opens the Store). IgorLM requires Python 3.11 or newer:
echo   1. Install it from https://www.python.org/downloads/windows/ and tick
echo      "Add python.exe to PATH" on the first page, or run: winget install Python.Python.3.13
echo   2. Open a NEW terminal, check that `python --version` prints 3.11 or newer,
echo      and run install.cmd again.
echo If `python` still opens the Microsoft Store: Settings, Apps, Advanced app settings,
echo App execution aliases, and switch off the two "App Installer" python entries.
goto failed

:oldpython
for /f "delims=" %%v in ('python -c "import sys; print(sys.version.split()[0])"') do set "FOUND=%%v"
echo python %FOUND% - IgorLM requires Python 3.11 or newer (tomllib is stdlib only from 3.11 on).
echo Install a newer Python from https://www.python.org/downloads/windows/ (tick
echo "Add python.exe to PATH"), open a NEW terminal and run install.cmd again.
goto failed

:failed
rem A dry run always exits 0 (README): it reports, and here there is nothing more to report on.
for %%a in (%*) do if "%%~a"=="--check" (
    echo [check] complete - nothing changed ^(the other steps need Python 3.11 or newer to be checked^)
    exit /b 0
)
echo missing hard prerequisites - install them and re-run
exit /b 1
