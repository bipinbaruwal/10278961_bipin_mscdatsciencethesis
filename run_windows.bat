@echo off
REM ==================================================================
REM  Double-click this file to install everything and run the project.
REM  First run: about 3-5 minutes (downloads libraries). Later runs: about 1 minute.
REM ==================================================================
cd /d "%~dp0"
echo.
echo  Budhanilkantha Infant Health Risk - setup and run
echo  =================================================

REM --- find Python: prefer the "py" launcher, otherwise "python"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY goto nopython
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 goto nopython

REM --- create the private environment once (.venv folder inside the project)
if not exist ".venv\Scripts\python.exe" (
    echo  Creating a private Python environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto venvfail
)

echo  Installing / checking libraries (first time takes a few minutes) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
if errorlevel 1 goto pipfail

".venv\Scripts\python.exe" run_all.py --dashboard
pause
exit /b 0

:nopython
echo.
echo  PROBLEM: Python 3.10 or newer was not found.
echo  FIX: install Python from https://www.python.org/downloads/
echo       During installation TICK the box "Add python.exe to PATH".
echo       Then double-click this file again.
pause
exit /b 1

:venvfail
echo.
echo  PROBLEM: could not create the .venv folder.
echo  FIX: move the project folder to a simple location such as C:\bnk_project
echo       (not inside OneDrive or a zip file) and double-click this file again.
pause
exit /b 1

:pipfail
echo.
echo  PROBLEM: installing the libraries failed (see the messages above).
echo  FIX: check your internet connection, then double-click this file again.
echo       If it still fails, delete the .venv folder and try once more.
pause
exit /b 1
