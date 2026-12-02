@echo off
setlocal
cd /d "%~dp0"
set "LIA_OUTPUT_ROOT=%~dp0results_local"
echo This optional test installs the public IEFS and HEFS releases in a local virtual environment.
py -3.12 -m venv .venv_bridge
if errorlevel 1 goto failed
set "PY=.venv_bridge\Scripts\python.exe"
"%PY%" -m pip install "interpretable-evolving-fuzzy-systems==0.3.0a2" "human-guided-evolving-fuzzy-systems==0.1.0a3"
if errorlevel 1 goto failed
"%PY%" -m pip check
if errorlevel 1 goto failed
"%PY%" -m examples.iefs_hefs_demo
if errorlevel 1 goto failed
echo Bridge experiments passed. See results_local\bridge_audit\summary.json
start "" "%~dp0results_local\bridge_audit\comparison.html"
pause
exit /b 0
:failed
echo Bridge validation failed. Preserve the terminal output.
pause
exit /b 1
