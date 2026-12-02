@echo off
setlocal
cd /d "%~dp0"
set "LIA_OUTPUT_ROOT=%~dp0results_local"
echo Running independent reference Takagi-Sugeno regression benchmarks.
py -3.12 -m venv .venv_ts
if errorlevel 1 goto failed
set "PY=.venv_ts\Scripts\python.exe"
"%PY%" -m pip install "interpretable-evolving-fuzzy-systems==0.3.0a2"
if errorlevel 1 goto failed
"%PY%" -m pip check
if errorlevel 1 goto failed
"%PY%" -m examples.ts_audit
if errorlevel 1 goto failed
start "" "%~dp0results_local\ts_audit\comparison.html"
pause
exit /b 0
:failed
echo TS validation failed. Preserve the terminal output.
pause
exit /b 1
