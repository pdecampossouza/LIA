@echo off
setlocal
cd /d "%~dp0"
set "LIA_OUTPUT_ROOT=%~dp0results_local"
py -3.12 -m unittest discover -s tests -v
if errorlevel 1 goto failed
py -3.12 -m examples.compare
if errorlevel 1 goto failed
py -3.12 -m examples.controlled_audit
if errorlevel 1 goto failed
py -3.12 -m examples.geometry_demo
if errorlevel 1 goto failed
echo All core tests and diagnostic experiments passed.
echo Reports: results_local\controlled_audit\comparison.html
start "" "%~dp0results_local\controlled_audit\comparison.html"
pause
exit /b 0
:failed
echo Validation failed. Review the terminal output.
pause
exit /b 1
