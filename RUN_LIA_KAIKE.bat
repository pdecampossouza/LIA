@echo off
setlocal
cd /d "%~dp0"
for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss_fff"') do set "STAMP=%%I"
if not defined STAMP exit /b 1
set "OUT=%~dp0results_local\kaike_audit_%STAMP%"
set "ZIP=%~dp0LIA_KAIKE_RESULTS_%STAMP%.zip"
mkdir "%OUT%"
set "ENV=.venv_kaike"
echo LIA 0.1.0 - evolvingfuzzysystems 0.1.5 integration
if not exist "%ENV%\Scripts\python.exe" py -3.12 -m venv "%ENV%"
if errorlevel 1 goto failed
set "PY=%ENV%\Scripts\python.exe"
"%PY%" -m pip install -r requirements-kaike.txt > "%OUT%\install.log" 2>&1
if errorlevel 1 goto failed
"%PY%" -m pip check >> "%OUT%\install.log" 2>&1
if errorlevel 1 goto failed
"%PY%" -m unittest discover -s tests -v > "%OUT%\core_tests.log" 2>&1
if errorlevel 1 goto failed
"%PY%" -m unittest discover -s tests_optional -v > "%OUT%\layout_tests.log" 2>&1
if errorlevel 1 goto failed
echo Running native external learners. Results: %OUT%
"%PY%" -m examples.kaike_audit %* --out "%OUT%" > "%OUT%\benchmark.log" 2>&1
set "RC=%ERRORLEVEL%"
type "%OUT%\benchmark.log"
if not "%RC%"=="0" goto failed
"%PY%" -m examples.kaike_results "%OUT%" > "%OUT%\report.log" 2>&1
if errorlevel 1 goto failed
set "RC=0"
goto pack
:failed
set "RC=1"
echo Validation blocked or failed. Review logs in %OUT%.
:pack
powershell -NoProfile -Command "Compress-Archive -Path (Join-Path $env:OUT '*') -DestinationPath $env:ZIP -Force"
if errorlevel 1 set "RC=1"
echo Send %ZIP% for review.
if exist "%OUT%\external_runtime.html" (start "" "%OUT%\external_runtime.html") else (start "" "%OUT%")
pause
exit /b %RC%
