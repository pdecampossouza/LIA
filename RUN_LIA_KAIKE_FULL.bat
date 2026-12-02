@echo off
cd /d "%~dp0"
call RUN_LIA_KAIKE.bat --full
exit /b %ERRORLEVEL%
