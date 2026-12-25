@echo off
pushd "%~dp0.."
python -B -m jaka_s5_lab %*
set "code=%ERRORLEVEL%"
if not "%code%"=="0" pause
popd
exit /b %code%
