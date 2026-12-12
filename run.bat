@echo off
rem seq2formula: start the local server and open the dashboard.
rem Usage: run.bat  (builds first if the binary is missing)
cd /d "%~dp0"
if not exist "target\release\seq2formula-server.exe" cargo build --release -p server
target\release\seq2formula-server.exe %*
pause
