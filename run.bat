@echo off
rem seq2formula: start the local server and open the dashboard.
rem Usage: run.bat [py^|rust]  (default: rust if built, else py)
cd /d "%~dp0"
if /I "%~1"=="py" goto python
if /I "%~1"=="rust" goto rust
if exist "target\release\seq2formula-server.exe" goto rust
:python
python app.py
goto end
:rust
target\release\seq2formula-server.exe
:end
pause
