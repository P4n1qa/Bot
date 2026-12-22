@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv || goto :error
.venv\Scripts\python -m pip install -q -r requirements.txt || goto :error
if not "%1"=="" goto :module
.venv\Scripts\python -m app.telegram_bot
pause
exit /b
:module
.venv\Scripts\python -m %1
pause
exit /b
:error
echo Не вдалося підготувати середовище. Перевірте, чи встановлено Python 3.13.
pause
