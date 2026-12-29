@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto install
if not exist ".venv\Lib\site-packages\bdmvkit\igs.py" goto install
if not exist ".venv\Lib\site-packages\PIL\Image.py" goto install
if not exist "tools\drunet-fp16.onnx" goto install
if not exist ".venv\Lib\site-packages\PySide6\QtMultimedia.pyd" goto install
goto run
:install
python setup_local.py
if errorlevel 1 (
    pause
    exit /b 1
)
:run
start "" ".venv\Scripts\pythonw.exe" "app.py"
