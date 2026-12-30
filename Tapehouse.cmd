@echo off
setlocal
cd /d "%~dp0"
if exist "tools\ffmpeg.exe" set "PATH=%CD%\tools;%PATH%"
where ffmpeg.exe >nul 2>&1 || goto media
where ffprobe.exe >nul 2>&1 || goto media
if not exist ".venv\Scripts\pythonw.exe" goto install
if not exist ".venv\Lib\site-packages\bdmvkit\igs.py" goto install
if not exist ".venv\Lib\site-packages\cv2\__init__.py" goto install
if not exist ".venv\Lib\site-packages\PySide6\QtMultimedia.pyd" goto install
goto run
:install
if exist ".venv\Scripts\python.exe" (
    set "runner=.venv\Scripts\python.exe"
    goto setup
)
py -3.14 -c "import sys; sys.exit(sys.maxsize <= 2**32)" >nul 2>&1
if not errorlevel 1 (
    set "runner=py -3.14"
    goto setup
)
python -c "import sys; sys.exit(sys.version_info[:2] != (3,14) or sys.maxsize <= 2**32)" >nul 2>&1
if not errorlevel 1 (
    set "runner=python"
    goto setup
)
echo Tapehouse needs 64-bit Python 3.14. You can also get it from python.org.
set "package=Python.Python.3.14"
goto offer
:media
echo Tapehouse needs FFmpeg and ffprobe. You can also put both EXEs in the tools folder.
set "package=Gyan.FFmpeg"
:offer
where winget.exe >nul 2>&1 || goto failed
choice /M "Install %package% with Windows Package Manager"
if errorlevel 2 exit /b 1
winget install --id %package% --exact --source winget
if errorlevel 1 goto failed
echo Open Tapehouse.cmd again to continue setup.
pause
exit /b 0
:setup
%runner% setup_local.py
if errorlevel 1 (
    goto failed
)
:run
start "" ".venv\Scripts\pythonw.exe" "app.py"
exit /b 0
:failed
echo Setup could not finish. Check Python 3.14 and FFmpeg, then try again.
pause
exit /b 1
