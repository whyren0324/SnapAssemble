@echo off
setlocal
cd /d "%~dp0"
set "SHIM_MCCOMPAT=0x800000001"

where pythonw >nul 2>nul
if %errorlevel%==0 (
    set "PYW=pythonw"
) else (
    set "PYW=python"
)

where python >nul 2>nul
if not %errorlevel%==0 (
    echo [ERROR] Python was not found in PATH.
    pause
    exit /b 1
)

python -c "import moderngl, trimesh, DracoPy, numpy, imageio_ffmpeg" >nul 2>nul
if not %errorlevel%==0 (
    echo [INFO] Installing required GPU dependencies...
    python -m pip install -r "%~dp0requirements.txt"
    if not %errorlevel%==0 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

start "" %PYW% "%~dp0assembly_app.pyw" %*
