@echo off
echo Starting OpenAvatarChat (Frontend + Backend)...
echo.

REM Set default config file
set CONFIG_FILE=config/chat_with_lam_manual.yaml

REM If user provides config file parameter, use user specified config file
if not "%1"=="" set CONFIG_FILE=%1

echo Using backend config: %CONFIG_FILE%
echo.

REM Check if config file exists
if not exist "%CONFIG_FILE%" (
    echo Error: Config file %CONFIG_FILE% not found
    echo Available config files:
    dir /b config\*.yaml 2>nul
    echo.
    echo Usage: %0 [config_file_path]
    echo Example: %0 config/chat_with_openai_compatible.yaml
    pause
    exit /b 1
)

REM Check if necessary commands exist
echo Checking prerequisites...

REM Check uv
uv --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: uv is not installed or not in PATH
    echo Please install uv first: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)
echo ✓ uv found

REM Check Node.js
node --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Node.js is not installed or not in PATH
    echo Please install Node.js first: https://nodejs.org/
    pause
    exit /b 1
)
echo ✓ Node.js found

REM Check frontend directory
if not exist "src\handlers\client\rtc_client\frontend\package.json" (
    echo Error: Frontend directory not found or package.json missing
    echo Expected location: src/handlers/client/rtc_client/frontend
    pause
    exit /b 1
)
echo ✓ Frontend directory found

echo.
echo Prerequisites check passed!
echo.

REM Start backend (in new window)
echo Starting backend in new window...
start "OpenAvatarChat Backend" cmd /k "echo Starting Backend... && uv run src/demo.py --config %CONFIG_FILE%"

REM Wait a few seconds for backend to start
echo Waiting for backend to initialize...
timeout /t 5 /nobreak >nul

REM Start frontend (in new window)
echo Starting frontend in new window...
start "OpenAvatarChat Frontend" cmd /k "cd /d \"%~dp0src\handlers\client\rtc_client\frontend\" && echo Starting Frontend... && (if exist pnpm-lock.yaml (pnpm --version >nul 2>&1 && pnpm run dev || npm run dev) else npm run dev)"

echo.
echo ========================================
echo OpenAvatarChat is starting up!
echo ========================================
echo.
echo Backend: Starting with config %CONFIG_FILE%
echo Frontend: Will be available at http://localhost:5173
echo.
echo Both services are starting in separate windows.
echo You can close this window once both services are running.
echo.
echo To stop the services, close the respective terminal windows
echo or press Ctrl+C in each window.
echo.
pause