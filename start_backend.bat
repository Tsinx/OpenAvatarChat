@echo off
echo Starting OpenAvatarChat Backend...
echo.

REM Check if uv command exists
uv --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: uv is not installed or not in PATH
    echo Please install uv first: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)

REM Set default config file
set CONFIG_FILE=config/chat_with_lam_manual.yaml

REM If user provides config file parameter, use user specified config file
if not "%1"=="" set CONFIG_FILE=%1

echo Using config file: %CONFIG_FILE%
echo.

REM Check if config file exists
if not exist "%CONFIG_FILE%" (
    echo Error: Config file %CONFIG_FILE% not found
    echo Available config files:
    dir /b config\*.yaml
    echo.
    echo Usage: %0 [config_file_path]
    echo Example: %0 config/chat_with_openai_compatible.yaml
    pause
    exit /b 1
)

REM Start backend service
echo Starting backend with config: %CONFIG_FILE%
uv run src/demo.py --config %CONFIG_FILE%

if %errorlevel% neq 0 (
    echo.
    echo Backend failed to start. Please check the error messages above.
    pause
)