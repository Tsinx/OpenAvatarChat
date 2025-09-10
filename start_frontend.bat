@echo off
setlocal enabledelayedexpansion
echo Starting OpenAvatarChat Frontend...
echo.

REM Switch to frontend directory
cd /d "%~dp0src\handlers\client\rtc_client\frontend"

REM Check if frontend directory exists
if not exist "package.json" (
    echo Error: Frontend directory not found or package.json missing
    echo Expected location: src/handlers/client/rtc_client/frontend
    pause
    exit /b 1
)

REM Check if Node.js is installed
node --version >nul 2>&1
if !errorlevel! neq 0 (
    echo Error: Node.js is not installed or not in PATH
    echo Please install Node.js first: https://nodejs.org/
    pause
    exit /b 1
)

REM Check package manager
set PACKAGE_MANAGER=npm

REM Prefer pnpm (if pnpm-lock.yaml exists)
if exist "pnpm-lock.yaml" (
    pnpm --version >nul 2>&1
    if !errorlevel! equ 0 (
        set PACKAGE_MANAGER=pnpm
        echo Using pnpm as package manager
    ) else (
        echo pnpm-lock.yaml found but pnpm not installed, falling back to npm
    )
) else (
    echo Using npm as package manager
)

echo.
echo Checking and installing dependencies...

REM Install dependencies (if needed)
if not exist "node_modules" (
    echo Installing dependencies with %PACKAGE_MANAGER%...
    if "%PACKAGE_MANAGER%"=="pnpm" (
        pnpm install
    ) else (
        npm install
    )
    
    if !errorlevel! neq 0 (
        echo.
        echo Failed to install dependencies
        pause
        exit /b 1
    )
) else (
    echo Dependencies already installed
)

echo.
echo Starting development server...
echo Frontend will be available at: http://localhost:5173
echo.

REM Start development server
if "%PACKAGE_MANAGER%"=="pnpm" (
    pnpm run dev
) else (
    npm run dev
)

if !errorlevel! neq 0 (
    echo.
    echo Frontend failed to start. Please check the error messages above.
    pause
)