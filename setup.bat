@echo off
REM Development environment setup script for Windows

echo 🚀 Setting up Stock Analysis development environment...
echo.

REM Check Python version
echo 📋 Checking Python version...
python --version
if errorlevel 1 (
    echo ❌ Python not found! Please install Python 3.8+ first.
    exit /b 1
)

REM Check if virtual environment exists
if exist "venv" (
    echo ⚠️  Virtual environment 'venv' already exists
    set /p recreate="   Remove and recreate? (y/N): "
    if /i "%recreate%"=="y" (
        echo 🗑️  Removing existing virtual environment...
        rmdir /s /q venv
    ) else (
        echo    Using existing virtual environment
    )
)

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo 📦 Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo 🔌 Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo ⬆️  Upgrading pip...
python -m pip install --upgrade pip setuptools wheel

REM Install dependencies
echo 📥 Installing production dependencies...
pip install -r requirements.txt

echo 📥 Installing development dependencies...
pip install -r requirements-dev.txt

REM Create necessary directories
echo 📁 Creating project directories...
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "data_cache" mkdir data_cache

echo.
echo ✅ Development environment setup complete!
echo.
echo To activate the virtual environment, run:
echo    venv\Scripts\activate.bat
echo.
echo To run tests:
echo    pytest
echo.
echo To format code:
echo    black src\ main.py
echo    isort src\ main.py
echo.
echo To lint code:
echo    flake8 src\ main.py
echo    pylint src\
echo    mypy src\
echo.

pause
