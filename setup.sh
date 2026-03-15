#!/bin/bash
# Development environment setup script for Unix/Mac

set -e  # Exit on error

echo "🚀 Setting up Stock Analysis development environment..."
echo ""

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "   Found Python $python_version"

# Check if virtual environment exists
if [ -d "venv" ]; then
    echo "⚠️  Virtual environment 'venv' already exists"
    read -p "   Remove and recreate? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  Removing existing virtual environment..."
        rm -rf venv
    else
        echo "   Using existing virtual environment"
    fi
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install dependencies
echo "📥 Installing production dependencies..."
pip install -r requirements.txt

echo "📥 Installing development dependencies..."
pip install -r requirements-dev.txt

# Create necessary directories
echo "📁 Creating project directories..."
mkdir -p models logs data_cache

# Setup pre-commit hooks (optional)
if command -v pre-commit &> /dev/null; then
    read -p "🔧 Install pre-commit hooks? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        pre-commit install
        echo "✅ Pre-commit hooks installed"
    fi
fi

echo ""
echo "✅ Development environment setup complete!"
echo ""
echo "To activate the virtual environment, run:"
echo "   source venv/bin/activate"
echo ""
echo "To run tests:"
echo "   pytest"
echo ""
echo "To format code:"
echo "   black src/ main.py"
echo "   isort src/ main.py"
echo ""
echo "To lint code:"
echo "   flake8 src/ main.py"
echo "   pylint src/"
echo "   mypy src/"
echo ""
