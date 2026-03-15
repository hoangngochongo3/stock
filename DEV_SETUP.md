# Development Environment Setup Guide

This guide will help you set up a complete development environment for the Stock Analysis application.

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git (optional, for version control)

## Quick Start

### Option 1: Automated Setup (Recommended)

**On macOS/Linux:**
```bash
chmod +x setup.sh
./setup.sh
```

**On Windows:**
```cmd
setup.bat
```

### Option 2: Manual Setup

1. **Create virtual environment:**
   ```bash
   python3 -m venv venv
   # or on Windows
   python -m venv venv
   ```

2. **Activate virtual environment:**
   ```bash
   # macOS/Linux
   source venv/bin/activate
   
   # Windows
   venv\Scripts\activate
   ```

3. **Upgrade pip:**
   ```bash
   pip install --upgrade pip setuptools wheel
   ```

4. **Install dependencies:**
   ```bash
   # Production dependencies
   pip install -r requirements.txt
   
   # Development dependencies
   pip install -r requirements-dev.txt
   ```

5. **Create directories:**
   ```bash
   mkdir -p models logs data_cache
   ```

## Development Tools

### Code Formatting

**Format code:**
```bash
black src/ main.py
isort src/ main.py
```

**Check formatting:**
```bash
black --check src/ main.py
isort --check src/ main.py
```

### Linting

**Run linters:**
```bash
# Flake8
flake8 src/ main.py

# Pylint
pylint src/

# Type checking
mypy src/
```

### Testing

**Run tests:**
```bash
pytest
```

**Run tests with coverage:**
```bash
pytest --cov=src --cov-report=html
```

**Run specific test:**
```bash
pytest tests/test_data_fetcher.py
```

### Using Make (Optional)

If you have `make` installed, you can use convenient shortcuts:

```bash
make install-dev    # Install dev dependencies
make format         # Format code
make lint           # Run linters
make test           # Run tests
make check          # Run all checks
make clean          # Clean generated files
```

## Pre-commit Hooks (Optional)

Pre-commit hooks automatically check your code before commits:

```bash
# Install hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

## IDE Setup

### VS Code

Recommended extensions:
- Python (Microsoft)
- Pylance
- Black Formatter
- isort
- Python Test Explorer

Create `.vscode/settings.json`:
```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/bin/python",
    "python.formatting.provider": "black",
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": true,
    "python.linting.flake8Enabled": true,
    "editor.formatOnSave": true,
    "python.testing.pytestEnabled": true
}
```

### PyCharm

1. File → Settings → Project → Python Interpreter
2. Select the virtual environment (`venv`)
3. Enable inspections: Settings → Editor → Inspections → Python

## Project Structure

```
stock_analysis/
├── config/              # Configuration files
├── src/                 # Source code
│   ├── config/         # Configuration management
│   ├── data/           # Data fetching
│   ├── features/       # Feature engineering
│   ├── models/         # Model training
│   ├── predictor/      # Prediction logic
│   └── utils/          # Utilities
├── tests/              # Test files (create this)
├── models/             # Saved models
├── logs/               # Log files
├── venv/               # Virtual environment (gitignored)
└── main.py             # Entry point
```

## Common Development Tasks

### Adding a New Feature

1. Create feature branch: `git checkout -b feature/new-feature`
2. Write code following existing patterns
3. Add tests in `tests/`
4. Run checks: `make check`
5. Commit: `git commit -m "Add new feature"`

### Running the Application

**Train a model:**
```bash
python main.py train --ticker TCB.VN
```

**Make prediction:**
```bash
python main.py predict --ticker TCB.VN
```

### Debugging

**Using IPython debugger:**
```python
import ipdb; ipdb.set_trace()
```

**Check logs:**
```bash
tail -f logs/stock_analysis.log
```

## Troubleshooting

### Virtual Environment Issues

**Problem:** `python3: command not found`
- **Solution:** Use `python` instead of `python3` on Windows

**Problem:** `pip: command not found`
- **Solution:** Install pip: `python -m ensurepip --upgrade`

### Import Errors

**Problem:** `ModuleNotFoundError`
- **Solution:** Ensure virtual environment is activated and dependencies are installed

### Type Checking Errors

**Problem:** `mypy` complains about third-party libraries
- **Solution:** These are expected. The configuration ignores missing imports for external libraries.

## Next Steps

1. ✅ Set up development environment
2. 📝 Write your first test
3. 🔧 Configure your IDE
4. 🚀 Start developing!

## Resources

- [Python Virtual Environments](https://docs.python.org/3/tutorial/venv.html)
- [Black Code Formatter](https://black.readthedocs.io/)
- [Pytest Documentation](https://docs.pytest.org/)
- [Type Hints Guide](https://docs.python.org/3/library/typing.html)
