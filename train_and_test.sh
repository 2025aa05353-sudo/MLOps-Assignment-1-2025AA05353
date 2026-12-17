#!/usr/bin/env bash
# ==============================================================================
# File:        train_and_test.sh
# Project:     Heart Disease Prediction MLOps Pipeline
# Name:        Sheetal Prakash Baranwal
# Student ID:  2025AA05353
# Description: Automates virtual environment activation, model training and
#              MLflow tracking, model artifact verification, and pytest /
#              smoke test execution for the Heart Disease MLOps pipeline.
# ==============================================================================

# Exit immediately if any command returns a non-zero status
set -e

# Resolve working project directory and expected virtual environment path
PROJECT_DIR="$(pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

# Ensure commands execute from project root with src imports resolvable
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR"

echo "=== 1. Checking Virtual Environment ==="
# Fail early if .venv has not been created and populated yet
if [ ! -d "$VENV_DIR" ]; then
  echo "ERROR: $VENV_DIR not found. Install requirements.txt into .venv first."
  exit 1
fi

# Activate .venv only if not already active in the current shell
if [ "${VIRTUAL_ENV:-}" != "$VENV_DIR" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  echo "Activated virtual environment: $VENV_DIR"
else
  echo "Virtual environment already active: $VIRTUAL_ENV"
fi
python --version

echo "=== 2. Training / Creating the Model ==="
# Run the training and MLflow experiment tracking script if present
if [ -f "$PROJECT_DIR/src/train.py" ]; then
  PYTHONPATH="$PROJECT_DIR" python "$PROJECT_DIR/src/train.py"
else
  echo "ERROR: $PROJECT_DIR/src/train.py not found."
  exit 1
fi

echo "=== 3. Checking Model Artifacts ==="
# List serialized model files up to depth 3 while ignoring hidden paths and .venv
find "$PROJECT_DIR" -maxdepth 3 \( -name "*.pkl" -o -name "*.joblib" -o -name "*.pt" -o -name "*.pth" -o -name "*.h5" -o -name "*.keras" -o -name "*.onnx" \) \
  -not -path "*/.*" -not -path "$VENV_DIR/*" -ls || true

echo "=== 4. Running Test Suite ==="
# Run pytest if tests/ directory or test_*.py files exist; otherwise run fallback load smoke test
if [ -d "$PROJECT_DIR/tests" ] || compgen -G "$PROJECT_DIR/test_*.py" >/dev/null 2>&1; then
  PYTHONPATH="$PROJECT_DIR" pytest -v
else
  echo "No pytest files found; running model artifact load smoke test..."
  PYTHONPATH="$PROJECT_DIR" python - << 'PYEOF'
from pathlib import Path
import joblib

root = Path(".")
# Search for serialized .joblib or .pkl model files outside .venv and .git
candidates = [
    p for p in root.rglob("*")
    if p.is_file()
    and ".venv" not in p.parts
    and ".git" not in p.parts
    and p.suffix in {".joblib", ".pkl"}
]

if not candidates:
    raise SystemExit("No .joblib or .pkl model artifact found for smoke test.")

# Pick the most recently modified artifact and verify it can be loaded with joblib
latest = max(candidates, key=lambda p: p.stat().st_mtime)
model = joblib.load(latest)
print(f"Loaded model artifact successfully: {latest} ({type(model).__name__})")
PYEOF
fi

echo "=== Model Training & Testing Complete ==="
