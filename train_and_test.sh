#!/usr/bin/env bash
set -e

PROJECT_DIR="$(pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR"

echo "=== 1. Checking Virtual Environment ==="
if [ ! -d "$VENV_DIR" ]; then
  echo "ERROR: $VENV_DIR not found. Install requirements.txt into .venv first."
  exit 1
fi

if [ "${VIRTUAL_ENV:-}" != "$VENV_DIR" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  echo "Activated virtual environment: $VENV_DIR"
else
  echo "Virtual environment already active: $VIRTUAL_ENV"
fi
python --version

echo "=== 2. Training / Creating the Model ==="
if [ -f "$PROJECT_DIR/src/train.py" ]; then
  PYTHONPATH="$PROJECT_DIR" python "$PROJECT_DIR/src/train.py"
else
  echo "ERROR: $PROJECT_DIR/src/train.py not found."
  exit 1
fi

echo "=== 3. Checking Model Artifacts ==="
find "$PROJECT_DIR" -maxdepth 3 \( -name "*.pkl" -o -name "*.joblib" -o -name "*.pt" -o -name "*.pth" -o -name "*.h5" -o -name "*.keras" -o -name "*.onnx" \) \
  -not -path "*/.*" -not -path "$VENV_DIR/*" -ls || true

echo "=== 4. Running Test Suite ==="
if [ -d "$PROJECT_DIR/tests" ] || compgen -G "$PROJECT_DIR/test_*.py" >/dev/null 2>&1; then
  PYTHONPATH="$PROJECT_DIR" pytest -v
else
  echo "No pytest files found; running model artifact load smoke test..."
  PYTHONPATH="$PROJECT_DIR" python - << 'PYEOF'
from pathlib import Path
import joblib

root = Path(".")
candidates = [
    p for p in root.rglob("*")
    if p.is_file()
    and ".venv" not in p.parts
    and ".git" not in p.parts
    and p.suffix in {".joblib", ".pkl"}
]

if not candidates:
    raise SystemExit("No .joblib or .pkl model artifact found for smoke test.")

latest = max(candidates, key=lambda p: p.stat().st_mtime)
model = joblib.load(latest)
print(f"Loaded model artifact successfully: {latest} ({type(model).__name__})")
PYEOF
fi

echo "=== Model Training & Testing Complete ==="
