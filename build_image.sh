#!/usr/bin/env bash
set -e

PROJECT_DIR="/home/s2025aa05353/workspace/heart-disease-mlops"
IMAGE_NAME="heart-disease-api"
IMAGE_TAG="v1"
FULL_IMAGE="${IMAGE_NAME}:${IMAGE_TAG}"
SAVE_TAR="${SAVE_TAR:-0}"
TAR_PATH="${TAR_PATH:-/home/s2025aa05353/workspace/heart-disease-api-v1.tar}"
NO_CACHE="${NO_CACHE:-0}"
SMOKE_TEST="${SMOKE_TEST:-1}"

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR"

echo "=== 1. Checking Required Build Files ==="
if [ ! -f "$PROJECT_DIR/Dockerfile" ]; then
  echo "ERROR: Dockerfile not found at $PROJECT_DIR/Dockerfile"
  exit 1
fi

if [ ! -f "$PROJECT_DIR/artifacts/model.joblib" ]; then
  echo "artifacts/model.joblib not found; activating .venv and running src/train.py..."
  if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.venv/bin/activate"
  fi
  python "$PROJECT_DIR/src/train.py"
fi

echo "=== 2. Building Docker Image ($FULL_IMAGE) ==="
BUILD_ARGS=()
if [ "$NO_CACHE" = "1" ]; then
  BUILD_ARGS+=(--no-cache)
fi

docker build "${BUILD_ARGS[@]}" -t "$FULL_IMAGE" .

if [ "$SMOKE_TEST" = "1" ]; then
  echo "=== 3. Smoke-Testing Built Image ==="
  SMOKE_CONTAINER="hd-build-smoke-$$"
  SMOKE_PORT="18080"

  cleanup_smoke() {
    docker rm -f "$SMOKE_CONTAINER" >/dev/null 2>&1 || true
  }
  trap cleanup_smoke EXIT

  docker run -d --name "$SMOKE_CONTAINER" -p "${SMOKE_PORT}:8000" "$FULL_IMAGE" >/dev/null
  sleep 2

  if curl -fsS "http://127.0.0.1:${SMOKE_PORT}/docs" >/dev/null 2>&1 || curl -fsS "http://127.0.0.1:${SMOKE_PORT}/health" >/dev/null 2>&1; then
    echo "Smoke test passed: container responded on port ${SMOKE_PORT}."
  else
    echo "WARNING: Could not verify /docs or /health on port ${SMOKE_PORT}; check container logs:"
    docker logs "$SMOKE_CONTAINER" || true
  fi

  cleanup_smoke
  trap - EXIT
fi

if [ "$SAVE_TAR" = "1" ]; then
  echo "=== 4. Saving Image Tarball to $TAR_PATH ==="
  docker save -o "$TAR_PATH" "$FULL_IMAGE"
  echo "Saved $FULL_IMAGE -> $TAR_PATH"
fi

echo "=== Image Build Complete: $FULL_IMAGE ==="
