#!/usr/bin/env bash
set -e

PROJECT_DIR="/home/s2025aa05353/workspace/heart-disease-mlops"
IMAGE_TAR="/home/s2025aa05353/workspace/heart-disease-api-v1.tar"

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR"

echo "=== 0. Setting Up Virtual Environment and Checking Requirements ==="
if [ ! -d "$PROJECT_DIR/.venv" ]; then
  echo "Creating virtual environment at $PROJECT_DIR/.venv..."
  python3 -m venv "$PROJECT_DIR/.venv"
fi

# shellcheck disable=SC1091
source "$PROJECT_DIR/.venv/bin/activate"
echo "Activated virtual environment: $PROJECT_DIR/.venv"

REQ_FILES=()
for f in "$PROJECT_DIR"/requirements*.txt; do
  if [ -f "$f" ]; then
    REQ_FILES+=("$f")
  fi
done

if [ "${#REQ_FILES[@]}" -gt 0 ]; then
  MISSING_REQS=0
  for req_file in "${REQ_FILES[@]}"; do
    echo "Checking requirements from: $(basename "$req_file")"
    if ! python -m pip install --dry-run -r "$req_file" >/dev/null 2>&1; then
      MISSING_REQS=1
    fi
  done

  if [ "$MISSING_REQS" -eq 1 ]; then
    echo "Missing or unsatisfied requirements detected; installing..."
    python -m pip install --upgrade pip >/dev/null 2>&1 || true
    for req_file in "${REQ_FILES[@]}"; do
      echo "Installing from $(basename "$req_file")..."
      python -m pip install -r "$req_file"
    done
  else
    echo "All requirements from ${REQ_FILES[*]} are already satisfied in .venv."
  fi
else
  echo "No requirements*.txt files found in $PROJECT_DIR."
fi

kubectl() {
  minikube kubectl -- "$@"
}

echo "=== 1. Starting Minikube ==="
minikube status || minikube start --driver=docker

echo "=== 2. Loading Saved Image into Minikube ==="
docker load -i "$IMAGE_TAR"
minikube image load heart-disease-api:v1

echo "=== 3. Applying Kubernetes Manifests ==="
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/prometheus.yaml
kubectl rollout restart deployment/heart-disease-api

echo "=== 4. Waiting for Pods to Be Ready ==="
kubectl wait --for=condition=Ready pod -l app=heart-disease-api --timeout=120s
kubectl wait --for=condition=Ready pod -l app=prometheus --timeout=120s
kubectl get pods,svc

echo "=== 5. Starting Prometheus Port-Forward on 9090 ==="
pkill -f "[p]ort-forward.*svc/prometheus.*9090:9090" 2>/dev/null || true
nohup bash -c '
  while true; do
    minikube kubectl -- port-forward --address 0.0.0.0 svc/prometheus 9090:9090 >> /tmp/prometheus-pf.log 2>&1
    sleep 2
  done
' >/dev/null 2>&1 &
sleep 3
curl -s http://172.17.0.1:9090/-/healthy && echo ""

echo "=== 6. Starting Heart Disease API Port-Forward on 8000 ==="
pkill -f "[p]ort-forward.*svc/heart-disease-service.*8000:80" 2>/dev/null || true
nohup bash -c '
  while true; do
    minikube kubectl -- port-forward --address 0.0.0.0 svc/heart-disease-service 8000:80 >> /tmp/api-pf.log 2>&1
    sleep 2
  done
' >/dev/null 2>&1 &

API_READY=0
for _ in $(seq 1 20); do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/docs || true)
  if [ "$CODE" = "200" ]; then
    API_READY=1
    break
  fi
  sleep 1
done

if [ "$API_READY" -ne 1 ]; then
  echo "WARNING: API /docs did not return 200 within timeout. Recent /tmp/api-pf.log:"
  tail -n 20 /tmp/api-pf.log 2>/dev/null || true
else
  echo "Heart Disease API is responding on http://127.0.0.1:8000/docs (HTTP 200)."
fi

echo "=== 7. Starting Grafana on 3000 ==="
if docker ps -a --format '{{.Names}}' | grep -qx "grafana"; then
  docker start grafana
else
  docker run -d --name grafana -p 3000:3000 --add-host=host.docker.internal:host-gateway grafana/grafana:11.1.0
fi

echo "=== 8. Starting MLflow UI on 5000 ==="
fuser -k 5000/tcp 2>/dev/null || pkill -f "mlflow" 2>/dev/null || true
sleep 2

if [ -f "$PROJECT_DIR/mlflow.db" ]; then
  if [ ! -f "$PROJECT_DIR/mlflow.db.bak" ]; then
    cp "$PROJECT_DIR/mlflow.db" "$PROJECT_DIR/mlflow.db.bak"
  fi
  mlflow db upgrade "sqlite:///mlflow.db"
  MLFLOW_URI="sqlite:///mlflow.db"
elif [ -d "$PROJECT_DIR/mlruns" ]; then
  MLFLOW_URI="file://$PROJECT_DIR/mlruns"
else
  echo "No MLflow store found; running src/train.py..."
  python "$PROJECT_DIR/src/train.py"
  MLFLOW_URI="sqlite:///mlflow.db"
fi

echo "Using MLflow backend store: $MLFLOW_URI"
nohup mlflow ui --backend-store-uri "$MLFLOW_URI" --host 0.0.0.0 --port 5000 > /tmp/mlflow-ui.log 2>&1 &
sleep 3

echo "=== 9. Sending Class 1 and Class 0 Test Predictions ==="
minikube kubectl -- run curl-test --rm -i --restart=Never --image=curlimages/curl -- \
  sh -c '
    curl -s -X POST http://heart-disease-service/predict \
      -H "Content-Type: application/json" \
      -d "{\"age\":58,\"sex\":1,\"cp\":4,\"trestbps\":150,\"chol\":270,\"fbs\":0,\"restecg\":2,\"thalach\":111,\"exang\":1,\"oldpeak\":0.8,\"slope\":1,\"ca\":0,\"thal\":7}";
    echo "";
    curl -s -X POST http://heart-disease-service/predict \
      -H "Content-Type: application/json" \
      -d "{\"age\":42,\"sex\":0,\"cp\":2,\"trestbps\":120,\"chol\":195,\"fbs\":0,\"restecg\":0,\"thalach\":168,\"exang\":0,\"oldpeak\":0.0,\"slope\":2,\"ca\":0,\"thal\":3}";
    echo "";
  '

echo "=== Recovery Complete ==="
echo "API Docs:   http://127.0.0.1:8000/docs"
echo "Prometheus: http://172.17.0.1:9090"
echo "Grafana:    http://127.0.0.1:3000"
echo "MLflow:     http://127.0.0.1:5000"
