# Heart Disease Prediction — End-to-End MLOps Pipeline

**Author:** Sheetal Prakash Baranwal (Student ID: `2025AA05353`)

**Course:** MLOps (AIMLCZG523) — BITS Pilani WILP

**GitHub Repository:** https://github.com/2025aa05353-sudo/MLOps-Assignment-1-2025AA05353

**BITS VM workspace:** `/home/s2025aa05353/workspace/heart-disease-mlops`

---

## Project Overview

An end-to-end MLOps pipeline for binary heart disease prediction using
the **UCI Cleveland Heart Disease** dataset. The project covers data
ingestion and cleaning, exploratory data analysis (EDA), scikit-learn
preprocessing, multi-model training and hyperparameter tuning, MLflow
experiment tracking and champion-model registration, FastAPI serving
with Prometheus instrumentation, automated testing, GitHub Actions
CI/CT/CD workflows, Docker containerization, Kubernetes deployment on
Minikube, and Grafana observability.

> **Deployment distinction:** GitHub Actions CD downloads the champion
> model artifact, builds the Docker image, and smoke-tests the API.
> Kubernetes deployment and monitoring recovery on the BITS Rocky Linux
> VM are performed separately using the saved image, Kubernetes
> manifests, and `recover.sh`.


## Complete Project Execution Flow

The project follows the sequence below, from data preparation to deployment and monitoring.

### 1. End-to-End Project Workflow

| Stage | Main components | Outcome |
|---|---|---|
| **Data ingestion and EDA** | `data/download_data.py` → `src/eda.py` | Download, clean and explore the UCI Cleveland Heart Disease dataset. |
| **Model development** | `src/features.py` → `src/train.py` → MLflow | Prepare features, train and evaluate candidate models, track experiments and select the champion model. |
| **Model artifact** | `artifacts/model.joblib` | Save the selected preprocessing and prediction pipeline. |
| **Testing and API** | `tests/test_pipeline.py` → `src/serve.py` | Run tests and expose predictions through the FastAPI service. |
| **Containerization** | `build_image.sh` → Docker | Build the API Docker image and optionally export an image archive. |
| **Deployment and monitoring** | `recover.sh` → Minikube/Kubernetes → Prometheus → Grafana | Deploy the API and monitoring components on the BITS Rocky Linux VM and observe service metrics. |

### 2. Quick Start

For the complete BITS Rocky Linux VM setup commands, including the project directory and executable permissions, follow **[Quick Start — BITS Rocky Linux VM](#quick-start--bits-rocky-linux-vm)** below.

### 3. Automated GitHub Actions Pipeline

The GitHub Actions workflows automate the CI, CT and CD stages:

| Workflow | Main activities | Result |
|---|---|---|
| **CI — Continuous Integration** | Ruff linting and pytest unit/API tests | Code quality and test validation |
| **CT — Continuous Training** | Prepare data, train and validate the model | Upload the `champion-model` artifact |
| **CD — Continuous Delivery** | Download the champion artifact for automatic runs, build the Docker image and smoke-test `/health`, `/live` and `/predict` | Docker image build and API verification |

### 4. BITS VM Deployment and Monitoring

The VM deployment flow is separate from the GitHub Actions CD workflow:

```text
build_image.sh
      ↓
Docker image and TAR archive
      ↓
recover.sh
      ↓
Minikube / Kubernetes
      ↓
FastAPI service
      ↓
Prometheus metrics
      ↓
Grafana dashboard
```

**Monitoring coverage:** FastAPI exposes application metrics through `/metrics`. Prometheus scrapes the configured target, and Grafana visualizes the collected metrics, including prediction counts and inference-related measurements when configured in the application/dashboard.

> **Important deployment boundary:** GitHub Actions CD builds and smoke-tests the Docker image. It does not automatically publish the image to a container registry or deploy it to Kubernetes. Deployment on the BITS Rocky Linux VM is performed separately using the image archive, Kubernetes manifests and `recover.sh`.

---

## End-to-End Architecture & Repository Structure

``` text
MLOps-Assignment-1-2025AA05353/
├── .github/workflows/
│   ├── ci.yml                     # Ruff linting and pytest unit/API tests
│   ├── ct.yml                     # Model retraining, validation and artifact upload
│   └── cd.yml                     # Docker image build and API smoke testing
├── artifacts/
│   ├── model.joblib               # Exported champion model pipeline
│   └── plots/                     # ROC and confusion-matrix plots (if generated)
├── data/
│   ├── download_data.py           # Downloads and cleans UCI Cleveland dataset
│   ├── raw/
│   └── processed/
├── k8s/
│   ├── deployment.yaml            # Heart Disease API Deployment
│   ├── service.yaml               # heart-disease-service
│   └── prometheus.yaml            # In-cluster Prometheus deployment/config
├── monitoring/
│   ├── prometheus.yml             # Prometheus scrape configuration
│   └── grafana-dashboard.json     # Grafana dashboard
├── reports/
│   └── figures/                   # EDA summary and plots
├── src/
│   ├── __init__.py
│   ├── eda.py                     # EDA statistics and figures
│   ├── features.py                # Feature schema and preprocessing pipeline
│   ├── train.py                   # Model training, tuning and MLflow tracking
│   └── serve.py                   # FastAPI: /live, /health, /predict, /metrics
├── tests/
│   └── test_pipeline.py           # Unit and API integration tests
├── Dockerfile
├── build_image.sh                 # Docker build and optional image archive export
├── train_and_test.sh              # Environment, training, artifact check and pytest
├── recover.sh                     # BITS VM recovery, deployment and smoke tests
├── requirements.txt               # Development/training/tracking/test dependencies
├── requirements-api.txt           # API runtime dependencies
├── pytest.ini
└── README.md
```

*The tree above describes the main project components; generated data,
model files, plots, and local MLflow files may vary depending on
execution and Git ignore settings.*

## Quick Start — BITS Rocky Linux VM

Run these steps in order when setting up or refreshing the deployment.

``` bash
cd /home/s2025aa05353/workspace/heart-disease-mlops

# Make helper scripts executable
chmod +x train_and_test.sh build_image.sh recover.sh

# 1. Train models, log experiments, verify artifacts and run tests
./train_and_test.sh

# 2. Build the API image and export the TAR archive for Minikube
SAVE_TAR=1 SMOKE_TEST=0 ./build_image.sh

# 3. Recover/start Minikube, deploy services and run smoke tests
./recover.sh
```

**After a VM reboot:** If the source code and model have not changed and
the Docker image archive is still present, run `./recover.sh` to restore
the environment. If the model or API code changed, rerun training as
appropriate and rebuild/export the image before recovery.

## 1. Environment Setup

``` bash
cd /home/s2025aa05353/workspace/heart-disease-mlops

# Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install development, training, tracking, serving and test dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use the project virtual environment for Python commands. The API
container uses the separate, lean `requirements-api.txt`.

## 2. Data Ingestion & Exploratory Data Analysis

Download and clean the UCI Cleveland dataset, then generate EDA outputs.

``` bash
# Download raw data and create the cleaned dataset
python data/download_data.py

# Generate EDA summary and plots
PYTHONPATH=. python src/eda.py
```

Expected EDA outputs include:

-   `reports/figures/eda_summary.csv`
-   `reports/figures/class_distribution.png`
-   `reports/figures/correlation_heatmap.png`
-   `reports/figures/cp_vs_target.png`
-   `reports/figures/feature_histograms.png`

The exact generated files depend on the implementation and successful
execution of the EDA script.

## 3. Model Training, MLflow Tracking & Testing

### Option A — Automated helper script

``` bash
chmod +x train_and_test.sh
./train_and_test.sh
```

The helper script is intended to prepare/activate the virtual
environment, run model training, check the saved model artifact, and
execute pytest. Refer to the script itself if you need to inspect or
customize its behavior.

### Option B — Manual commands

``` bash
# Ensure the repository root is on the Python import path
export PYTHONPATH="$(pwd)"

# Train candidate models and log experiments
python -m src.train

# Run unit and API tests
pytest -v

# Run lint checks
ruff check src tests data
```

The training implementation evaluates the configured candidate models
(Logistic Regression, Random Forest and XGBoost) using its configured
cross-validation and model-selection procedure. The selected model
pipeline is exported to `artifacts/model.joblib`.

### Launch the MLflow UI

Use the same tracking URI configured by the training code. If the
training code uses the local SQLite store shown below, start the UI
with:

``` bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
```

Open `http://127.0.0.1:5000` from a browser on the VM, or
`http://<BITS-VM-IP>:5000` from an authorized remote machine if the VM
network/firewall permits access.

Depending on the tracking configuration and completed runs, MLflow can
display:

-   Candidate model runs and parameters.
-   Cross-validation and held-out evaluation metrics.
-   Logged diagnostic plots and artifacts.
-   The registered model and its `@champion` alias, if model
    registration completed successfully.

**Tracking-store check:** The MLflow UI must use the same backend
tracking URI as `src/train.py`. If the training script uses a different
URI, replace the example command with that URI.

## 4. Run FastAPI Locally & Verify Endpoints

Start the API from the repository root with the virtual environment
activated:

``` bash
uvicorn src.serve:app --host 0.0.0.0 --port 8000
```

The API exposes these endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/live` | GET | Liveness check |
| `/health` | GET | Readiness/model-loaded check |
| `/predict` | POST | Heart disease prediction |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Interactive Swagger/OpenAPI UI |

### Quick curl verification

Run these commands in a second terminal while the API is running.

``` bash
# Liveness and readiness
curl -fsS http://127.0.0.1:8000/live
curl -fsS http://127.0.0.1:8000/health

# Example prediction request
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":58,"sex":1,"cp":4,"trestbps":150,"chol":270,"fbs":0,"restecg":2,"thalach":111,"exang":1,"oldpeak":0.8,"slope":1,"ca":0,"thal":7}'

# Example second prediction request
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":42,"sex":0,"cp":2,"trestbps":120,"chol":195,"fbs":0,"restecg":0,"thalach":168,"exang":0,"oldpeak":0.0,"slope":2,"ca":0,"thal":3}'

# Invalid input example; expected validation response is HTTP 422
curl -i -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":-10,"sex":1,"cp":4,"trestbps":150,"chol":270,"fbs":0,"restecg":2,"thalach":111,"exang":1,"oldpeak":0.8,"slope":1,"ca":0,"thal":7}'
```

These are example inputs for API testing, not medical advice or clinical
decision rules.

## 5. Docker Image Build & Smoke Test

### Build and export the image

The helper script is the preferred project command:

``` bash
chmod +x build_image.sh
SAVE_TAR=1 SMOKE_TEST=0 ./build_image.sh
```

This should build the configured API image and, when the script's
options are honored, export the image archive used by the BITS VM
recovery process. Confirm the actual image tag and archive path in
`build_image.sh`.

### Manual equivalent and standalone Docker smoke test

The following example assumes the image tag is `heart-disease-api:v1`
and the API listens on port `8000` inside the container.

``` bash
set -e

docker build -t heart-disease-api:v1 .

# Export image for Minikube/VM recovery
docker save heart-disease-api:v1 \
  -o /home/s2025aa05353/workspace/heart-disease-api-v1.tar

# Start API container
docker run -d --name heart-api \
  -p 8000:8000 heart-disease-api:v1

# Ensure cleanup happens even if a check fails
trap 'docker rm -f heart-api >/dev/null 2>&1 || true' EXIT

# Wait for readiness; fail if API does not become healthy
ready=0
for i in $(seq 1 20); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null; then
    echo "API is ready"
    ready=1
    break
  fi
  sleep 2
done

if [ "$ready" -ne 1 ]; then
  echo "API failed to become healthy"
  docker logs heart-api
  exit 1
fi

# Verify liveness and prediction
curl -fsS http://127.0.0.1:8000/live

curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":58,"sex":1,"cp":4,"trestbps":150,"chol":270,"fbs":0,"restecg":2,"thalach":111,"exang":1,"oldpeak":0.8,"slope":1,"ca":0,"thal":7}'

echo "Docker smoke tests passed"
```

If port `8000` is already in use, stop the existing process/container or
choose another host port and update the curl URLs accordingly.

## 6. Kubernetes Deployment on Minikube

### Option A — Automated recovery (`recover.sh`)

After the image archive has been created at the path expected by the
recovery script, run:

``` bash
chmod +x recover.sh
./recover.sh
```

The README's recovery workflow is intended to:

-   Create or verify the Python virtual environment and requirements.
-   Start Minikube using the Docker driver.
-   Load the saved Docker image archive and make the image available to
    Minikube.
-   Apply the API Deployment, Service and Prometheus manifests.
-   Wait for workload readiness.
-   Start or restore API and Prometheus port-forwards.
-   Start Grafana and the MLflow UI if configured in the script.
-   Run sample API predictions/smoke tests.

The exact actions, ports, background-process behavior and archive path
are defined by `recover.sh`; inspect that script if your environment
differs.

### Option B — Manual deployment

``` bash
# 1. Start Minikube
minikube start --driver=docker

# 2. Load the image archive into the local Docker daemon
docker load -i /home/s2025aa05353/workspace/heart-disease-api-v1.tar

# 3. Load the image into Minikube
minikube image load heart-disease-api:v1

# 4. Apply Kubernetes manifests
minikube kubectl -- apply -f k8s/deployment.yaml
minikube kubectl -- apply -f k8s/service.yaml
minikube kubectl -- apply -f k8s/prometheus.yaml

# 5. Restart the API deployment if an existing deployment needs the new image
minikube kubectl -- rollout restart deployment/heart-disease-api

# 6. Wait for pods to become Ready
minikube kubectl -- wait --for=condition=Ready pod \
  -l app=heart-disease-api --timeout=120s
minikube kubectl -- wait --for=condition=Ready pod \
  -l app=prometheus --timeout=120s

# 7. Inspect pods and services
minikube kubectl -- get pods,svc
```

### Port-forward services

Run these in separate terminal sessions, or manage them using your
recovery script:

``` bash
minikube kubectl -- port-forward --address 0.0.0.0 \
  svc/heart-disease-service 8000:80

minikube kubectl -- port-forward --address 0.0.0.0 \
  svc/prometheus 9090:9090
```

Keep each port-forward process running while accessing the corresponding
service. On a remote VM, ensure firewall/network rules permit access
only from trusted sources.

## 7. Prometheus & Grafana Monitoring

The FastAPI application exposes Prometheus metrics at `/metrics`.
Prometheus scrapes the configured API target, and Grafana queries
Prometheus to display monitoring panels.

### Start Grafana in Docker

If Grafana is not already started by `recover.sh`:

``` bash
docker run -d --name grafana \
  -p 3000:3000 \
  --add-host=host.docker.internal:host-gateway \
  grafana/grafana:11.1.0
```

If a container named `grafana` already exists, inspect or reuse it
instead of starting a duplicate.

### Configure Grafana

1.  Open Grafana at `http://127.0.0.1:3000` from the VM, or
    `http://<BITS-VM-IP>:3000` from an authorized remote machine.
2.  Sign in using the credentials configured for your Grafana container.
    A fresh default Grafana installation commonly prompts you to change
    the initial admin password.
3.  Navigate to **Connections → Data sources → Add data source →
    Prometheus**.
4.  Set the Prometheus URL to `http://172.17.0.1:9090` if that is the
    Docker bridge gateway verified on your BITS Rocky Linux VM.
5.  Alternatively, use `http://host.docker.internal:9090` only when the
    Grafana container has been started with the
    `host.docker.internal:host-gateway` mapping shown above.
6.  Do not use `http://localhost:9090` as the Prometheus URL inside the
    Grafana container: `localhost` would refer to the Grafana container
    itself.
7.  Save and test the data source. Then import
    `monitoring/grafana-dashboard.json` and select the Prometheus data
    source.

Use the actual Prometheus URL reachable from the Grafana container. The
Docker bridge gateway can vary by environment.

## 8. Troubleshooting Quick Checks

If a request to `http://127.0.0.1:8000/predict` returns
`RemoteDisconnected`, connection refused, or another connection error:

``` bash
# Check API port-forward logs, if recover.sh writes them here
tail -n 25 /tmp/api-pf.log

# Check API pods and restarts
minikube kubectl -- get pods -l app=heart-disease-api -o wide

# Inspect API container logs
minikube kubectl -- logs -l app=heart-disease-api --tail=40

# Check services
minikube kubectl -- get svc

# Check Minikube status
minikube status
```

If Grafana cannot connect to Prometheus:

-   Confirm Prometheus is running and its service is present.
-   Confirm the Prometheus port-forward is active.
-   Test the Prometheus URL from the Grafana container's network
    context.
-   Use the reachable host/bridge address, not `localhost` inside the
    container.

If the API container fails to start:

``` bash
docker ps -a
docker logs heart-api
```

## 9. GitHub Actions CI / CT / CD Workflows

The repository contains three separate GitHub Actions workflows.

| Workflow | Responsibility | Main actions |
|---|---|---|
| **CI — `ci.yml`** | Continuous Integration | Runs Ruff linting and pytest unit/API tests on configured pushes and pull requests. |
| **CT — `ct.yml`** | Continuous Training | After successful CI on `main` (or manual dispatch), prepares data, trains and validates a model, and uploads the `champion-model` artifact. |
| **CD — `cd.yml`** | Continuous Delivery | After successful CT on `main` (or manual dispatch), downloads the champion artifact for automatic runs, builds the Docker image, and smoke-tests `/health`, `/live`, and `/predict`. |

**Deployment boundary:** The CD workflow validates the Docker image in
GitHub Actions. It does not automatically publish the image to a
registry or deploy it to Kubernetes. The BITS Rocky Linux VM deployment
is performed separately using the image archive, Kubernetes manifests
and `recover.sh`.

## 10. Reproducibility & Important Notes

-   Use Python and package versions compatible with the saved model
    artifact. The training and API dependency files should remain
    consistent with the model's scikit-learn/joblib versions.
-   Keep `requirements-api.txt` limited to packages needed to load the
    model and serve the API.
-   The model artifact must exist at `artifacts/model.joblib` before
    building the API image.
-   The CT workflow uploads a model artifact from its training run;
    automatic CD downloads the artifact from the CT run that triggered
    it.
-   Manual CD uses the model artifact available in the checked-out
    repository commit.
-   Do not commit credentials, passwords, access tokens, or other
    secrets. Use GitHub Actions secrets for any future registry or
    deployment credentials.
-   The sample API payloads are for software testing only. Model
    predictions are not a medical diagnosis or a substitute for
    professional medical advice.

## Project Evidence

The `screenshots/` folder and the assignment report contains
selected evidence for:

-   Data acquisition and EDA outputs.
-   Model training, evaluation and MLflow experiment tracking.
-   Unit/API test results.
-   Successful GitHub Actions CI, CT and CD runs.
-   Docker image build and API smoke tests.
-   Kubernetes pods, services and deployment.
-   FastAPI Swagger prediction responses.
-   Prometheus targets and Grafana dashboard metrics.

## License / Academic Use

Prepared as an academic MLOps assignment for BITS Pilani WILP. Dataset
and third-party library terms remain applicable.
