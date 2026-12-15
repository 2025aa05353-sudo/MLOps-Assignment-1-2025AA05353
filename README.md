# Heart Disease Prediction - End-to-End MLOps Pipeline

**Author:** Sheetal Prakash Baranwal (Student ID : 2025AA05353)
**Course:** MLOps (AIMLCZG523) - BITS Pilani WILP

## Project Overview
End-to-end MLOps pipeline for binary heart disease classification using the UCI Heart Disease (Cleveland) dataset, covering data cleaning, EDA, scikit-learn preprocessing, MLflow experiment tracking and `@champion` model registration, FastAPI inference (`/live`, `/health`, `/predict`, `/metrics`), GitHub Actions CI, Docker containerization, Kubernetes deployment, and Prometheus/Grafana monitoring.

## 1. MLflow Experiment Tracking & Model Registry
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python data/download_data.py
python -m src.train
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
```
Open `http://localhost:5000` to inspect candidate runs, CV/test metrics, diagnostic plots, and the `@champion` registered model.

## 2. Run FastAPI Locally & Test `/predict`
```bash
uvicorn src.serve:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/live
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"age":58,"sex":1,"cp":4,"trestbps":150,"chol":270,"fbs":0,"restecg":2,"thalach":111,"exang":1,"oldpeak":0.8,"slope":1,"ca":0,"thal":7}'
```

## 3. Build, Transfer & Load Docker Image into Minikube (Rocky Linux 9.6)
```bash
docker build -t heart-disease-api:v1 .
docker run --rm -d --name heart-api -p 8000:8000 heart-disease-api:v1
curl http://localhost:8000/health
docker rm -f heart-api

# If built on another machine, save, transfer, and load:
# docker save heart-disease-api:v1 -o heart-disease-api-v1.tar
# scp heart-disease-api-v1.tar <user>@<bits-host>:~/
# docker load -i heart-disease-api-v1.tar

minikube start --driver=docker
minikube image load heart-disease-api:v1
```

## 4. Deploy to Kubernetes & Access LoadBalancer Service
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl get pods,svc

# Expose the LoadBalancer service on Minikube:
minikube service heart-disease-service --url
```

## 5. Install Prometheus & Grafana and Import Dashboard
Deploy Prometheus in-cluster (using the scrape config in `monitoring/prometheus.yml`):
```bash
kubectl apply -f k8s/prometheus.yaml
kubectl port-forward --address 0.0.0.0 svc/prometheus 9090:9090 &
```
Run Grafana on Rocky Linux 9.6 (or install natively via Rocky Linux packages):
```bash
docker run -d --name grafana -p 3000:3000 --add-host=host.docker.internal:host-gateway grafana/grafana:11.1.0
```
1. Open `http://<bits-host>:3000` (default credentials: `admin` / `admin`).
2. Add **Prometheus** as a data source (`http://host.docker.internal:9090` or `http://<rocky-linux-host-ip>:9090` when port-forwarded on `0.0.0.0:9090` or exposed via NodePort; avoid `http://localhost:9090` inside the Grafana container).
3. Go to **Dashboards -> New -> Import**, upload `monitoring/grafana-dashboard.json`, choose the Prometheus data source, and save.
