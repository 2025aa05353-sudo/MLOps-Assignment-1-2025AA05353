"""
===============================================================================
File:        src/train.py
Project:     Heart Disease Prediction MLOps Pipeline
Name:        Sheetal Prakash Baranwal
Student ID:  2025AA05353
Description: Trains, tunes via stratified cross-validation, evaluates, and
             logs candidate Heart Disease classifiers in MLflow, exporting the
             best model as artifacts/model.joblib and registering @champion.
===============================================================================
"""
import hashlib
import os
from pathlib import Path

# Author label and default MLflow tracking user metadata for run attribution
AUTHOR_LABEL = "Sheetal Prakash Baranwal (Student ID : 2025AA05353)"
os.environ.setdefault("MLFLOW_TRACKING_USERNAME", AUTHOR_LABEL)

import joblib  # noqa: E402
import matplotlib  # noqa: E402

# Use non-interactive Agg backend so plots render cleanly without a display server
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src.features import ALL_FEATURES, build_preprocessor  # noqa: E402

# MLflow local SQLite tracking URI, experiment name, and registered model name
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "heart-disease-classification"
MODEL_NAME = "heart-disease-classifier"


def get_candidate_models():
    # Define candidate classifiers and their hyperparameter search grids
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [4, 6, 8]},
        ),
        "xgboost": (
            XGBClassifier(eval_metric="logloss", random_state=42),
            {"clf__n_estimators": [100, 150], "clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1]},
        ),
    }


def save_diagnostic_plots(estimator, X_test, y_test, out_dir: Path, prefix: str):
    # Ensure output directory exists and save ROC curve and confusion matrix figures
    out_dir.mkdir(parents=True, exist_ok=True)
    roc_path = out_dir / f"{prefix}_roc.png"
    cm_path = out_dir / f"{prefix}_cm.png"

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(estimator, X_test, y_test, ax=ax)
    ax.set_title(f"ROC Curve - {prefix}")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_estimator(estimator, X_test, y_test, ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {prefix}")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)

    return roc_path, cm_path


def train_and_track(data_path: Path = Path("data/processed/heart_disease_clean.csv")):
    # Configure MLflow tracking store and experiment
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load cleaned dataset, record dataset MD5 fingerprint, and split into train/test sets
    df = pd.read_csv(data_path)
    data_hash = hashlib.md5(data_path.read_bytes()).hexdigest()[:10]

    X = df[ALL_FEATURES]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Set up 5-fold stratified cross-validation and output directory for artifacts
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    artifact_dir = Path("artifacts")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    best_overall = {"cv_roc_auc": -1.0, "estimator": None, "run_id": None, "name": None}

    # Tune, evaluate, and log each candidate model in its own MLflow run
    for model_name, (clf, param_grid) in get_candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        search = GridSearchCV(
            pipe, param_grid=param_grid, cv=cv, scoring="roc_auc", n_jobs=-1
        )

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.set_tag("mlflow.user", AUTHOR_LABEL)
            mlflow.set_tag("author", "Sheetal Prakash Baranwal")
            mlflow.set_tag("student_id", "2025AA05353")

            search.fit(X_train, y_train)
            best_est = search.best_estimator_

            # Generate test predictions and probabilities for evaluation metrics
            y_pred = best_est.predict(X_test)
            y_prob = best_est.predict_proba(X_test)[:, 1]

            metrics = {
                "cv_roc_auc": float(search.best_score_),
                "test_accuracy": float(accuracy_score(y_test, y_pred)),
                "test_precision": float(precision_score(y_test, y_pred)),
                "test_recall": float(recall_score(y_test, y_pred)),
                "test_f1": float(f1_score(y_test, y_pred)),
                "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
            }

            # Log parameters, dataset hash, evaluation metrics, diagnostic plots, and model
            mlflow.log_param("model_family", model_name)
            mlflow.log_param("data_md5", data_hash)
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)

            roc_path, cm_path = save_diagnostic_plots(
                best_est, X_test, y_test, artifact_dir / "plots", model_name
            )
            mlflow.log_artifact(str(roc_path))
            mlflow.log_artifact(str(cm_path))
            mlflow.sklearn.log_model(best_est, artifact_path="model")

            print(
                f"[{model_name}] CV AUC={metrics['cv_roc_auc']:.4f} | "
                f"Test AUC={metrics['test_roc_auc']:.4f} | Acc={metrics['test_accuracy']:.4f} "
                f"| Created by: {AUTHOR_LABEL}"
            )

            # Update champion tracker if current model achieves higher CV ROC-AUC
            if metrics["cv_roc_auc"] > best_overall["cv_roc_auc"]:
                best_overall = {
                    "cv_roc_auc": metrics["cv_roc_auc"],
                    "estimator": best_est,
                    "run_id": run.info.run_id,
                    "name": model_name,
                }

    # Export best model artifact and register it with the @champion alias in MLflow
    model_file = artifact_dir / "model.joblib"
    joblib.dump(best_overall["estimator"], model_file)
    print(
        f"Exported champion ({best_overall['name']}, CV AUC={best_overall['cv_roc_auc']:.4f}) -> {model_file}"
    )

    client = MlflowClient()
    mv = mlflow.register_model(
        model_uri=f"runs:/{best_overall['run_id']}/model", name=MODEL_NAME
    )
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    print(f"Registered {MODEL_NAME} v{mv.version} with alias @champion")


if __name__ == "__main__":
    train_and_track()
