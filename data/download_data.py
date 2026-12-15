"""Fetch and clean the UCI Heart Disease (Cleveland) dataset while preserving NaNs."""
from pathlib import Path
import urllib.request
import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def download_and_clean(output_dir: Path = Path("data")) -> Path:
    raw_dir = output_dir / "raw"
    proc_dir = output_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / "processed.cleveland.data"
    if not raw_path.exists():
        urllib.request.urlretrieve(UCI_URL, raw_path)

    df = pd.read_csv(raw_path, names=COLUMNS, na_values="?")
    df["target"] = (df["target"] > 0).astype(int)

    clean_path = proc_dir / "heart_disease_clean.csv"
    df.to_csv(clean_path, index=False)
    missing_counts = df.isna().sum().to_dict()
    print(f"Saved cleaned dataset -> {clean_path} | shape={df.shape} | missing={missing_counts}")
    return clean_path


if __name__ == "__main__":
    download_and_clean()