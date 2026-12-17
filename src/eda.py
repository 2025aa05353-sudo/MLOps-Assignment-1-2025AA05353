"""
===============================================================================
File:        src/eda.py
Project:     Heart Disease Prediction MLOps Pipeline
Name:        Sheetal Prakash Baranwal
Student ID:  2025AA05353
Description: Performs Exploratory Data Analysis (EDA) on the cleaned Heart
             Disease dataset and exports summary statistics and diagnostic plots.
===============================================================================
"""
from pathlib import Path
import matplotlib
# Use non-interactive Agg backend so plots render cleanly without a display server
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def run_eda(
    data_path: Path = Path("data/processed/heart_disease_clean.csv"),
    fig_dir: Path = Path("reports/figures"),
) -> None:
    # Create output directory if needed and load the cleaned dataset
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)

    # Compute column data types, missing counts, and unique value counts, then save to CSV
    summary = pd.DataFrame({
        "dtype": df.dtypes,
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    })
    summary.to_csv(fig_dir / "eda_summary.csv")

    # Generate and save target class distribution plot (0 = absence, 1 = presence)
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="target", palette="Set2", hue="target", legend=False)
    ax.set_title("Heart Disease Target Distribution (0 = Absent, 1 = Present)")
    ax.set_xlabel("Diagnosis Class")
    ax.set_ylabel("Patient Count")
    plt.tight_layout()
    plt.savefig(fig_dir / "class_distribution.png", dpi=150)
    plt.close()

    # Generate and save histograms for continuous clinical features
    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    df[num_cols].hist(bins=18, figsize=(11, 7), edgecolor="black")
    plt.suptitle("Distribution of Continuous Clinical Features", y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_histograms.png", dpi=150)
    plt.close()

    # Generate and save pairwise correlation heatmap across numeric features
    plt.figure(figsize=(11, 9))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(fig_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Generate and save bar plot showing heart disease prevalence by chest pain type (cp)
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=df, x="cp", y="target", palette="viridis", hue="cp", legend=False)
    plt.title("Heart Disease Prevalence by Chest Pain Type (cp)")
    plt.xlabel("Chest Pain Type (1-4)")
    plt.ylabel("Proportion with Heart Disease")
    plt.tight_layout()
    plt.savefig(fig_dir / "cp_vs_target.png", dpi=150)
    plt.close()

    print(f"EDA plots exported to {fig_dir}")


if __name__ == "__main__":
    run_eda()
