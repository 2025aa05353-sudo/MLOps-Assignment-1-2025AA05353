"""Generate Exploratory Data Analysis (EDA) summaries and figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def run_eda(
    data_path: Path = Path("data/processed/heart_disease_clean.csv"),
    fig_dir: Path = Path("reports/figures"),
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)

    summary = pd.DataFrame({
        "dtype": df.dtypes,
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    })
    summary.to_csv(fig_dir / "eda_summary.csv")

    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="target", palette="Set2", hue="target", legend=False)
    ax.set_title("Heart Disease Target Distribution (0 = Absent, 1 = Present)")
    ax.set_xlabel("Diagnosis Class")
    ax.set_ylabel("Patient Count")
    plt.tight_layout()
    plt.savefig(fig_dir / "class_distribution.png", dpi=150)
    plt.close()

    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    df[num_cols].hist(bins=18, figsize=(11, 7), edgecolor="black")
    plt.suptitle("Distribution of Continuous Clinical Features", y=1.02)
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_histograms.png", dpi=150)
    plt.close()

    plt.figure(figsize=(11, 9))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(fig_dir / "correlation_heatmap.png", dpi=150)
    plt.close()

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
