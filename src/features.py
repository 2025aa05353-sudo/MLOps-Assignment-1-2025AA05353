"""
===============================================================================
File:        src/features.py
Project:     Heart Disease Prediction MLOps Pipeline
Name:        Sheetal Prakash Baranwal
Student ID:  2025AA05353
Description: Defines feature schema groups and builds a scikit-learn
             ColumnTransformer preprocessing pipeline for imputing, scaling,
             and encoding Heart Disease clinical features.
===============================================================================
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Continuous numeric clinical measurement columns
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
# Discrete / categorical clinical attribute columns
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
# Full ordered list of input features expected by training and inference pipelines
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    # Fill missing numeric values using median and standardize feature scales
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    # Fill missing categorical values using most frequent category and one-hot encode
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    # Combine numeric and categorical pipelines into a single column transformer
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
