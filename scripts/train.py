"""Reproducible training pipeline for the Loan Predictor Random Forest model.

Splits a held-out test set before any preprocessing, cross-validation, or
estimator fitting occurs so reported CV and test metrics remain leak-free.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "train_u6lujuX_CVtuZ9i.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "pipeline.pkl"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "pipeline_metrics.json"

TARGET_COLUMN = "Loan_Status"
TARGET_MAP = {"Y": 1, "N": 0}

NUMERIC_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]
CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_dataset(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load loan training CSV, validate schema/labels, and return (X, y)."""
    try:
        df = pd.read_csv(data_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Dataset is empty") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV dataset: {exc}") from exc

    if df.empty:
        raise ValueError("Dataset is empty")

    required = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    raw_target = df[TARGET_COLUMN]
    if raw_target.isna().any():
        raise ValueError("Unexpected Loan_Status values: contains missing values")

    unexpected_labels = set(raw_target.unique()) - set(TARGET_MAP)
    if unexpected_labels:
        raise ValueError(
            f"Unexpected Loan_Status values: {sorted(map(str, unexpected_labels))}"
        )

    X = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        try:
            X[col] = pd.to_numeric(X[col], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {col} contains non-numeric values") from exc
        if not np.isfinite(X[col].dropna()).all():
            raise ValueError(f"Column {col} contains non-finite values")

    y = raw_target.map(TARGET_MAP).astype(int)
    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split before fitting any transformer or model."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1")

    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Build a single leak-free preprocessing + RandomForest Pipeline."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.2,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train the pipeline on training rows only, evaluate CV and test metrics, and save artifacts."""
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2")

    X, y = load_dataset(Path(data_path))
    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=test_size, random_state=random_state
    )

    min_train_class_count = int(y_train.value_counts().min()) if y_train.nunique() == 2 else 0
    if min_train_class_count < n_splits:
        raise ValueError(
            f"n_splits={n_splits} exceeds smallest training class count ({min_train_class_count})"
        )
    if y_test.nunique() < 2:
        raise ValueError("Test split must contain both classes to evaluate ROC AUC")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    cv_pipeline = build_pipeline(random_state=random_state)
    cv_scores = cross_val_score(cv_pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    dummy = DummyClassifier(strategy="most_frequent")
    dummy_cv_scores = cross_val_score(
        dummy, X_train, y_train, cv=cv, scoring="accuracy"
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)
    dummy.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    dummy_pred = dummy.predict(X_test)

    train_pos_share = float(y_train.mean())
    train_majority_share = max(train_pos_share, 1.0 - train_pos_share)

    metrics: dict[str, Any] = {
        "sklearn_version": sklearn.__version__,
        "random_state": random_state,
        "test_size": test_size,
        "n_splits": n_splits,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_majority_class_share": train_majority_share,
        "cv_scores": [float(s) for s in cv_scores],
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "dummy_cv_accuracy_mean": float(dummy_cv_scores.mean()),
        "dummy_test_accuracy": float(accuracy_score(y_test, dummy_pred)),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "feature_columns": FEATURE_COLUMNS,
        "model_artifact": Path(model_path).name,
    }

    model_out = Path(model_path)
    metrics_out = Path(metrics_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_out)
    metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse CLI overrides for dataset and artifact locations."""
    parser = argparse.ArgumentParser(description="Train Loan Predictor Pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Run training from CLI and print leak-free evaluation summary."""
    args = parse_args()
    metrics = train_and_evaluate(
        data_path=args.data,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
        n_splits=args.n_splits,
        random_state=args.seed,
    )
    print(
        f"Train samples: {metrics['train_samples']} | "
        f"Held-out test samples: {metrics['test_samples']}"
    )
    print(
        f"{metrics['n_splits']}-fold CV accuracy (train only): "
        f"{metrics['cv_accuracy_mean']:.4f} +/- {metrics['cv_accuracy_std']:.4f}"
    )
    print(
        f"DummyClassifier (most_frequent) baseline: "
        f"CV={metrics['dummy_cv_accuracy_mean']:.4f}, "
        f"test={metrics['dummy_test_accuracy']:.4f}"
    )
    print(f"Held-out test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Saved pipeline: {args.model_out}")
    print(f"Saved metrics: {args.metrics_out}")


if __name__ == "__main__":
    main()
