"""Tests for the Phase 1 training pipeline and leakage guards."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_pipeline,
    load_dataset,
    main,
    split_dataset,
    train_and_evaluate,
)


def _make_synthetic_df(n_rows: int = 40) -> pd.DataFrame:
    """Create a deterministic synthetic loan dataset with missing values."""
    rng = np.random.default_rng(42)
    statuses = ["Y" if i % 3 != 0 else "N" for i in range(n_rows)]
    df = pd.DataFrame(
        {
            "Loan_ID": [f"LP{1000 + i}" for i in range(n_rows)],
            "Gender": rng.choice(["Male", "Female", None], size=n_rows),
            "Married": rng.choice(["Yes", "No"], size=n_rows),
            "Dependents": rng.choice(["0", "1", "2", "3+", None], size=n_rows),
            "Education": rng.choice(["Graduate", "Not Graduate"], size=n_rows),
            "Self_Employed": rng.choice(["No", "Yes", None], size=n_rows),
            "ApplicantIncome": rng.integers(1500, 12000, size=n_rows).astype(float),
            "CoapplicantIncome": rng.integers(0, 4000, size=n_rows).astype(float),
            "LoanAmount": rng.choice([100.0, 120.0, 180.0, np.nan], size=n_rows),
            "Loan_Amount_Term": rng.choice([360.0, 180.0, np.nan], size=n_rows),
            "Credit_History": rng.choice([1.0, 0.0, np.nan], size=n_rows),
            "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], size=n_rows),
            "Loan_Status": statuses,
        }
    )
    return df


def test_load_dataset_validates_schema_and_maps_target(tmp_path):
    """load_dataset drops Loan_ID, keeps raw features, and maps Loan_Status to 0/1."""
    csv_path = tmp_path / "train.csv"
    _make_synthetic_df().to_csv(csv_path, index=False)

    X, y = load_dataset(csv_path)

    assert list(X.columns) == FEATURE_COLUMNS
    assert "Loan_ID" not in X.columns
    assert TARGET_COLUMN not in X.columns
    assert set(y.unique()).issubset({0, 1})


def test_load_dataset_rejects_missing_file(tmp_path):
    """load_dataset raises FileNotFoundError for missing CSV files."""
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_load_dataset_rejects_zero_byte_csv(tmp_path):
    """load_dataset raises ValueError on a 0-byte CSV."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Dataset is empty"):
        load_dataset(empty_csv)


def test_load_dataset_rejects_missing_columns(tmp_path):
    """load_dataset fails loudly when required columns are absent."""
    csv_path = tmp_path / "bad.csv"
    df = _make_synthetic_df().drop(columns=["Credit_History"])
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_dataset(csv_path)


def test_load_dataset_rejects_nan_and_unexpected_target_labels(tmp_path):
    """load_dataset rejects NaNs and target values outside {'Y', 'N'}."""
    nan_csv = tmp_path / "nan_target.csv"
    df_nan = _make_synthetic_df()
    df_nan.loc[0, "Loan_Status"] = None
    df_nan.to_csv(nan_csv, index=False)
    with pytest.raises(ValueError, match="Unexpected Loan_Status values"):
        load_dataset(nan_csv)

    bad_csv = tmp_path / "bad_target.csv"
    df_bad = _make_synthetic_df()
    df_bad.loc[0, "Loan_Status"] = "MAYBE"
    df_bad.to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Unexpected Loan_Status values"):
        load_dataset(bad_csv)


def test_load_dataset_rejects_non_numeric_feature_value(tmp_path):
    """load_dataset catches non-numeric strings in numeric columns upfront."""
    csv_path = tmp_path / "non_numeric.csv"
    df = _make_synthetic_df()
    df["ApplicantIncome"] = df["ApplicantIncome"].astype(object)
    df.loc[0, "ApplicantIncome"] = "invalid-income"
    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="non-numeric"):
        load_dataset(csv_path)


def test_split_before_fit_zero_leakage():
    """Numeric and categorical preprocessors fit only on training rows and ignore unseen categories."""
    df = _make_synthetic_df(50)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].map({"Y": 1, "N": 0})

    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=0.2, random_state=42
    )

    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert len(X_train) == 40
    assert len(X_test) == 10

    # Force X_train categorical mode and verify X_test outliers/missing/unseen do not leak.
    X_train_clean = X_train.copy()
    X_train_clean["Property_Area"] = "Rural"
    X_test_shifted = X_test.copy()
    X_test_shifted["ApplicantIncome"] = 9_999_999.0
    X_test_shifted["Property_Area"] = "UNSEEN_REGION"
    X_test_shifted.iloc[0, X_test_shifted.columns.get_loc("Gender")] = None
    X_test_shifted.iloc[1, X_test_shifted.columns.get_loc("Property_Area")] = None

    pipeline = build_pipeline(random_state=42)
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps.keys()) == ["preprocessor", "classifier"]

    pipeline.fit(X_train_clean, y_train)

    num_imputer = pipeline.named_steps["preprocessor"].named_transformers_["num"]
    expected_applicant_median = float(X_train_clean["ApplicantIncome"].median())
    applicant_idx = NUMERIC_FEATURES.index("ApplicantIncome")
    assert num_imputer.statistics_[applicant_idx] == pytest.approx(
        expected_applicant_median
    )

    cat_imputer = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["imputer"]
    )
    prop_idx = CATEGORICAL_FEATURES.index("Property_Area")
    assert cat_imputer.statistics_[prop_idx] == "Rural"

    preds = pipeline.predict(X_test_shifted)
    assert len(preds) == len(X_test_shifted)
    assert set(preds).issubset({0, 1})


def test_train_and_evaluate_rejects_invalid_split_params(tmp_path):
    """Invalid test_size or n_splits raise explicit ValueError."""
    csv_path = tmp_path / "train.csv"
    _make_synthetic_df(30).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="test_size"):
        train_and_evaluate(
            data_path=csv_path,
            model_path=tmp_path / "m.pkl",
            metrics_path=tmp_path / "m.json",
            test_size=1.0,
        )

    with pytest.raises(ValueError, match="n_splits"):
        train_and_evaluate(
            data_path=csv_path,
            model_path=tmp_path / "m.pkl",
            metrics_path=tmp_path / "m.json",
            n_splits=1,
        )

    with pytest.raises(ValueError, match="exceeds smallest training class count"):
        train_and_evaluate(
            data_path=csv_path,
            model_path=tmp_path / "m.pkl",
            metrics_path=tmp_path / "m.json",
            n_splits=20,
        )


def test_cli_main_prints_dynamic_fold_count_and_saves_artifacts(
    tmp_path, monkeypatch, capsys
):
    """CLI main() runs end-to-end on synthetic CSV and prints n_splits dynamically."""
    csv_path = tmp_path / "synth.csv"
    model_path = tmp_path / "out" / "pipeline.pkl"
    metrics_path = tmp_path / "out" / "metrics.json"
    _make_synthetic_df(60).to_csv(csv_path, index=False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--data",
            str(csv_path),
            "--model-out",
            str(model_path),
            "--metrics-out",
            str(metrics_path),
            "--n-splits",
            "3",
            "--seed",
            "7",
        ],
    )

    main()
    captured = capsys.readouterr()

    assert "3-fold CV accuracy (train only):" in captured.out
    assert "DummyClassifier (most_frequent) baseline:" in captured.out
    assert model_path.exists()
    assert metrics_path.exists()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["n_splits"] == 3
    assert saved["random_state"] == 7
    assert "train_majority_class_share" in saved


def test_train_and_evaluate_creates_pipeline_and_metrics_on_real_csv(tmp_path):
    """Full run on the repo CSV produces a working Pipeline and consistent metrics JSON."""
    data_path = PROJECT_ROOT / "data" / "train_u6lujuX_CVtuZ9i.csv"
    model_path = tmp_path / "pipeline.pkl"
    metrics_path = tmp_path / "pipeline_metrics.json"

    metrics = train_and_evaluate(
        data_path=data_path,
        model_path=model_path,
        metrics_path=metrics_path,
        random_state=42,
    )

    assert model_path.exists()
    assert metrics_path.exists()

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == metrics
    assert metrics["train_samples"] == 491
    assert metrics["test_samples"] == 123
    assert len(metrics["cv_scores"]) == 5
    assert 0.5 <= metrics["cv_accuracy_mean"] <= 1.0
    assert 0.65 <= metrics["dummy_cv_accuracy_mean"] <= 0.72
    assert 0.65 <= metrics["dummy_test_accuracy"] <= 0.72
    assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) == set(FEATURE_COLUMNS)

    loaded_pipeline = joblib.load(model_path)
    df_real = pd.read_csv(data_path)
    rows_with_missing_cats = df_real[df_real["Gender"].isna()].drop(
        columns=["Loan_ID", "Loan_Status"]
    ).iloc[:3]
    probs = loaded_pipeline.predict_proba(rows_with_missing_cats)
    assert probs.shape == (3, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
