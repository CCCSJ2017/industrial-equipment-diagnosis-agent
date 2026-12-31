from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


FEATURE_COLUMNS = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)


def _prepare_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    target = "Machine failure"
    missing = set(FEATURE_COLUMNS + (target,)) - set(frame.columns)
    if missing:
        raise ValueError(f"AI4I file is missing columns: {sorted(missing)}")
    features = pd.get_dummies(frame[list(FEATURE_COLUMNS)], columns=["Type"], dtype=float)
    features = features.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    labels = pd.to_numeric(frame[target], errors="raise").astype(int)
    if labels.nunique() < 2:
        raise ValueError("AI4I target must contain both classes")
    return features, labels


def _threshold_at_best_f1(y_true: pd.Series, probabilities: np.ndarray) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, probabilities >= threshold, zero_division=0) for threshold in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def _metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = probabilities >= threshold
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "threshold": float(threshold),
        "positive_rate": float(np.mean(predictions)),
    }


def evaluate_ai4i(
    data_path: Path,
    output_dir: Path,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate sensor-based failure risk on the public AI4I dataset.

    The split is chronological by UID. The model never uses failure-mode
    columns or the target itself as a feature.
    """

    frame = pd.read_csv(data_path)
    if "UID" in frame.columns:
        frame = frame.sort_values("UID").reset_index(drop=True)
    features, labels = _prepare_frame(frame)
    first_cut = int(len(frame) * 0.70)
    second_cut = int(len(frame) * 0.85)
    x_train, x_val, x_test = features.iloc[:first_cut], features.iloc[first_cut:second_cut], features.iloc[second_cut:]
    y_train, y_val, y_test = labels.iloc[:first_cut], labels.iloc[first_cut:second_cut], labels.iloc[second_cut:]

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
    }
    rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        validation_probability = model.predict_proba(x_val)[:, 1]
        threshold = _threshold_at_best_f1(y_val, validation_probability)
        test_probability = model.predict_proba(x_test)[:, 1]
        metrics = _metrics(y_test, test_probability, threshold)
        rows.append(
            {
                "model": name,
                "split": "chronological_test",
                "train_rows": len(x_train),
                "validation_rows": len(x_val),
                "test_rows": len(x_test),
                **metrics,
            }
        )
        predictions.append(
            pd.DataFrame(
                {
                    "uid": frame.iloc[second_cut:]["UID"].to_numpy() if "UID" in frame else np.arange(len(x_test)),
                    "model": name,
                    "actual_failure": y_test.to_numpy(),
                    "failure_probability": test_probability,
                    "predicted_failure": (test_probability >= threshold).astype(int),
                    "threshold": threshold,
                }
            )
        )
    metrics_frame = pd.DataFrame(rows).sort_values("average_precision", ascending=False).reset_index(drop=True)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_frame.to_csv(output_dir / "public_sensor_metrics.csv", index=False)
    prediction_frame.to_csv(output_dir / "public_sensor_predictions.csv", index=False)
    summary = {
        "dataset": "UCI AI4I 2020 Predictive Maintenance Dataset",
        "rows": int(len(frame)),
        "positive_failure_rate": float(labels.mean()),
        "best_model": str(metrics_frame.iloc[0]["model"]),
        "best_test_average_precision": float(metrics_frame.iloc[0]["average_precision"]),
        "best_test_roc_auc": float(metrics_frame.iloc[0]["roc_auc"]),
        "best_test_f1": float(metrics_frame.iloc[0]["f1"]),
        "split": "70% chronological train, 15% validation, 15% test",
    }
    (output_dir / "public_sensor_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
