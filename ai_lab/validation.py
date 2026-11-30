"""Reusable input, model-interface, prediction, and recommendation checks."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

import preprocessing as P


def validate_feature_frame(frame: pd.DataFrame, required_features: Sequence[str],
                           *, allow_missing_values: bool = True) -> dict[str, int]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Feature input must be a non-empty pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("Feature input contains duplicate column names")
    missing_columns = sorted(set(required_features) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required features: {missing_columns}")
    values = frame.loc[:, list(required_features)].apply(pd.to_numeric, errors="raise")
    array = values.to_numpy(dtype=float)
    if np.isinf(array).any():
        raise ValueError("Feature input contains infinite values")
    missing_values = int(np.isnan(array).sum())
    if missing_values and not allow_missing_values:
        raise ValueError(f"Feature input contains {missing_values} missing values")
    return {"rows": len(frame), "features": len(required_features), "missing_values": missing_values}


def validate_model_bundle(model, preprocessor, expected_features: Sequence[str] | None = None) -> None:
    columns = list(getattr(preprocessor, "feature_cols", []))
    if not columns:
        raise ValueError("Preprocessor has no feature_cols")
    if expected_features is not None and columns != list(expected_features):
        raise ValueError("Preprocessor feature names/order differ from the expected model features")
    n_features = getattr(model, "n_features", None)
    if n_features is not None and n_features != len(columns):
        raise ValueError(f"Model expects {n_features} features, preprocessor provides {len(columns)}")


def validate_predictions(predictions, expected_count: int) -> np.ndarray:
    values = np.asarray(predictions, dtype=float)
    if values.shape != (expected_count,):
        raise ValueError(f"Expected {expected_count} scalar predictions, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Predictions contain non-finite values")
    return values


def feature_support_violations(
    candidates: pd.DataFrame,
    training_reference: pd.DataFrame,
    features: Sequence[str],
) -> list[list[str]]:
    """Return per-row feature names outside the exact observed training min/max."""
    if candidates.empty:
        raise ValueError("Candidate feature frame must not be empty")
    if training_reference.empty:
        raise ValueError("Training feature reference must not be empty")
    missing = sorted(set(features) - set(candidates.columns))
    missing_training = sorted(set(features) - set(training_reference.columns))
    if missing or missing_training:
        raise ValueError(
            f"Support check missing columns: candidates={missing}, training={missing_training}"
        )
    candidate_values = candidates.loc[:, list(features)].apply(pd.to_numeric, errors="raise")
    training_values = training_reference.loc[:, list(features)].apply(pd.to_numeric, errors="raise")
    candidate_array = candidate_values.to_numpy(dtype=float)
    training_array = training_values.to_numpy(dtype=float)
    if not np.isfinite(candidate_array).all() or not np.isfinite(training_array).all():
        raise ValueError("Support check requires finite candidate and training features")
    lower = training_array.min(axis=0)
    upper = training_array.max(axis=0)
    outside = (candidate_array < lower) | (candidate_array > upper)
    return [
        [feature for feature, violates in zip(features, row) if violates]
        for row in outside
    ]


def feature_support_diagnostics(
    candidates: pd.DataFrame,
    training_reference: pd.DataFrame,
    features: Sequence[str],
    *,
    scaler=None,
    scaler_features: Sequence[str] | None = None,
    categories: dict[str, str] | None = None,
    affected_genes: dict[str, list[str]] | None = None,
) -> dict:
    """Summarize feature-wise support rates and distances in raw and standardized units."""
    if candidates.empty or training_reference.empty:
        raise ValueError("Support diagnostics require candidates and training rows")
    missing = sorted(
        (set(features) - set(candidates.columns))
        | (set(features) - set(training_reference.columns))
    )
    if missing:
        raise ValueError(f"Support diagnostics missing features: {missing}")
    candidate_values = candidates.loc[:, list(features)].to_numpy(dtype=float)
    training_values = training_reference.loc[:, list(features)].to_numpy(dtype=float)
    if not np.isfinite(candidate_values).all() or not np.isfinite(training_values).all():
        raise ValueError("Support diagnostics require finite transformed values")

    lower = training_values.min(axis=0)
    upper = training_values.max(axis=0)
    distances = np.maximum(lower - candidate_values, 0) + np.maximum(
        candidate_values - upper, 0
    )
    scaler_params = {}
    if scaler is not None:
        scaler_columns = getattr(scaler, "feature_names_in_", None)
        if scaler_columns is None:
            scaler_columns = scaler_features
        scale_values = getattr(scaler, "scale_", None)
        mean_values = getattr(scaler, "mean_", None)
        if scaler_columns is None or scale_values is None or mean_values is None:
            raise ValueError("Scaler feature names, scale_, and mean_ are required for raw-unit diagnostics")
        if len(scaler_columns) != len(scale_values) or len(scaler_columns) != len(mean_values):
            raise ValueError("Scaler feature names do not match its fitted parameter count")
        scaler_params = {
            name: (float(scale_values[index]), float(mean_values[index]))
            for index, name in enumerate(scaler_columns)
        }
        missing_scaler_features = sorted(set(features) - set(scaler_params))
        if missing_scaler_features:
            raise ValueError(
                f"Scaler has no fitted parameters for diagnostic features: {missing_scaler_features}"
            )

    entries = []
    for index, feature in enumerate(features):
        scale, mean = scaler_params.get(feature, (1.0, 0.0))
        feature_distances = distances[:, index]
        outside = feature_distances > 0
        train_min_raw = float(lower[index] * scale + mean)
        train_max_raw = float(upper[index] * scale + mean)
        candidate_min_raw = float(candidate_values[:, index].min() * scale + mean)
        candidate_max_raw = float(candidate_values[:, index].max() * scale + mean)
        entries.append({
            "feature": feature,
            "category": (categories or {}).get(feature, "unclassified"),
            "affected_genes": (affected_genes or {}).get(feature, []),
            "training_min_raw_approx": train_min_raw,
            "training_max_raw_approx": train_max_raw,
            "candidate_min_raw_approx": candidate_min_raw,
            "candidate_max_raw_approx": candidate_max_raw,
            "evaluations": len(candidates),
            "violations": int(outside.sum()),
            "violation_percent": float(100 * outside.mean()),
            "max_distance_outside_raw_approx": float(feature_distances.max() * scale),
            "mean_distance_when_outside_raw_approx": (
                float(feature_distances[outside].mean() * scale) if outside.any() else 0.0
            ),
            "max_distance_outside_standardized": float(feature_distances.max()),
        })
    entries.sort(
        key=lambda item: (
            -item["violations"],
            -item["max_distance_outside_raw_approx"],
            item["feature"],
        )
    )
    return {
        "candidate_evaluations": len(candidates),
        "feature_count": len(features),
        "features_with_violations": sum(entry["violations"] > 0 for entry in entries),
        "evaluations_with_any_violation": int((distances > 0).any(axis=1).sum()),
        "features": entries,
        "distance_note": (
            "Distances are approximate raw feature units reconstructed from standardized "
            "values and the fitted scaler; standardized distances are reported separately."
            if scaler is not None
            else "Distances use the input feature units; no scaler was supplied."
        ),
    }


def joint_support_diagnostics(
    candidates: pd.DataFrame,
    training_reference: pd.DataFrame,
    feature_sets: dict[str, Sequence[str]],
) -> dict[str, dict]:
    """Compare nearest RMS distances with leave-one-out training distances.

    This is a descriptive heuristic. It is not a calibrated probability or guarantee
    that a candidate is in-distribution.
    """
    if len(training_reference) < 3:
        raise ValueError("At least three training rows are required for joint support checks")
    results = {}
    for name, features in feature_sets.items():
        if not features:
            continue
        training_values = training_reference.loc[:, list(features)].to_numpy(dtype=float)
        candidate_values = candidates.loc[:, list(features)].to_numpy(dtype=float)
        if not np.isfinite(training_values).all() or not np.isfinite(candidate_values).all():
            raise ValueError(f"Joint support inputs for {name} must be finite")
        training_distances = np.sqrt(
            np.mean(
                np.square(training_values[:, None, :] - training_values[None, :, :]),
                axis=2,
            )
        )
        np.fill_diagonal(training_distances, np.inf)
        leave_one_out = training_distances.min(axis=1)
        candidate_distances = np.sqrt(
            np.mean(
                np.square(candidate_values[:, None, :] - training_values[None, :, :]),
                axis=2,
            )
        ).min(axis=1)
        threshold = float(np.quantile(leave_one_out, 0.95))
        results[name] = {
            "feature_count": len(features),
            "training_rows": len(training_reference),
            "training_leave_one_out_rms_q95": threshold,
            "candidate_nearest_rms_min": float(candidate_distances.min()),
            "candidate_nearest_rms_max": float(candidate_distances.max()),
            "candidates_above_training_q95": int((candidate_distances > threshold).sum()),
            "candidate_count": len(candidates),
            "interpretation": "exploratory_distance_heuristic_not_an_acceptance_guarantee",
        }
    return results


def validate_recommendation(plan: pd.DataFrame, prediction: float, baseline_prediction: float) -> None:
    required = {"day", *P.BEHAVIOR_FEATURES}
    missing = sorted(required - set(plan.columns))
    if missing:
        raise ValueError(f"Recommendation plan is missing columns: {missing}")
    if len(plan) != 3 or set(plan["day"].astype(int)) != {7, 8, 9} or plan["day"].duplicated().any():
        raise ValueError("Recommendation must contain exactly one row for each of D7, D8, and D9")
    values = plan[list(P.BEHAVIOR_FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Recommendation plan contains non-finite behavior values")
    if not np.isfinite([prediction, baseline_prediction]).all():
        raise ValueError("Recommendation predictions must be finite")
    for _, row in plan.iterrows():
        if row["n_snacks"] < 0 or row["n_meals"] < row["n_snacks"]:
            raise ValueError("Recommendation has inconsistent meal counts")
        if not float(row["n_snacks"]).is_integer() or not float(row["n_meals"]).is_integer():
            raise ValueError("Recommendation meal counts must be integers")
        if (row[list(P.BEHAVIOR_FEATURES)] < 0).any():
            raise ValueError("Recommendation behavior values must not be negative")
        if row["n_snacks"] == 0:
            if any(row[f"snack_{n}"] != 0 for n in P.NUTRIENTS):
                raise ValueError("Snack nutrients must be zero when n_snacks is zero")
        elif row["snack_calories"] <= 0:
            raise ValueError("Snack calories must be positive when n_snacks is positive")
        for nutrient in P.NUTRIENTS:
            total_column = "cal_total" if nutrient == "calories" else f"{nutrient}_total"
            meal_sum = sum(float(row[f"{meal}_{nutrient}"]) for meal in (*P.MEAL_TYPES, P.SNACK))
            if not np.isclose(float(row[total_column]), meal_sum, rtol=1e-7, atol=1e-7):
                raise ValueError(f"{total_column} does not equal the sum of meal features")
        for meal in P.MEAL_TYPES:
            if not 0 <= row[f"{meal}_hour"] < 24:
                raise ValueError(f"{meal}_hour must be in [0, 24)")
        if not row["breakfast_hour"] <= row["lunch_hour"] <= row["dinner_hour"]:
            raise ValueError("Recommendation meal times are not chronological")
