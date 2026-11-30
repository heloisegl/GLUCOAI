"""Run final checks and record readiness without masking a blocked recommendation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
import hashlib
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as M
import preprocessing as P
from ai_lab.validation import feature_support_violations, validate_recommendation
from genetic_algorithm import GAConfig
from recommendation import (
    NoValidRecommendationError,
    _genetic_feature_columns,
    _historical_reference,
    _training_template_plan,
    build_wide_input,
    load_artifacts,
    recommend,
)

OUTPUT = ROOT / "ai_lab/final_validation.json"
COVERAGE_OUTPUT = ROOT / "ai_lab/test_coverage_report.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fitness_plot_integrity(report: dict | None) -> dict:
    if report is None:
        return {"passed": False, "reason": "demo report missing"}
    if report.get("status") != "completed":
        no_plot_expected = (
            report.get("status") == "blocked_no_supported_recommendation"
            and report.get("fitness_plot") is None
        )
        return {
            "plot_expected": False,
            "no_plot_for_blocked_run": no_plot_expected,
            "passed": no_plot_expected,
        }
    plot_path = Path(report.get("fitness_plot", ""))
    if not plot_path.is_absolute():
        plot_path = ROOT / plot_path
    exists = plot_path.is_file()
    run_id_matches = report.get("fitness_plot_run_id") == report.get("run_id")
    hash_matches = (
        exists
        and report.get("fitness_plot_sha256") == _sha256(plot_path)
    )
    return {
        "path": str(plot_path),
        "exists": exists,
        "run_id_matches": run_id_matches,
        "sha256_matches_report": hash_matches,
        "fitness_history_entries": len(report.get("fitness_history", [])),
        "passed": exists and run_id_matches and hash_matches
        and bool(report.get("fitness_history")),
    }


def _write_mlp_test_plot() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    data_dir = ROOT / "data/processed/model_ready/wide"
    x_test = pd.read_csv(data_dir / "X_test.csv").clip(lower=-5.0, upper=5.0)
    y_test = pd.read_csv(data_dir / "y_test.csv")["target_d9_gl_mean"].to_numpy(dtype=float)
    model, _ = load_artifacts()
    model.eval()
    with torch.no_grad():
        predictions = model(M._to_tensor(x_test)).cpu().numpy()
    output = ROOT / "ai_lab/mlp_test_predictions.png"
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, predictions, alpha=0.85)
    lower = float(min(y_test.min(), predictions.min()))
    upper = float(max(y_test.max(), predictions.max()))
    plt.plot([lower, upper], [lower, upper], "--", color="#64748b", label="y = x")
    plt.xlabel("Observed D9 mean glucose (mg/dL)")
    plt.ylabel("MLP prediction (mg/dL)")
    plt.title(f"Held-out test set (n={len(y_test)}); not used for GA")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()
    return {
        "path": str(output.relative_to(ROOT)),
        "test_participants": len(y_test),
        "source": "stored held-out X_test/y_test and saved wide MLP",
        "clinical_interpretation": "not clinical evidence",
    }


def _run(command: list[str], label: str) -> dict:
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    return {
        "name": label,
        "command": " ".join(command),
        "return_code": completed.returncode,
        "passed": completed.returncode == 0,
        "stdout": completed.stdout[-12000:],
        "stderr": completed.stderr[-4000:],
    }


def _compatibility_checks() -> dict:
    model_path = ROOT / "models/wide_mlp.pt"
    config = json.loads(model_path.with_suffix(".json").read_text())
    metric_data = json.loads((ROOT / "models/wide_mlp_metrics.json").read_text())
    preprocessing_config = json.loads((ROOT / "data/processed/config.json").read_text())
    expected = json.loads(
        (ROOT / "data/processed/model_ready/wide/feature_columns.json").read_text()
    )
    model, prep = load_artifacts(
        model_path, ROOT / "data/processed/model_ready/wide/preprocessor.pkl"
    )
    first_linear = next(layer for layer in model.net if isinstance(layer, M.nn.Linear))
    splits = json.loads((ROOT / "data/processed/splits.json").read_text())
    split_sets = {name: set(values) for name, values in splits.items()}
    participant_disjoint = all(
        not (split_sets[left] & split_sets[right])
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test"))
    )
    matrices = {
        name: pd.read_csv(ROOT / f"data/processed/model_ready/wide/X_{name}.csv")
        for name in ("train", "valid", "test")
    }
    matrix_columns_match = all(list(frame.columns) == expected for frame in matrices.values())
    stored_train = matrices["train"].clip(lower=-5.0, upper=5.0)
    train_raw = pd.read_csv(ROOT / "data/processed/dataset_wide.csv")
    train_raw = train_raw.loc[train_raw["participant_id"].isin(split_sets["train"])]
    transformed_train = prep.transform(train_raw, clip=5.0)
    train_preprocessor_reproduces = (
        list(transformed_train.columns) == expected
        and np.allclose(
            transformed_train.to_numpy(dtype=float),
            stored_train.to_numpy(dtype=float),
            atol=1e-6,
        )
    )

    daily = pd.read_csv(ROOT / "data/processed/daily_features.csv")
    participants = pd.read_csv(ROOT / "data/processed/participants.csv")
    wide = pd.read_csv(ROOT / "data/processed/dataset_wide.csv")
    parity_pid = min(split_sets["train"])
    history = daily.loc[
        (daily["participant_id"] == parity_pid) & daily["day"].between(1, 6)
    ]
    observed_future = daily.loc[
        (daily["participant_id"] == parity_pid) & daily["day"].isin((7, 8, 9)),
        ["day", *P.BEHAVIOR_FEATURES],
    ]
    profile = participants.loc[participants["participant_id"] == parity_pid].iloc[0]
    reconstructed = build_wide_input(history, profile, observed_future)
    original = wide.loc[wide["participant_id"] == parity_pid].iloc[0]
    compare_columns = [column for column in expected if column in reconstructed.columns]
    parity_matches = np.allclose(
        reconstructed.iloc[0][compare_columns].to_numpy(dtype=float),
        original[compare_columns].to_numpy(dtype=float),
        equal_nan=True,
        atol=1e-8,
    )
    no_target_features = not any(
        column.startswith("target_") or re.match(r"^d[789]_(gl_|tir|tar|tbr)", column)
        for column in expected
    )
    first_layer_matches = first_linear.in_features == len(expected) == model.n_features
    clipping_matches = (
        config.get("input_clip") == metric_data["training"].get("input_clip") == 5.0
        and model.input_clip == 5.0
    )
    preprocessing_is_prospective = (
        preprocessing_config.get("calibration_days") == list(P.INPUT_DAYS)
        and preprocessing_config.get("temporal_policy")
        == "calibrate, impute, and interpolate using D1-D6 only"
        and metric_data.get("preprocessing", {}).get("calibration_days")
        == list(P.INPUT_DAYS)
        and metric_data.get("preprocessing", {}).get("temporal_policy")
        == preprocessing_config.get("temporal_policy")
    )
    checks = {
        "expected_feature_count": len(expected),
        "model_input_count": model.n_features,
        "first_linear_input_count": first_linear.in_features,
        "feature_columns_match_all_matrices": matrix_columns_match,
        "first_layer_and_model_match_feature_count": first_layer_matches,
        "preprocessor_feature_order_matches": list(prep.feature_cols) == expected,
        "stored_train_reproduced_by_preprocessor_and_clip": bool(train_preprocessor_reproduces),
        "wide_feature_construction_matches_preprocessing": bool(parity_matches),
        "parity_participant_id": int(parity_pid),
        "parity_check_uses_observed_D7_D9_only_for_reconstruction": True,
        "target_and_future_glucose_excluded_from_model_features": no_target_features,
        "participant_splits_disjoint": participant_disjoint,
        "metric_report_says_test_not_used_for_tuning": metric_data.get("test_used_for_tuning") is False,
        "input_clipping_consistent_at_5": clipping_matches,
        "preprocessing_history_calibration_is_as_of_D1_D6": preprocessing_is_prospective,
        "split_participant_counts": {
            name: len(split_sets[name]) for name in ("train", "valid", "test")
        },
    }
    checks["passed"] = all(
        value is True
        for key, value in checks.items()
        if key
        in {
            "feature_columns_match_all_matrices",
            "first_layer_and_model_match_feature_count",
            "preprocessor_feature_order_matches",
            "stored_train_reproduced_by_preprocessor_and_clip",
            "wide_feature_construction_matches_preprocessing",
            "target_and_future_glucose_excluded_from_model_features",
            "participant_splits_disjoint",
            "metric_report_says_test_not_used_for_tuning",
            "input_clipping_consistent_at_5",
            "preprocessing_history_calibration_is_as_of_D1_D6",
        }
    )
    return checks


def _frames_match(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if list(left.columns) != list(right.columns) or left.shape != right.shape:
        return False
    def normalize_text(value) -> str:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return "<NA>"
        if isinstance(value, str) and value == "":
            return "<NA>"
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return pd.Timestamp(value).date().isoformat()
        return str(value)

    for column in left.columns:
        left_values, right_values = left[column], right[column]
        if pd.api.types.is_numeric_dtype(left_values) and pd.api.types.is_numeric_dtype(
            right_values
        ):
            if not np.allclose(
                left_values.to_numpy(dtype=float),
                right_values.to_numpy(dtype=float),
                rtol=1e-10,
                atol=1e-10,
                equal_nan=True,
            ):
                return False
        else:
            left_text = left_values.astype(object).map(normalize_text)
            right_text = right_values.astype(object).map(normalize_text)
            if not left_text.equals(right_text):
                return False
    return True


def _verify_cgmacros_provenance() -> dict:
    raw_dir = ROOT / "data/raw/cgmacros-1.0.0"
    processed_dir = ROOT / "data/processed"
    raw_files = P.find_participant_files(raw_dir)
    participants = pd.read_csv(processed_dir / "participants.csv")
    quality = pd.read_csv(processed_dir / "quality_report.csv")
    splits = json.loads((processed_dir / "splits.json").read_text())
    config = json.loads((processed_dir / "config.json").read_text())
    expected_ids = set(raw_files)
    processed_ids = set(participants["participant_id"].astype(int))
    quality_by_id = quality.set_index("participant_id")
    source_row_counts_match = all(
        participant_id in quality_by_id.index
        and int(quality_by_id.loc[participant_id, "raw_rows"])
        == len(pd.read_csv(path))
        for participant_id, path in raw_files.items()
    )
    raw_ids_match = expected_ids == processed_ids
    row_split_ids = set().union(*(set(values) for values in splits.values()))
    eligible_ids = set(
        participants.loc[participants["eligible"], "participant_id"].astype(int)
    )

    with tempfile.TemporaryDirectory(prefix="cgmacros-source-rebuild-") as temp_dir:
        rebuilt = P.run_pipeline(
            raw_dir,
            Path(temp_dir) / "processed",
            glucose_source=config["glucose_source"],
            day_mode=config["day_mode"],
            min_coverage=float(config["min_coverage"]),
            seed=int(config["seed"]),
            scaler=config["scaler"],
            verbose=False,
            calibration_days=tuple(config["calibration_days"]),
        )
        current = {
            "daily": pd.read_csv(processed_dir / "daily_features.csv"),
            "participants": participants,
            "wide": pd.read_csv(processed_dir / "dataset_wide.csv"),
            "quality": quality,
        }
        rebuilt_frames = {
            "daily": rebuilt["daily"],
            "participants": rebuilt["participants"],
            "wide": rebuilt["wide"],
            "quality": rebuilt["quality"],
        }
        outputs_match = {
            name: _frames_match(current[name], rebuilt_frames[name])
            for name in current
        }
        rebuilt_minute_rows = len(rebuilt["minute"])
        current_minute_rows = sum(
            len(chunk)
            for chunk in pd.read_csv(
                processed_dir / "minute_clean.csv.gz", chunksize=100_000
            )
        )

    passed = (
        raw_dir.is_dir()
        and len(raw_files) == 45
        and raw_ids_match
        and source_row_counts_match
        and row_split_ids == eligible_ids
        and all(outputs_match.values())
        and current_minute_rows == rebuilt_minute_rows
        and config.get("calibration_days") == list(P.INPUT_DAYS)
    )
    return {
        "source_directory": str(raw_dir.relative_to(ROOT)),
        "source_participant_csv_count": len(raw_files),
        "processed_participant_count": len(participants),
        "processed_unique_participant_ids": len(processed_ids),
        "eligible_participant_count": int(participants["eligible"].sum()),
        "source_ids_equal_processed_ids": raw_ids_match,
        "source_csv_row_counts_match_quality_report": source_row_counts_match,
        "split_ids_equal_eligible_processed_ids": row_split_ids == eligible_ids,
        "fresh_rebuild_outputs_match": outputs_match,
        "current_minute_rows": current_minute_rows,
        "fresh_rebuild_minute_rows": rebuilt_minute_rows,
        "temporal_calibration_days": config.get("calibration_days"),
        "synthetic_data_used_for_project_model_or_demo": False,
        "synthetic_quadratic_ga_experiment_is_separate": True,
        "synthetic_test_fixtures_are_not_project_result_data": True,
        "passed": passed,
    }


def _run_test_coverage() -> dict:
    data_dir = ROOT / "data/processed"
    splits = json.loads((data_dir / "splits.json").read_text())
    train_ids = [int(value) for value in splits["train"]]
    test_ids = sorted(int(value) for value in splits["test"])
    daily = pd.read_csv(data_dir / "daily_features.csv")
    participants = pd.read_csv(data_dir / "participants.csv")
    wide = pd.read_csv(data_dir / "dataset_wide.csv")
    training = wide.loc[wide["participant_id"].isin(train_ids)].copy()
    model, preprocessor = load_artifacts()
    rows = []
    for participant_id in test_ids:
        history = daily.loc[
            (daily["participant_id"] == participant_id)
            & daily["day"].between(1, 6)
        ].copy()
        profile_rows = participants.loc[
            participants["participant_id"] == participant_id
        ]
        if len(profile_rows) != 1:
            raise ValueError(f"Expected one profile for participant {participant_id}")
        try:
            result = recommend(
                history,
                profile_rows.iloc[0],
                model,
                preprocessor,
                training_wide=training,
                training_participant_ids=train_ids,
                config=GAConfig(seed=42),
            )
        except NoValidRecommendationError as error:
            rows.append({
                "participant_id": participant_id,
                "status": "blocked",
                "reason": str(error),
                "baseline_prediction_mg_dl": None,
                "best_prediction_mg_dl": None,
                "predicted_difference_mg_dl": None,
                "baseline_valid": error.baseline_valid,
                "valid_candidates_seen": error.valid_candidates_seen,
                "support_valid_training_templates": error.support_diagnostics.get(
                    "support_valid_template_count", 0
                ),
                "out_of_support_features": error.out_of_support_features,
            })
            continue
        rows.append({
            "participant_id": participant_id,
            "status": "supported",
            "reason": None,
            "baseline_prediction_mg_dl": result.baseline_prediction,
            "best_prediction_mg_dl": result.recommended_prediction,
            "predicted_difference_mg_dl": result.predicted_change,
            "baseline_valid": True,
            "support_valid_training_templates": result.support_diagnostics[
                "support_valid_template_count"
            ],
            "baseline_source_training_participant_id": (
                result.baseline_source_participant_id
            ),
            "best_source_training_participant_id": (
                result.recommended_source_participant_id
            ),
            "out_of_support_features": [],
        })
    supported_count = sum(row["status"] == "supported" for row in rows)
    report = {
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "participants_in_test_split": len(test_ids),
        "supported_participants": supported_count,
        "blocked_participants": len(rows) - supported_count,
        "history_days_used": [1, 2, 3, 4, 5, 6],
        "test_future_outcomes_used_for_selection": False,
        "candidate_source": "complete D7-D9 trajectories from training participants",
        "algorithm_parameters": {
            "population_size": GAConfig().population_size,
            "generations": GAConfig().generations,
            "crossover_rate": GAConfig().crossover_rate,
            "mutation_rate": GAConfig().mutation_rate,
        },
        "participants": rows,
        "interpretation": (
            "Coverage is descriptive for the held-out test participants; blocked cases "
            "remain blocked and no support rule was relaxed. Predictions are not clinical effects."
        ),
    }
    COVERAGE_OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def _enumerate_supported_templates(participant_id: int = 19) -> dict:
    data_dir = ROOT / "data/processed"
    splits = json.loads((data_dir / "splits.json").read_text())
    train_ids = [int(value) for value in splits["train"]]
    daily = pd.read_csv(data_dir / "daily_features.csv")
    participants = pd.read_csv(data_dir / "participants.csv")
    wide = pd.read_csv(data_dir / "dataset_wide.csv")
    training = wide.loc[wide["participant_id"].isin(train_ids)].copy()
    history = daily.loc[
        (daily["participant_id"] == participant_id) & daily["day"].between(1, 6)
    ].copy()
    profile_rows = participants.loc[
        participants["participant_id"] == participant_id
    ]
    if participant_id not in {int(value) for value in splits["test"]}:
        raise ValueError("Exhaustive enumeration requires a held-out test participant")
    if len(history) != 6 or len(profile_rows) != 1:
        raise ValueError("Exhaustive enumeration requires exactly D1-D6 and one profile")

    model, preprocessor = load_artifacts()
    feature_cols = list(preprocessor.feature_cols)
    training_scaled = preprocessor.transform(training, clip=None)
    genetic_cols = _genetic_feature_columns(feature_cols)
    fixed_cols = [column for column in feature_cols if column not in genetic_cols]
    candidates = []
    candidate_plans = []
    donor_ids = []
    reference = _historical_reference(history)
    for _, donor in training.sort_values("participant_id").iterrows():
        try:
            plan = _training_template_plan(donor, reference)
            validate_recommendation(plan, 0.0, 0.0)
            frame = build_wide_input(history, profile_rows.iloc[0], plan)
            if set(feature_cols) - set(frame.columns):
                continue
            for column in feature_cols:
                frame[column] = pd.to_numeric(frame[column], errors="raise")
            transformed = preprocessor.transform(frame, clip=None)
            if (
                list(transformed.columns) != feature_cols
                or not np.isfinite(transformed.to_numpy(dtype=float)).all()
            ):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        candidates.append(frame)
        candidate_plans.append(plan)
        donor_ids.append(int(donor["participant_id"]))
    if not candidates:
        raise ValueError("No complete training templates could be enumerated")

    raw_inputs = pd.concat(candidates, ignore_index=True)
    scaled_inputs = preprocessor.transform(raw_inputs, clip=None)
    genetic_violations = feature_support_violations(
        scaled_inputs, training_scaled, genetic_cols
    )
    fixed_violations = feature_support_violations(
        scaled_inputs, training_scaled, fixed_cols
    ) if fixed_cols else [[] for _ in candidates]
    supported = [
        index for index, (genetic, fixed) in enumerate(
            zip(genetic_violations, fixed_violations)
        )
        if not genetic and not fixed
    ]
    if not supported:
        raise ValueError("No candidate passed the existing feature-wise support filter")
    supported_inputs = raw_inputs.iloc[supported].reset_index(drop=True)
    predictions = M.predict(
        model,
        supported_inputs,
        preprocessor,
        clip=getattr(model, "input_clip", None),
    )
    target_lower = float(training["target_d9_gl_mean"].min())
    target_upper = float(training["target_d9_gl_mean"].max())
    valid = [
        offset for offset, prediction in enumerate(predictions)
        if math.isfinite(float(prediction))
        and 0 <= float(prediction) <= target_upper
        and float(prediction) >= target_lower
    ]
    if not valid:
        raise ValueError("No supported trajectory had a finite in-range prediction")

    context_cols = [
        feature for feature in feature_cols
        if feature.startswith("hist_") or feature in P.BIO_FEATURES
    ]
    if context_cols:
        training_context_by_id = {
            int(participant_id): np.asarray(context, dtype=float)
            for participant_id, context in zip(
                training["participant_id"],
                training_scaled.loc[:, context_cols].to_numpy(dtype=float),
            )
        }
        recipient_context = scaled_inputs.iloc[0][context_cols].to_numpy(dtype=float)
        distances = {
            index: float(np.sqrt(np.mean(np.square(
                training_context_by_id[donor_ids[index]] - recipient_context
            ))))
            for index in supported
        }
        baseline_original_index = min(supported, key=distances.__getitem__)
    else:
        baseline_original_index = supported[0]
    best_offset = min(valid, key=lambda offset: float(predictions[offset]))
    best_original_index = supported[best_offset]
    exact_minimum = float(predictions[best_offset])
    return {
        "status": "completed",
        "participant_id": participant_id,
        "participant_split": "test",
        "history_days_used": [1, 2, 3, 4, 5, 6],
        "test_future_outcomes_used_for_selection": False,
        "source": "training participants only",
        "candidate_templates_constructed": len(candidates),
        "candidate_templates_with_featurewise_support": len(supported),
        "candidate_templates_with_valid_prediction": len(valid),
        "minimum_predicted_d9_glucose_mg_dl": exact_minimum,
        "minimum_template_training_participant_id": donor_ids[best_original_index],
        "support_valid_baseline_training_participant_id": donor_ids[
            baseline_original_index
        ],
        "baseline_prediction_mg_dl": float(
            predictions[supported.index(baseline_original_index)]
        ),
        "enumerated_valid_templates": [
            {
                "training_participant_id": donor_ids[supported[offset]],
                "predicted_d9_glucose_mg_dl": float(predictions[offset]),
            }
            for offset in valid
        ],
        "interpretation": (
            "Exhaustive minimum over trajectories passing the current support and "
            "prediction filters; validation only, not a clinical effect."
        ),
    }


def _run_demo_and_repeat() -> dict:
    demo_command = [
        sys.executable,
        "run_demo.py",
        "--participant-id",
        "19",
        "--seed",
        "42",
    ]
    first = _run(demo_command, "prospective_demo")
    stored_report_path = ROOT / "ai_lab/demo_report.json"
    demo_report = (
        json.loads(stored_report_path.read_text()) if stored_report_path.is_file() else None
    )
    first_plot_integrity = _fitness_plot_integrity(demo_report)
    with tempfile.TemporaryDirectory(prefix="cgmacros-validation-") as temp_dir:
        report_path = Path(temp_dir) / "repeat-demo.json"
        plot_path = Path(temp_dir) / "repeat-plot.png"
        repeat = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; import run_demo; "
                    f"raise SystemExit(run_demo.run(19, 42, Path({str(report_path)!r}), "
                    f"Path({str(plot_path)!r})))"
                ),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        repeat_report = (
            json.loads(report_path.read_text()) if report_path.is_file() else None
        )
        repeat_plot_integrity = _fitness_plot_integrity(repeat_report)
        repeat_result = {
            "return_code": repeat.returncode,
            "report": repeat_report,
            "fitness_plot_integrity": repeat_plot_integrity,
            "stdout": repeat.stdout[-4000:],
            "stderr": repeat.stderr[-2000:],
        }
    blocked = (
        demo_report is not None
        and demo_report.get("status") == "blocked_no_supported_recommendation"
        and demo_report.get("recommendation_available") is False
    )
    repeat_fields = (
        (
            "status",
            "participant_id",
            "history_days_used",
            "strategy",
            "baseline_source_training_participant_id",
            "recommended_source_training_participant_id",
            "baseline_prediction_mg_dl",
            "recommended_prediction_mg_dl",
            "predicted_change_mg_dl",
            "baseline_plan",
            "recommended_plan",
            "fitness_history",
        )
        if demo_report and demo_report.get("status") == "completed"
        else (
            "status",
            "participant_id",
            "history_days_used",
            "reason",
            "rejected_candidates",
            "out_of_support_features",
        )
    )
    repeat_matches = bool(
        demo_report is not None
        and repeat_report is not None
        and all(demo_report.get(key) == repeat_report.get(key) for key in repeat_fields)
    )
    expected_return_code = (
        0 if demo_report and demo_report.get("status") == "completed" else 3
    )
    demo_execution_passed = (
        demo_report is not None
        and repeat_report is not None
        and first["return_code"] == expected_return_code
        and repeat.returncode == expected_return_code
        and repeat_matches
        and first_plot_integrity["passed"]
        and repeat_plot_integrity["passed"]
    )
    return {
        "first_run": first,
        "first_fitness_plot_integrity": first_plot_integrity,
        "repeat_run": repeat_result,
        "current_demo_report": demo_report,
        "blocked_for_unsupported_candidates": blocked,
        "same_seed_reproduced_result": repeat_matches,
        "fitness_plots_match_their_run_reports": (
            first_plot_integrity["passed"] and repeat_plot_integrity["passed"]
        ),
        "demonstration_execution_passed": bool(demo_execution_passed),
        "recommendation_approved": bool(
            demo_report is not None and demo_report.get("status") == "completed"
        ),
    }


def _run_seed_robustness() -> dict:
    data_dir = ROOT / "data/processed"
    splits = json.loads((data_dir / "splits.json").read_text())
    train_ids = [int(value) for value in splits["train"]]
    participant_id = 19
    if participant_id not in {int(value) for value in splits["test"]}:
        raise ValueError("Seed robustness participant 19 must remain in the test split")
    daily = pd.read_csv(data_dir / "daily_features.csv")
    participants = pd.read_csv(data_dir / "participants.csv")
    wide = pd.read_csv(data_dir / "dataset_wide.csv")
    training = wide.loc[wide["participant_id"].isin(train_ids)].copy()
    history = daily.loc[
        (daily["participant_id"] == participant_id) & daily["day"].between(1, 6)
    ].copy()
    profile_rows = participants.loc[
        participants["participant_id"] == participant_id
    ]
    if len(history) != 6 or len(profile_rows) != 1:
        raise ValueError("Seed robustness requires exactly D1-D6 and one profile")
    model, preprocessor = load_artifacts()

    def run_seed(seed: int) -> dict:
        result = recommend(
            history,
            profile_rows.iloc[0],
            model,
            preprocessor,
            training_wide=training,
            training_participant_ids=train_ids,
            config=GAConfig(seed=seed),
        )
        return {
            "seed": seed,
            "baseline_prediction_mg_dl": result.baseline_prediction,
            "best_candidate_prediction_mg_dl": result.recommended_prediction,
            "predicted_difference_mg_dl": result.predicted_change,
            "final_best_fitness": result.ga_result.best_fitness,
            "final_mean_fitness": result.ga_result.history[-1]["mean_fitness"],
            "baseline_training_template_id": result.baseline_source_participant_id,
            "best_training_template_id": result.recommended_source_participant_id,
            "generations_run": result.ga_result.generations_run,
            "invalid_ga_evaluations": result.ga_result.invalid_solutions,
            "feature_support_violations": result.rejected_candidates[
                "outside_training_feature_support"
            ],
            "fixed_context_violations": result.rejected_candidates[
                "outside_training_fixed_context_support"
            ],
            "prediction_rejections": sum(
                result.rejected_candidates[key]
                for key in (
                    "nonfinite_prediction",
                    "negative_prediction",
                    "outside_training_target_range",
                )
            ),
            "support_valid_training_templates": result.support_diagnostics[
                "support_valid_template_count"
            ],
            "plan": result.recommended_plan.round(8).to_dict(orient="records"),
            "fitness_history": result.ga_result.history,
        }

    seeds = [7, 17, 42, 99, 123]
    runs = [run_seed(seed) for seed in seeds]
    repeated = run_seed(42)
    deterministic_fields = (
        "baseline_prediction_mg_dl",
        "best_candidate_prediction_mg_dl",
        "predicted_difference_mg_dl",
        "final_best_fitness",
        "final_mean_fitness",
        "baseline_training_template_id",
        "best_training_template_id",
        "generations_run",
        "invalid_ga_evaluations",
        "feature_support_violations",
        "fixed_context_violations",
        "prediction_rejections",
        "support_valid_training_templates",
        "plan",
        "fitness_history",
    )
    same_seed_reproduced = all(
        runs[2][key] == repeated[key] for key in deterministic_fields
    )
    plans = {
        json.dumps(run["plan"], sort_keys=True)
        for run in runs
    }
    predictions = [run["best_candidate_prediction_mg_dl"] for run in runs]
    return {
        "participant_id": participant_id,
        "participant_split": "test",
        "history_days_used": [1, 2, 3, 4, 5, 6],
        "test_future_outcomes_used_for_selection": False,
        "candidate_source": "D7-D9 observed behavior trajectories from training participants only",
        "seeds": seeds,
        "same_seed_repeat": repeated,
        "same_seed_reproduced_result": same_seed_reproduced,
        "unique_plan_count_across_seeds": len(plans),
        "best_prediction_range_mg_dl": [
            float(min(predictions)),
            float(max(predictions)),
        ],
        "early_stopped_runs": sum(
            run["generations_run"] < GAConfig().generations for run in runs
        ),
        "runs": runs,
        "interpretation": (
            "Seed stability in this five-seed experiment is not an efficacy estimate; "
            "early stopping and the small observational template library remain limitations."
        ),
    }


def run() -> int:
    run_id = uuid4().hex
    generated_at = datetime.now(timezone.utc).isoformat()
    checks = []
    checks.append(
        _run(
            [sys.executable, "-m", "ai_lab.pattern_support"],
            "training_donor_pattern_experiment",
        )
    )
    demo = _run_demo_and_repeat()
    seed_robustness = _run_seed_robustness()
    provenance = _verify_cgmacros_provenance()
    coverage = _run_test_coverage()
    exhaustive = _enumerate_supported_templates(19)
    exhaustive["seed_comparison"] = [
        {
            "seed": run["seed"],
            "best_training_template_id": run["best_training_template_id"],
            "best_prediction_mg_dl": run["best_candidate_prediction_mg_dl"],
            "matches_exact_enumerated_minimum": math.isclose(
                run["best_candidate_prediction_mg_dl"],
                exhaustive["minimum_predicted_d9_glucose_mg_dl"],
                rel_tol=0.0,
                abs_tol=1e-10,
            ),
        }
        for run in seed_robustness["runs"]
    ]
    exhaustive["seeds_finding_exact_minimum"] = sum(
        row["matches_exact_enumerated_minimum"]
        for row in exhaustive["seed_comparison"]
    )
    checks.append({
        "name": "canonical_CGMacros_data_provenance",
        "passed": provenance["passed"],
        "details": provenance,
    })
    checks.append({
        "name": "held_out_test_participant_coverage",
        "passed": (
            coverage["status"] == "completed"
            and coverage["participants_in_test_split"] == 9
            and len(coverage["participants"]) == 9
        ),
        "details": {
            "supported_participants": coverage["supported_participants"],
            "blocked_participants": coverage["blocked_participants"],
            "report": str(COVERAGE_OUTPUT.relative_to(ROOT)),
        },
    })
    checks.append({
        "name": "exhaustive_training_template_comparison",
        "passed": len(exhaustive["seed_comparison"]) == 5,
        "details": {
            "supported_templates": exhaustive[
                "candidate_templates_with_featurewise_support"
            ],
            "exact_minimum": exhaustive[
                "minimum_predicted_d9_glucose_mg_dl"
            ],
            "seeds_finding_exact_minimum": exhaustive[
                "seeds_finding_exact_minimum"
            ],
        },
    })
    checks.append(_run([sys.executable, "-m", "ai_lab.run_tests"], "ai_lab_tests"))
    checks.append(_run([sys.executable, "tests/test_model.py"], "model_sanity_tests"))
    checks.append(_run([sys.executable, "tools/check_outputs.py"], "processed_data_checker"))
    compatibility = _compatibility_checks()

    checker_stdout = next(
        (result["stdout"] for result in checks if result["name"] == "processed_data_checker"),
        "",
    )
    warning_count = sum(line.startswith("[AVISO") for line in checker_stdout.splitlines())
    compatibility["data_checker_warning_count"] = warning_count
    mlp_test_plot = _write_mlp_test_plot()
    historical_path = ROOT / "ai_lab/historical_seed_runs.json"
    historical = json.loads(historical_path.read_text())
    execution_passed = (
        all(check["passed"] for check in checks)
        and compatibility["passed"]
        and demo["demonstration_execution_passed"]
        and seed_robustness["same_seed_reproduced_result"]
        and provenance["passed"]
        and coverage["status"] == "completed"
        and len(coverage["participants"]) == 9
        and len(exhaustive["seed_comparison"]) == 5
    )
    recommendation_blocked = demo["blocked_for_unsupported_candidates"]
    status = (
        "blocked_recommendation_ood"
        if execution_passed and recommendation_blocked
        else "passed"
        if execution_passed and demo["recommendation_approved"]
        else "not_approved"
    )
    report = {
        "status": status,
        "run_id": run_id,
        "generated_at_utc": generated_at,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "execution_checks_passed": execution_passed,
        "recommendation_approved": demo["recommendation_approved"],
        "demo": demo,
        "seed_robustness": seed_robustness,
        "test_coverage": coverage,
        "exhaustive_training_template_comparison": exhaustive,
        "data_provenance": provenance,
        "checks": checks,
        "compatibility": compatibility,
        "mlp_actual_vs_predicted_plot": mlp_test_plot,
        "artifact_versions": {
            "model_path": "models/wide_mlp.pt",
            "model_sha256": _sha256(ROOT / "models/wide_mlp.pt"),
            "model_config_sha256": _sha256(ROOT / "models/wide_mlp.json"),
            "preprocessor_path": "data/processed/model_ready/wide/preprocessor.pkl",
            "preprocessor_sha256": _sha256(
                ROOT / "data/processed/model_ready/wide/preprocessor.pkl"
            ),
        },
        "training_pattern_experiment": json.loads(
            (ROOT / "ai_lab/pattern_support_report.json").read_text()
        ),
        "historical_seed_runs": {
            "artifact": "ai_lab/historical_seed_runs.json",
            "status": historical["status"],
            "runs": historical["runs"],
            "aggregate": historical["aggregate"],
            "invalidated_reason": historical["invalidated_reason"],
        },
        "test_results": json.loads((ROOT / "ai_lab/report.json").read_text())
        if (ROOT / "ai_lab/report.json").is_file()
        else None,
        "model_metrics": json.loads((ROOT / "models/wide_mlp_metrics.json").read_text()),
        "limitations": [
            "Exact featurewise training min/max support is a conservative screening rule, not a clinical boundary.",
            "The demonstration baseline is the nearest support-valid training trajectory, not the participant's personal historical baseline.",
            "The historical seed predictions are invalidated for OOD and for the pre-as-of-D6 preprocessing pipeline.",
            "The demo remains blocked for participants without complete historical inputs or supported templates.",
            "Predicted differences do not establish clinical benefit or causality.",
            "The model was evaluated on only nine held-out participants; the demo is not efficacy evaluation.",
        ],
    }
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False))
    from ai_lab.dashboard import render
    render()
    report["dashboard"] = {
        "path": "ai_lab/dashboard.html",
        "generated_from_this_validation_run": True,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False))
    render()
    print(f"Final validation report: {OUTPUT.relative_to(ROOT)}")
    print(f"Status: {status}")
    print(f"Execution checks passed: {execution_passed}")
    print(f"Recommendation approved: {demo['recommendation_approved']}")
    return 0 if execution_passed else 1


if __name__ == "__main__":
    raise SystemExit(run())
