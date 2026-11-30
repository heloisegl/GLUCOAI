"""End-to-end prospective demonstration using a held-out participant's D1-D6 only."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DEFAULT_DEMO_PARTICIPANT_ID = 19

from ai_lab.validation import validate_recommendation
from genetic_algorithm import GAConfig
from recommendation import (
    MODEL_PATH,
    PREPROCESSOR_PATH,
    NoValidRecommendationError,
    load_artifacts,
    recommend,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def run(participant_id: int | None = None, seed: int = 42,
        report_path: Path = ROOT / "ai_lab/demo_report.json",
        plot_path: Path = ROOT / "ai_lab/fitness_history.png") -> int:
    run_id = uuid4().hex
    started_at = datetime.now(timezone.utc).isoformat()
    model_path, preprocessor_path = ROOT / MODEL_PATH, ROOT / PREPROCESSOR_PATH
    if not model_path.is_file():
        print(
            f"DEMO INDISPONÍVEL: modelo wide ausente ({model_path}). "
            "Execute `.venv/bin/python -m ai_lab.train_wide_model` primeiro."
        )
        return 2

    daily = pd.read_csv(ROOT / "data/processed/daily_features.csv")
    participants = pd.read_csv(ROOT / "data/processed/participants.csv")
    splits = json.loads((ROOT / "data/processed/splits.json").read_text())
    train_ids = [int(value) for value in splits["train"]]
    test_ids = [int(value) for value in splits["test"]]
    wide = pd.read_csv(ROOT / "data/processed/dataset_wide.csv")
    wide = wide.loc[wide["participant_id"].isin(train_ids)].copy()
    if participant_id is None:
        if DEFAULT_DEMO_PARTICIPANT_ID not in test_ids:
            raise ValueError(
                f"Default demo participant {DEFAULT_DEMO_PARTICIPANT_ID} is not in the test split"
            )
        participant_id = DEFAULT_DEMO_PARTICIPANT_ID
    participant_id = int(participant_id)
    if participant_id not in set(participants.loc[participants["eligible"], "participant_id"]):
        raise ValueError(f"Participant {participant_id} is not eligible")

    history = daily[
        (daily["participant_id"] == participant_id) & daily["day"].between(1, 6)
    ].copy()
    profile_rows = participants.loc[participants["participant_id"] == participant_id]
    if len(profile_rows) != 1:
        raise ValueError("Expected exactly one participant profile")

    model, prep = load_artifacts(model_path, preprocessor_path)
    config = GAConfig(seed=seed)
    try:
        result = recommend(
            history,
            profile_rows.iloc[0],
            model,
            prep,
            training_wide=wide,
            training_participant_ids=train_ids,
            config=config,
        )
    except NoValidRecommendationError as exc:
        history_blocked = bool(
            exc.support_diagnostics.get("history_input_blocked", False)
        )
        report = {
            "status": "blocked_no_supported_recommendation",
            "run_id": run_id,
            "started_at_utc": started_at,
            "participant_id": participant_id,
            "participant_split": "test" if participant_id in test_ids else "other eligible",
            "history_days_used": [1, 2, 3, 4, 5, 6],
            "test_future_outcomes_used_for_selection": False,
            "seed": seed,
            "model_artifacts": {
                "model_path": str(model_path.relative_to(ROOT)),
                "model_sha256": _sha256(model_path),
                "preprocessor_path": str(preprocessor_path.relative_to(ROOT)),
                "preprocessor_sha256": _sha256(preprocessor_path),
            },
            "recommendation_available": False,
            "reason": str(exc),
            "rejected_candidates": exc.rejected_candidates,
            "out_of_support_features": exc.out_of_support_features,
            "valid_candidates_seen": exc.valid_candidates_seen,
            "baseline_valid": exc.baseline_valid,
            "candidate_classification": {
                "chromosome_bounds_and_types": (
                    "not_run"
                    if exc.support_diagnostics.get("candidate_evaluations", 0) == 0
                    else "validated_by_genetic_algorithm"
                ),
                "plan_internal_consistency": (
                    "not_run"
                    if exc.support_diagnostics.get("candidate_evaluations", 0) == 0
                    else "derived totals/count dependencies preserved"
                ),
                "empirical_training_support": (
                    "not_evaluated" if history_blocked else "rejected"
                ),
                "prediction_validity": "not_evaluated",
                "selected_by_ga": False,
                "baseline_empirical_support": (
                    "not_evaluated" if history_blocked else "rejected"
                ),
            },
            "support_diagnostics": exc.support_diagnostics,
            "fitness_plot": None,
            "historical_fitness_plot": (
                "ai_lab/fitness_history_ood_historical.png"
                if (ROOT / "ai_lab/fitness_history_ood_historical.png").is_file()
                else None
            ),
            "interpretation": (
                "No plan or prediction is presented: "
                + (
                    "the historical input is incomplete or internally inconsistent."
                    if history_blocked
                    else "no candidate/baseline passed empirical training support."
                )
                + " Predictions are not clinical evidence."
            ),
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(f"DEMO BLOQUEADA: nenhum plano com suporte válido para o participante {participant_id}.")
        print(report["reason"])
        print(f"Rejected candidates: {report['rejected_candidates']}")
        print(f"Demo report: {report_path}")
        return 3
    validate_recommendation(
        result.recommended_plan, result.recommended_prediction, result.baseline_prediction
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fitness_history = [
        {
            "generation": int(row["generation"]),
            "best_fitness": float(row["best_fitness"]),
            "mean_fitness": float(row["mean_fitness"]),
            "invalid_solutions": int(row["invalid_solutions"]),
            "diversity": float(row["diversity"]),
        }
        for row in result.ga_result.history
    ]
    generations = [row["generation"] for row in fitness_history]
    best = [row["best_fitness"] for row in fitness_history]
    mean = [row["mean_fitness"] for row in fitness_history]
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(generations, best, label="Best fitness")
    plt.plot(generations, mean, label="Mean fitness")
    plt.xlabel("Generation")
    plt.ylabel("Predicted D9 mean glucose (mg/dL)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=140)
    plt.close()

    report = {
        "status": "completed",
        "run_id": run_id,
        "started_at_utc": started_at,
        "participant_id": result.participant_id,
        "participant_split": "test" if participant_id in test_ids else "other eligible",
        "history_days_used": [1, 2, 3, 4, 5, 6],
        "test_future_outcomes_used_for_selection": False,
        "strategy": result.strategy,
        "baseline_definition": (
            "Nearest support-valid training trajectory by standardized D1-D6 history "
            "and available bio-profile; not the participant's observed personal baseline."
        ),
        "baseline_source_training_participant_id": result.baseline_source_participant_id,
        "recommended_source_training_participant_id": result.recommended_source_participant_id,
        "baseline_prediction_mg_dl": result.baseline_prediction,
        "recommended_prediction_mg_dl": result.recommended_prediction,
        "predicted_change_mg_dl": result.predicted_change,
        "baseline_plan": result.baseline_plan.to_dict(orient="records"),
        "recommended_plan": result.recommended_plan.to_dict(orient="records"),
        "imputed_input_features": result.imputed_input_features,
        "algorithm": {
            "seed": result.ga_result.seed,
            "population_size": config.population_size,
            "generations_limit": config.generations,
            "generations_run": result.ga_result.generations_run,
            "crossover_rate": config.crossover_rate,
            "mutation_rate": config.mutation_rate,
            "best_fitness": result.ga_result.best_fitness,
            "baseline_fitness": result.ga_result.baseline_fitness,
            "mean_fitness_final_generation": result.ga_result.history[-1]["mean_fitness"],
            "invalid_solutions": result.ga_result.invalid_solutions,
            "rejected_candidates": result.rejected_candidates,
        },
        "support": {
            "features_checked": result.support_features_checked,
            "fixed_context_out_of_support_features": result.fixed_context_out_of_support_features,
            "diagnostics": result.support_diagnostics,
        },
        "candidate_classification": {
            "chromosome_bounds_and_types": "valid",
            "plan_internal_consistency": "valid",
            "empirical_training_support": "valid",
            "prediction_validity": "finite_nonnegative_within_training_target_range",
            "selected_by_ga": True,
            "baseline_empirical_support": "valid",
        },
        "fitness_history": fitness_history,
        "fitness_plot_run_id": run_id,
        "fitness_plot_data_source": "fitness_history stored in this report",
        "fitness_plot_sha256": _sha256(plot_path),
        "model_artifacts": {
            "model_path": str(model_path.relative_to(ROOT)),
            "model_sha256": _sha256(model_path),
            "preprocessor_path": str(preprocessor_path.relative_to(ROOT)),
            "preprocessor_sha256": _sha256(preprocessor_path),
        },
        "validation_type": (
            "real MLP-based search over training-observed behavior trajectories; "
            "not clinical evidence"
        ),
        "limitations": result.limitations + [
            "This is a prospective model-based demo; D7-D9 outcomes were not used for this participant.",
            "The held-out participant is used only for the demonstration, not GA bounds or model fitting.",
            "The nearest training trajectory is a computational comparator, not a personal baseline.",
        ],
        "fitness_plot": _display_path(plot_path),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(result.recommended_plan.to_string(index=False))
    print(
        f"Nearest training-template baseline estimate: "
        f"{result.baseline_prediction:.2f} mg/dL | "
        f"best estimate: {result.recommended_prediction:.2f} mg/dL | "
        f"predicted change: {result.predicted_change:.2f} mg/dL"
    )
    print(f"Demo report: {report_path}")
    print(f"Fitness chart: {plot_path}")
    print("Predicted changes are not clinical evidence.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant-id", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raise SystemExit(run(args.participant_id, args.seed))
