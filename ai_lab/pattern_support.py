"""Record whether training-observed behavior trajectories support a held-out demo."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from genetic_algorithm import GAConfig
from recommendation import NoValidRecommendationError, load_artifacts, recommend


def audit(participant_id: int = 19) -> dict:
    data_dir = ROOT / "data/processed"
    splits = json.loads((data_dir / "splits.json").read_text())
    train_ids = [int(value) for value in splits["train"]]
    test_ids = [int(value) for value in splits["test"]]
    if participant_id not in test_ids:
        raise ValueError("Pattern audit accepts a held-out test participant only")

    daily = pd.read_csv(data_dir / "daily_features.csv")
    participants = pd.read_csv(data_dir / "participants.csv")
    wide = pd.read_csv(data_dir / "dataset_wide.csv")
    training = wide.loc[wide["participant_id"].isin(train_ids)].copy()
    history = daily.loc[
        (daily["participant_id"] == participant_id) & daily["day"].between(1, 6)
    ].copy()
    profile_rows = participants.loc[participants["participant_id"] == participant_id]
    if len(profile_rows) != 1 or len(history) != 6:
        raise ValueError("Expected one profile and six historical daily rows")

    model, preprocessor = load_artifacts()
    run_id = uuid4().hex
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
        return {
            "status": "blocked_no_supported_template",
            "run_id": run_id,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "participant_id": participant_id,
            "participant_split": "test",
            "history_days_used": [1, 2, 3, 4, 5, 6],
            "test_future_outcomes_used_for_selection": False,
            "reason": str(error),
            "candidate_evaluations": error.support_diagnostics.get(
                "candidate_evaluations", 0
            ),
            "support_diagnostics": error.support_diagnostics,
            "interpretation": (
                "No supported training-template baseline/candidate was available; "
                "no prediction is presented."
            ),
        }

    return {
        "status": "supported_training_template_experiment",
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "participant_id": result.participant_id,
        "participant_split": "test",
        "history_days_used": [1, 2, 3, 4, 5, 6],
        "test_future_outcomes_used_for_selection": False,
        "strategy": result.strategy,
        "baseline_definition": result.support_diagnostics["baseline_definition"],
        "baseline_source_training_participant_id": result.baseline_source_participant_id,
        "recommended_source_training_participant_id": result.recommended_source_participant_id,
        "baseline_prediction_mg_dl": result.baseline_prediction,
        "recommended_prediction_mg_dl": result.recommended_prediction,
        "predicted_difference_mg_dl": result.predicted_change,
        "support_valid_training_templates": result.support_diagnostics[
            "support_valid_template_count"
        ],
        "training_template_count": result.support_diagnostics["candidate_template_count"],
        "fitness_history": result.ga_result.history,
        "support_diagnostics": result.support_diagnostics,
        "interpretation": (
            "Model-based estimates from a training-only behavior library; not a personal "
            "intervention, causal effect, or clinical benefit."
        ),
        "limitations": result.limitations,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant-id", type=int, default=19)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "ai_lab/pattern_support_report.json"
    )
    args = parser.parse_args()
    report = audit(args.participant_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        f"Training-template audit: status={report['status']}; "
        f"participant={report['participant_id']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
