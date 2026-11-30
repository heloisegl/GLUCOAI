"""Serve the local CGMacros dashboard and its same-origin recommendation API."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HISTORY_COLUMNS = [
    "day", "n_minutes", "glucose_coverage", "day_complete",
    "gl_mean", "gl_std", "gl_min", "gl_max", "gl_cv", "tir", "tar", "tbr",
    "n_meals", "n_snacks", "cal_total", "carbs_total", "protein_total",
    "fat_total", "fiber_total",
    "breakfast_calories", "breakfast_carbs", "breakfast_protein",
    "breakfast_fat", "breakfast_fiber", "breakfast_hour",
    "lunch_calories", "lunch_carbs", "lunch_protein", "lunch_fat",
    "lunch_fiber", "lunch_hour",
    "dinner_calories", "dinner_carbs", "dinner_protein", "dinner_fat",
    "dinner_fiber", "dinner_hour",
    "snack_calories", "snack_carbs", "snack_protein", "snack_fat",
    "snack_fiber", "first_meal_hour", "last_meal_hour",
    "activity_coverage", "mets_coverage", "hr_mean", "hr_max",
    "mets_mean", "active_min", "cal_activity_sum",
]
PROFILE_COLUMNS = [
    "age", "gender", "bmi", "weight_lb", "height_in", "ethnicity", "a1c",
    "fasting_glu", "insulin", "triglycerides", "cholesterol", "hdl",
    "non_hdl", "ldl", "vldl", "chol_hdl_ratio", "homa_ir",
]

from genetic_algorithm import GAConfig
from recommendation import (
    MODEL_PATH,
    PREPROCESSOR_PATH,
    NoValidRecommendationError,
    load_artifacts,
    recommend,
)


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _record_rows(frame: pd.DataFrame) -> list[dict]:
    records = []
    for row in frame.to_dict(orient="records"):
        records.append({
            key: (None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value)
            for key, value in row.items()
        })
    return records


def create_handler():
    data_dir = ROOT / "data/processed"
    daily = pd.read_csv(data_dir / "daily_features.csv")
    participants = pd.read_csv(data_dir / "participants.csv")
    wide = pd.read_csv(data_dir / "dataset_wide.csv")
    splits = json.loads((data_dir / "splits.json").read_text())
    coverage_report = json.loads(
        (ROOT / "ai_lab/test_coverage_report.json").read_text(encoding="utf-8")
    )
    demo_report = json.loads(
        (ROOT / "ai_lab/demo_report.json").read_text(encoding="utf-8")
    )
    train_ids = {int(value) for value in splits["train"]}
    valid_ids = {int(value) for value in splits["valid"]}
    test_ids = {int(value) for value in splits["test"]}
    participant_ids = set(participants["participant_id"].astype(int))
    eligible_ids = set(
        participants.loc[participants["eligible"], "participant_id"].astype(int)
    )
    demo_ids = sorted(test_ids & eligible_ids)
    training_wide = wide.loc[wide["participant_id"].isin(train_ids)].copy()
    model, preprocessor = load_artifacts(ROOT / MODEL_PATH, ROOT / PREPROCESSOR_PATH)

    class DashboardHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def translate_path(self, path):
            route = urlparse(path).path
            allowed = {
                "/": ROOT / "ai_lab/dashboard.html",
                "/ai_lab/dashboard.html": ROOT / "ai_lab/dashboard.html",
                "/ai_lab/static/dashboard.css": ROOT / "ai_lab/static/dashboard.css",
                "/ai_lab/static/dashboard.js": ROOT / "ai_lab/static/dashboard.js",
                "/ai_lab/mlp_test_predictions.png": ROOT / "ai_lab/mlp_test_predictions.png",
            }
            return str(allowed.get(route, ROOT / "ai_lab/__not_served__"))

        def log_message(self, format_string, *args):
            sys.stdout.write(f"[local-ui] {self.address_string()} {format_string % args}\n")

        def _json(self, status: int, payload: dict):
            content = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _participant(self, participant_id: int, *, test_only: bool = False):
            if participant_id not in participant_ids:
                raise ValueError("Participant is not present in the processed dataset")
            if test_only and participant_id not in demo_ids:
                raise ValueError("Recommendations are restricted to eligible participants in the test split")
            history = daily.loc[
                (daily["participant_id"] == participant_id)
                & daily["day"].between(1, 6)
            ].copy()
            profile_rows = participants.loc[
                participants["participant_id"] == participant_id
            ]
            if len(profile_rows) != 1 or len(history) != 6:
                raise ValueError("Participant does not have exactly one profile and six history days")
            return history.sort_values("day"), profile_rows.iloc[0]

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.path = "/ai_lab/dashboard.html"
                return super().do_GET()
            if parsed.path == "/api/participants":
                split_by_id = {
                    **{participant_id: "train" for participant_id in train_ids},
                    **{participant_id: "valid" for participant_id in valid_ids},
                    **{participant_id: "test" for participant_id in test_ids},
                }
                participant_rows = participants.sort_values("participant_id")
                self._json(200, {
                    "participants": [
                        {
                            "participant_id": int(row.participant_id),
                            "split": split_by_id.get(int(row.participant_id), "ineligible"),
                            "eligible": bool(row.eligible),
                        }
                        for row in participant_rows.itertuples(index=False)
                    ],
                    "history_days": [1, 2, 3, 4, 5, 6],
                })
                return
            if parsed.path == "/api/coverage":
                self._json(200, {
                    "demo_participant_id": demo_report.get("participant_id"),
                    "supported_participants": coverage_report.get("supported_participants", 0),
                    "participants_in_test_split": coverage_report.get(
                        "participants_in_test_split", 0
                    ),
                    "participants": coverage_report.get("participants", []),
                })
                return
            if parsed.path == "/api/history":
                try:
                    query = parse_qs(parsed.query)
                    participant_id = int(query["participant_id"][0])
                    history, profile = self._participant(participant_id)
                    split = (
                        "train" if participant_id in train_ids
                        else "valid" if participant_id in valid_ids
                        else "test" if participant_id in test_ids
                        else "ineligible"
                    )
                    self._json(200, {
                        "participant_id": participant_id,
                        "split": split,
                        "eligible": bool(profile["eligible"]),
                        "history_days": [1, 2, 3, 4, 5, 6],
                        "history": _record_rows(history[HISTORY_COLUMNS]),
                        "profile": _record_rows(
                            profile[PROFILE_COLUMNS].to_frame().T
                        )[0],
                    })
                except (KeyError, IndexError, TypeError, ValueError) as error:
                    self._json(400, {"error": str(error)})
                return
            return super().do_GET()

        def do_POST(self):
            if urlparse(self.path).path != "/api/recommend":
                self._json(404, {"error": "Endpoint not found"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 8192:
                    raise ValueError("Request body must be between 1 and 8192 bytes")
                payload = json.loads(self.rfile.read(content_length))
                allowed = {
                    "participant_id",
                    "seed",
                    "population_size",
                    "generations",
                    "crossover_rate",
                    "mutation_rate",
                }
                if not isinstance(payload, dict) or set(payload) != allowed:
                    raise ValueError(f"Request fields must be exactly {sorted(allowed)}")
                for field in ("participant_id", "seed", "population_size", "generations"):
                    if type(payload[field]) is not int:
                        raise ValueError(f"{field} must be an integer")
                if not 0 <= payload["seed"] <= 2**32 - 1:
                    raise ValueError("seed must be between 0 and 2^32-1")
                if not 2 <= payload["population_size"] <= 100:
                    raise ValueError("population_size must be between 2 and 100")
                if not 1 <= payload["generations"] <= 100:
                    raise ValueError("generations must be between 1 and 100")
                crossover_rate = _finite_number(payload["crossover_rate"], "crossover_rate")
                mutation_rate = _finite_number(payload["mutation_rate"], "mutation_rate")
                if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
                    raise ValueError("crossover_rate and mutation_rate must be between 0 and 1")
                history, profile = self._participant(
                    payload["participant_id"], test_only=True
                )
                config = GAConfig(
                    population_size=payload["population_size"],
                    generations=payload["generations"],
                    crossover_rate=crossover_rate,
                    mutation_rate=mutation_rate,
                    seed=payload["seed"],
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                self._json(400, {"error": str(error)})
                return

            run_id = uuid4().hex
            started_at = datetime.now(timezone.utc).isoformat()
            try:
                result = recommend(
                    history,
                    profile,
                    model,
                    preprocessor,
                    training_wide=training_wide,
                    training_participant_ids=sorted(train_ids),
                    config=config,
                )
            except NoValidRecommendationError as error:
                response = {
                    "status": "blocked_no_supported_recommendation",
                    "run_id": run_id,
                    "started_at_utc": started_at,
                    "participant_id": payload["participant_id"],
                    "history_days_used": [1, 2, 3, 4, 5, 6],
                    "seed": config.seed,
                    "recommendation_available": False,
                    "message": str(error),
                    "rejected_candidates": error.rejected_candidates,
                    "out_of_support_features": error.out_of_support_features,
                    "valid_candidates_seen": error.valid_candidates_seen,
                    "baseline_valid": error.baseline_valid,
                    "support_diagnostics": error.support_diagnostics,
                    "interpretation": (
                        "No plan or prediction is presented because the prospective "
                        "baseline/candidates lack empirical support."
                    ),
                }
                self._json(409, response)
                return

            fitness_history = [
                {key: (int(value) if key in {"generation", "invalid_solutions"} else float(value))
                 for key, value in row.items()}
                for row in result.ga_result.history
            ]
            response = {
                "status": "completed",
                "run_id": run_id,
                "started_at_utc": started_at,
                "participant_id": result.participant_id,
                "history_days_used": [1, 2, 3, 4, 5, 6],
                "seed": config.seed,
                "strategy": result.strategy,
                "baseline_definition": result.support_diagnostics.get(
                    "baseline_definition"
                ),
                "baseline_source_training_participant_id": (
                    result.baseline_source_participant_id
                ),
                "recommended_source_training_participant_id": (
                    result.recommended_source_participant_id
                ),
                "baseline_prediction_mg_dl": result.baseline_prediction,
                "recommended_prediction_mg_dl": result.recommended_prediction,
                "predicted_change_mg_dl": result.predicted_change,
                "baseline_plan": _record_rows(result.baseline_plan),
                "recommended_plan": _record_rows(result.recommended_plan),
                "fitness_history": fitness_history,
                "invalid_solutions": result.ga_result.invalid_solutions,
                "rejected_candidates": result.rejected_candidates,
                "support_diagnostics": result.support_diagnostics,
                "interpretation": "Model estimates only; no clinical or causal effect is established.",
            }
            self._json(200, response)

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local CGMacros AI Lab interface")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The dashboard server binds to loopback only")
    server = ThreadingHTTPServer((args.host, args.port), create_handler())
    print(f"CGMacros AI Lab: http://{args.host}:{args.port}/")
    print("Serving locally only; press Ctrl+C to stop.")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
