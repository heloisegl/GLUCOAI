"""Run CGMacros AI Lab tests and write an honest machine-readable JSON report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import pytest

from genetic_algorithm import GAConfig, GeneSpec, run_genetic_algorithm

ROOT = Path(__file__).resolve().parents[1]


class _ResultCollector:
    def __init__(self):
        self.status: dict[str, str] = {}
        self.total = 0

    def pytest_collection_finish(self, session):
        self.total = len(session.items)

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.status[report.nodeid] = "failed"
        elif report.skipped and report.nodeid not in self.status:
            self.status[report.nodeid] = "skipped"
        elif report.when == "call" and report.passed and report.nodeid not in self.status:
            self.status[report.nodeid] = "passed"


def _synthetic_experiment():
    specs = [GeneSpec("x", -1.0, 1.0), GeneSpec("y", -1.0, 1.0)]
    config = GAConfig(population_size=30, generations=30, seed=42)
    result = run_genetic_algorithm(
        specs,
        {"x": 0.8, "y": -0.8},
        lambda candidates: np.square(candidates[:, 0]) + np.square(candidates[:, 1]),
        config,
    )
    return {
        "dataset": "synthetic quadratic objective; not CGMacros or clinical evidence",
        "best_fitness": result.best_fitness,
        "mean_fitness": result.history[-1]["mean_fitness"],
        "baseline_fitness": result.baseline_fitness,
        "invalid_solutions": result.invalid_solutions,
        "generations_run": result.generations_run,
        "best_genes": result.best_genes,
    }, config


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(output: Path) -> int:
    run_id = uuid4().hex
    generated_at = datetime.now(timezone.utc).isoformat()
    collector = _ResultCollector()
    test_exit = pytest.main(["-q", str(Path(__file__).parent / "tests")], plugins=[collector])
    counts = {
        "total": collector.total,
        "passed": sum(value == "passed" for value in collector.status.values()),
        "failed": sum(value == "failed" for value in collector.status.values()),
        "skipped": sum(value == "skipped" for value in collector.status.values()),
    }
    experiment, config = _synthetic_experiment()
    model_metrics_path = ROOT / "models/wide_mlp_metrics.json"
    model_path = ROOT / "models/wide_mlp.pt"
    preprocessor_path = ROOT / "data/processed/model_ready/wide/preprocessor.pkl"
    demo_report_path = ROOT / "ai_lab/demo_report.json"
    passed = test_exit == pytest.ExitCode.OK and counts["total"] > 0 and counts["failed"] == 0
    report = {
        "status": "passed" if passed else "not_approved",
        "scope": "automated AI Lab test suite; not overall recommendation readiness",
        "run_id": run_id,
        "generated_at_utc": generated_at,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pytest": pytest.__version__,
        },
        "artifacts": {
            "wide_model": {
                "path": str(model_path.relative_to(ROOT)),
                "sha256": _sha256(model_path),
            },
            "wide_preprocessor": {
                "path": str(preprocessor_path.relative_to(ROOT)),
                "sha256": _sha256(preprocessor_path),
            },
        },
        "tests": counts,
        "experiment_results": experiment,
        "wide_model_metrics": (
            json.loads(model_metrics_path.read_text()) if model_metrics_path.is_file() else None
        ),
        "recommendation_demo": (
            json.loads(demo_report_path.read_text()) if demo_report_path.is_file() else None
        ),
        "seed": config.seed,
        "algorithm_parameters": {
            "population_size": config.population_size,
            "generations": config.generations,
            "crossover_rate": config.crossover_rate,
            "mutation_rate": config.mutation_rate,
            "tournament_size": config.tournament_size,
            "elitism": config.elitism,
            "patience": config.patience,
        },
        "best_fitness": experiment["best_fitness"],
        "mean_fitness": experiment["mean_fitness"],
        "invalid_solutions": experiment["invalid_solutions"],
        "limitations": [
            "The synthetic experiment validates GA mechanics only; it is not a CGMacros result.",
            "The integrated demo is a model-based experiment, not evidence of clinical benefit.",
            "Predictions are not clinical advice and do not establish causal benefit.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"AI Lab report: {output}")
    print(f"Tests: {counts}; status={report['status']}")
    return int(not passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("ai_lab/report.json"))
    args = parser.parse_args()
    raise SystemExit(run(args.output))
