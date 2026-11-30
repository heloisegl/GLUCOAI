"""Train the direct-D9 wide MLP without changing participant splits."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as M

INPUT_CLIP = 5.0


def _baseline_metrics(y_train: pd.Series, y_eval: pd.Series) -> dict[str, float]:
    truth = y_eval.to_numpy(dtype=float)
    predictions = np.full(len(truth), float(y_train.mean()))
    residual = float(np.square(truth - predictions).sum())
    total = float(np.square(truth - truth.mean()).sum())
    return {
        "mae": float(np.abs(predictions - truth).mean()),
        "rmse": float(np.sqrt(np.square(predictions - truth).mean())),
        "r2": 1.0 - residual / total if total > 0 else float("nan"),
    }


def train(data_dir: Path = ROOT / "data/processed/model_ready/wide",
          model_path: Path = ROOT / "models/wide_mlp.pt") -> dict:
    target = "target_d9_gl_mean"
    x = {name: pd.read_csv(data_dir / f"X_{name}.csv") for name in ("train", "valid", "test")}
    y = {
        name: pd.read_csv(data_dir / f"y_{name}.csv")[target].astype(float)
        for name in ("train", "valid", "test")
    }
    if not (x["train"].shape[1] == x["valid"].shape[1] == x["test"].shape[1]):
        raise ValueError("Wide matrices do not have matching feature counts")
    if not all(np.isfinite(frame.to_numpy(dtype=float)).all() for frame in x.values()):
        raise ValueError("Wide input matrices contain non-finite values")
    x = {
        name: frame.clip(lower=-INPUT_CLIP, upper=INPUT_CLIP, axis="columns")
        for name, frame in x.items()
    }

    result = M.train_model(
        x["train"], y["train"], x["valid"], y["valid"],
        hidden_sizes=(32,), dropout=0.3, lr=1e-3, weight_decay=1e-2,
        max_epochs=600, patience=40, seed=42, verbose=True,
    )
    M.save_model(result.model, model_path)
    config_path = model_path.with_suffix(".json")
    model_config = json.loads(config_path.read_text())
    model_config["input_clip"] = INPUT_CLIP
    config_path.write_text(json.dumps(model_config, indent=2))
    preprocessing_config = json.loads(
        (ROOT / "data/processed/config.json").read_text()
    )
    metrics = {
        "task": "direct D9 mean glucose prediction",
        "target": target,
        "preprocessing": {
            "calibration_days": preprocessing_config["calibration_days"],
            "temporal_policy": preprocessing_config["temporal_policy"],
        },
        "features": x["train"].shape[1],
        "split_rows": {name: len(frame) for name, frame in x.items()},
        "split_participants": {
            name: pd.read_csv(data_dir / f"ids_{name}.csv")["participant_id"].nunique()
            for name in ("train", "valid", "test")
        },
        "best_epoch": result.best_epoch,
        "training": {
            "hidden_sizes": [32], "dropout": 0.3, "learning_rate": 1e-3,
            "weight_decay": 1e-2, "max_epochs": 600, "patience": 40, "seed": 42,
            "input_clip": INPUT_CLIP,
        },
        "mlp": {
            "validation": M.evaluate(result.model, x["valid"], y["valid"]),
            "test": M.evaluate(result.model, x["test"], y["test"]),
        },
        "baseline_train_mean": {
            "validation": _baseline_metrics(y["train"], y["valid"]),
            "test": _baseline_metrics(y["train"], y["test"]),
        },
        "test_used_for_tuning": False,
        "model_path": str(model_path.relative_to(ROOT)),
    }
    metrics_path = model_path.with_name("wide_mlp_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train()
