"""Build wide-model inputs and optimize a D7-D9 plan for one participant."""
from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd

import preprocessing as P
from ai_lab.validation import (
    feature_support_diagnostics,
    feature_support_violations,
    joint_support_diagnostics,
    validate_recommendation,
)
from genetic_algorithm import (
    GAConfig,
    GAResult,
    GeneSpec,
    NoValidCandidatesError,
    observed_feature_bounds,
    run_genetic_algorithm,
)


MODEL_PATH = Path("models/wide_mlp.pt")
PREPROCESSOR_PATH = Path("data/processed/model_ready/wide/preprocessor.pkl")
PLAN_DAYS = (7, 8, 9)
MEAL_GROUPS = (*P.MEAL_TYPES, P.SNACK)
PORTION_SCALE_BOUNDS = (0.5, 1.5)


@dataclass
class RecommendationResult:
    participant_id: int
    baseline_plan: pd.DataFrame
    recommended_plan: pd.DataFrame
    baseline_prediction: float
    recommended_prediction: float
    predicted_change: float
    ga_result: GAResult
    imputed_input_features: list[str]
    limitations: list[str]
    rejected_candidates: dict[str, int]
    support_features_checked: list[str]
    fixed_context_out_of_support_features: list[str]
    support_diagnostics: dict
    strategy: str = "portion_scales"
    baseline_source_participant_id: int | None = None
    recommended_source_participant_id: int | None = None


class NoValidRecommendationError(ValueError):
    def __init__(
        self,
        message: str,
        rejected_candidates: dict[str, int],
        out_of_support_features: Sequence[str],
        *,
        valid_candidates_seen: int,
        baseline_valid: bool,
        support_diagnostics: dict,
    ):
        self.rejected_candidates = dict(rejected_candidates)
        self.out_of_support_features = list(out_of_support_features)
        self.valid_candidates_seen = valid_candidates_seen
        self.baseline_valid = baseline_valid
        self.support_diagnostics = support_diagnostics
        details = (
            f"{message}; rejected={self.rejected_candidates}; "
            f"out_of_support_features={self.out_of_support_features}; "
            f"valid_candidates_seen={valid_candidates_seen}; baseline_valid={baseline_valid}"
        )
        super().__init__(details)


def _blocked_history(message: str, features: Sequence[str]) -> NoValidRecommendationError:
    return NoValidRecommendationError(
        message,
        {"candidate_evaluations": 0},
        features,
        valid_candidates_seen=0,
        baseline_valid=False,
        support_diagnostics={
            "history_input_blocked": True,
            "missing_or_invalid_history_features": list(features),
            "candidate_evaluations": 0,
        },
    )


def load_artifacts(model_path: str | Path = MODEL_PATH,
                   preprocessor_path: str | Path = PREPROCESSOR_PATH):
    """Load the wide MLP and the exact preprocessor fitted for its features."""
    model_path, preprocessor_path = Path(model_path), Path(preprocessor_path)
    if not model_path.is_file() or not model_path.with_suffix(".json").is_file():
        raise FileNotFoundError(
            f"Wide MLP not found at {model_path}; train it with ai_lab/train_wide_model.py first."
        )
    import model as M

    fitted = P.load_preprocessor(preprocessor_path)
    network = M.load_model(model_path)
    model_config = json.loads(model_path.with_suffix(".json").read_text())
    if "input_clip" not in model_config:
        raise ValueError(
            "Wide model configuration has no input_clip contract; retrain it with "
            "ai_lab/train_wide_model.py."
        )
    input_clip = float(model_config["input_clip"])
    if not np.isfinite(input_clip) or input_clip <= 0:
        raise ValueError(f"Invalid model input_clip: {model_config['input_clip']}")
    network.input_clip = input_clip
    if network.n_features != len(fitted.feature_cols):
        raise ValueError(
            f"Model expects {network.n_features} features; preprocessor has {len(fitted.feature_cols)}"
        )
    return network, fitted


def _validate_history(history_d1_d6: pd.DataFrame, participant_profile: pd.Series) -> tuple[int, pd.DataFrame]:
    required = {"participant_id", "day", "day_complete", *P.BEHAVIOR_FEATURES, *P.GLUCOSE_FEATURES}
    missing = sorted(required - set(history_d1_d6.columns))
    if missing:
        raise ValueError(f"History is missing required columns: {missing}")
    if history_d1_d6.empty:
        raise ValueError("History D1-D6 must not be empty")
    ids = history_d1_d6["participant_id"].dropna().unique()
    if len(ids) != 1:
        raise ValueError("History must contain exactly one participant")
    pid = int(ids[0])
    profile_pid = participant_profile.get("participant_id")
    if pd.isna(profile_pid) or int(profile_pid) != pid:
        raise ValueError("Participant profile must match the history participant_id")
    history = history_d1_d6.loc[history_d1_d6["day"].isin(P.INPUT_DAYS)].copy()
    if history["day"].duplicated().any() or set(history["day"].astype(int)) != set(P.INPUT_DAYS):
        raise ValueError("History must contain exactly one daily row for each of D1-D6")
    for column in (*P.BEHAVIOR_FEATURES, *P.GLUCOSE_FEATURES):
        history[column] = pd.to_numeric(history[column], errors="raise")
        if np.isinf(history[column].dropna().to_numpy(dtype=float)).any():
            raise ValueError(f"History contains infinite values in {column}")
    return pid, history.sort_values("day")


def _historical_reference(history: pd.DataFrame) -> pd.Series:
    complete = history.loc[history["day_complete"].astype(bool)]
    reference = complete if not complete.empty else history
    return reference[[*P.BEHAVIOR_FEATURES, *P.GLUCOSE_FEATURES]].mean(numeric_only=True)


def build_wide_input(history_d1_d6: pd.DataFrame, participant_profile: pd.Series,
                     plan: pd.DataFrame) -> pd.DataFrame:
    """Reproduce build_wide_dataset's D1-D6 summary and attach a hypothetical D7-D9 plan."""
    pid, history = _validate_history(history_d1_d6, participant_profile)
    missing = sorted((set(P.BEHAVIOR_FEATURES) | {"day"}) - set(plan.columns))
    if missing:
        raise ValueError(f"Plan is missing behavior columns: {missing}")
    if len(plan) != 3 or set(plan["day"].astype(int)) != set(PLAN_DAYS):
        raise ValueError("Plan must contain one row for each of D7, D8, and D9")
    if plan["day"].duplicated().any():
        raise ValueError("Plan days must be unique")
    plan = plan.sort_values("day")
    for column in P.BEHAVIOR_FEATURES:
        values = pd.to_numeric(plan[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Plan contains non-finite behavior values in {column}")

    reference = _historical_reference(history)
    row: dict[str, object] = {"participant_id": pid}
    for feature in (*P.BEHAVIOR_FEATURES, *P.GLUCOSE_FEATURES):
        row[f"hist_{feature}"] = reference[feature]
    for day in P.INPUT_DAYS:
        row[f"d{day}_gl_mean"] = float(history.loc[history["day"] == day, "gl_mean"].iloc[0])
    for _, plan_day in plan.iterrows():
        day = int(plan_day["day"])
        for feature in P.BEHAVIOR_FEATURES:
            row[f"d{day}_{feature}"] = float(plan_day[feature])

    for feature in P.BIO_FEATURES:
        if feature in participant_profile.index:
            row[feature] = participant_profile[feature]
    wide_row = pd.DataFrame([row])
    if not wide_row.columns.is_unique:
        raise ValueError("Constructed wide input contains duplicate columns")
    return wide_row


def _gene_specs(reference: pd.Series, max_training_snacks: int) -> list[GeneSpec]:
    specs = []
    for day in PLAN_DAYS:
        for meal in MEAL_GROUPS:
            has_history = any(reference[f"{meal}_{nutrient}"] > 0 for nutrient in P.NUTRIENTS)
            lower, upper = PORTION_SCALE_BOUNDS if has_history else (1.0, 1.0)
            specs.append(GeneSpec(f"d{day}_scale_{meal}", lower, upper))
        snack_has_nutrient_data = any(reference[f"snack_{n}"] > 0 for n in P.NUTRIENTS)
        if reference["n_snacks"] > 0 and snack_has_nutrient_data:
            snack_upper = max_training_snacks
        else:
            snack_upper = int(np.rint(reference["n_snacks"]))
        specs.append(GeneSpec(f"d{day}_n_snacks", 0, snack_upper, "integer"))
    return specs


def _baseline_genes(reference: pd.Series, specs: Sequence[GeneSpec],
                    max_training_snacks: int) -> dict[str, float | int]:
    baseline: dict[str, float | int] = {}
    for spec in specs:
        if "_scale_" in spec.name:
            baseline[spec.name] = 1.0
        elif spec.name.endswith("_n_snacks"):
            count = int(np.rint(reference["n_snacks"]))
            if not 0 <= count <= max_training_snacks:
                raise ValueError(
                    f"Historical snack count {count} is outside training-derived bounds "
                    f"[0, {max_training_snacks}]"
                )
            baseline[spec.name] = count
        else:
            raise ValueError(f"Unsupported gene: {spec.name}")
    return baseline


def _decode_plan(genes: dict[str, float | int], reference: pd.Series,
                 main_meal_count: int) -> pd.DataFrame:
    rows = []
    for day in PLAN_DAYS:
        row: dict[str, float | int] = {"day": day}
        row["n_snacks"] = int(genes[f"d{day}_n_snacks"])
        for meal in MEAL_GROUPS:
            scale = float(genes[f"d{day}_scale_{meal}"])
            for nutrient in P.NUTRIENTS:
                feature = f"{meal}_{nutrient}"
                row[feature] = (
                    0.0 if meal == P.SNACK and row["n_snacks"] == 0
                    else float(reference[feature] * scale)
                )
        for meal in P.MEAL_TYPES:
            row[f"{meal}_hour"] = float(reference[f"{meal}_hour"])
        row["n_meals"] = main_meal_count + row["n_snacks"]
        row["cal_total"] = sum(row[f"{meal}_calories"] for meal in MEAL_GROUPS)
        for nutrient in ("carbs", "protein", "fat", "fiber"):
            row[f"{nutrient}_total"] = sum(row[f"{meal}_{nutrient}"] for meal in MEAL_GROUPS)
        for feature in ("hr_mean", "mets_mean", "active_min", "cal_activity_sum"):
            row[feature] = float(reference[feature])
        rows.append(row)
    plan = pd.DataFrame(rows)
    return plan[["day", *P.BEHAVIOR_FEATURES]]


def _genetic_feature_columns(feature_cols: Sequence[str]) -> list[str]:
    fixed_features = {
        *(f"{meal}_hour" for meal in P.MEAL_TYPES),
        "hr_mean",
        "mets_mean",
        "active_min",
        "cal_activity_sum",
    }
    return [
        f"d{day}_{feature}"
        for day in PLAN_DAYS
        for feature in P.BEHAVIOR_FEATURES
        if feature not in fixed_features and f"d{day}_{feature}" in feature_cols
    ]


def _support_feature_category(feature: str) -> str:
    if not feature.startswith(("d7_", "d8_", "d9_")):
        return "fixed_history_or_profile"
    suffix = feature[3:]
    if suffix == "n_meals" or suffix.endswith("_total"):
        return "derived_future_feature"
    if suffix == "n_snacks" or (
        not suffix.endswith("_hour")
        and any(suffix.startswith(f"{meal}_") for meal in MEAL_GROUPS)
    ):
        return "gene_controlled_future_feature"
    return "fixed_future_feature"


def _genes_affecting_feature(feature: str) -> list[str]:
    if not feature.startswith(("d7_", "d8_", "d9_")):
        return []
    day, suffix = feature.split("_", maxsplit=1)
    if suffix.endswith("_hour"):
        return []
    if suffix in {"n_meals", "n_snacks"}:
        return [f"{day}_n_snacks"]
    if suffix.endswith("_total"):
        nutrient = "calories" if suffix == "cal_total" else suffix.removesuffix("_total")
        genes = [f"{day}_scale_{meal}" for meal in MEAL_GROUPS]
        if nutrient not in P.NUTRIENTS:
            return []
        return genes + [f"{day}_n_snacks"]
    meal = suffix.split("_", maxsplit=1)[0]
    if meal in MEAL_GROUPS:
        genes = [f"{day}_scale_{meal}"]
        if meal == P.SNACK:
            genes.append(f"{day}_n_snacks")
        return genes
    return []


def _theoretical_gene_ranges(
    specs: Sequence[GeneSpec],
    baseline: dict[str, float | int],
    reference: pd.Series,
    main_meal_count: int,
    features: Sequence[str],
) -> dict[str, tuple[float, float]]:
    ranges: dict[str, list[float]] = {feature: [] for feature in features}
    for day in PLAN_DAYS:
        day_specs = [spec for spec in specs if spec.name.startswith(f"d{day}_")]
        scale_specs = [spec for spec in day_specs if spec.name.endswith(tuple(
            f"_scale_{meal}" for meal in MEAL_GROUPS
        ))]
        snack_spec = next(spec for spec in day_specs if spec.name == f"d{day}_n_snacks")
        scale_choices = [
            (spec.lower,) if spec.lower == spec.upper else (spec.lower, spec.upper)
            for spec in scale_specs
        ]
        snack_choices = range(int(snack_spec.lower), int(snack_spec.upper) + 1)
        day_features = [
            feature for feature in features if feature.startswith(f"d{day}_")
        ]
        for scale_values in product(*scale_choices):
            for snack_count in snack_choices:
                genes = dict(baseline)
                for spec, value in zip(scale_specs, scale_values):
                    genes[spec.name] = value
                genes[snack_spec.name] = snack_count
                plan = _decode_plan(genes, reference, main_meal_count)
                row = plan.loc[plan["day"] == day].iloc[0]
                for feature in day_features:
                    ranges[feature].append(float(row[feature[len(f"d{day}_"):]]))
    return {
        feature: (min(values), max(values))
        for feature, values in ranges.items()
        if values
    }


def _training_template_plan(donor: pd.Series, reference: pd.Series) -> pd.DataFrame:
    rows = []
    fixed_features = [
        *(f"{meal}_hour" for meal in P.MEAL_TYPES),
        "hr_mean",
        "mets_mean",
        "active_min",
        "cal_activity_sum",
    ]
    for day in PLAN_DAYS:
        row: dict[str, float | int] = {"day": day}
        for feature in P.BEHAVIOR_FEATURES:
            row[feature] = float(donor[f"d{day}_{feature}"])
        for feature in fixed_features:
            row[feature] = float(reference[feature])
        row["cal_total"] = sum(row[f"{meal}_calories"] for meal in MEAL_GROUPS)
        for nutrient in ("carbs", "protein", "fat", "fiber"):
            row[f"{nutrient}_total"] = sum(
                row[f"{meal}_{nutrient}"] for meal in MEAL_GROUPS
            )
        rows.append(row)
    return pd.DataFrame(rows)[["day", *P.BEHAVIOR_FEATURES]]


def _recommend_from_training_templates(
    pid: int,
    history: pd.DataFrame,
    participant_profile: pd.Series,
    reference: pd.Series,
    model,
    preprocessor,
    training: pd.DataFrame,
    training_scaled: pd.DataFrame,
    feature_cols: Sequence[str],
    genetic_support_cols: Sequence[str],
    fixed_support_cols: Sequence[str],
    target_lower: float,
    target_upper: float,
    predict_fn: Callable[[pd.DataFrame], Sequence[float]],
    config: GAConfig | None,
) -> RecommendationResult:
    """Search complete D7-D9 behavior patterns observed in training participants."""
    candidate_plans: list[pd.DataFrame] = []
    candidate_inputs: list[pd.DataFrame] = []
    donor_ids: list[int] = []
    excluded_templates: list[dict[str, object]] = []
    for _, donor in training.sort_values("participant_id").iterrows():
        donor_id = int(donor["participant_id"])
        try:
            plan = _training_template_plan(donor, reference)
            validate_recommendation(plan, 0.0, 0.0)
            candidate_input = build_wide_input(history, participant_profile, plan)
            missing = sorted(set(feature_cols) - set(candidate_input.columns))
            if missing:
                raise ValueError(f"Missing model features: {missing}")
            for column in feature_cols:
                candidate_input[column] = pd.to_numeric(
                    candidate_input[column], errors="raise"
                )
            transformed = preprocessor.transform(candidate_input, clip=None)
            if list(transformed.columns) != list(feature_cols):
                raise ValueError("Preprocessor output feature order differs from model")
            if not np.isfinite(transformed.to_numpy(dtype=float)).all():
                raise ValueError("Preprocessor produced non-finite model inputs")
        except (KeyError, TypeError, ValueError) as error:
            excluded_templates.append({
                "training_participant_id": donor_id,
                "reason": str(error),
            })
            continue
        candidate_plans.append(plan)
        candidate_inputs.append(candidate_input)
        donor_ids.append(donor_id)

    counts = {
        "outside_training_feature_support": 0,
        "outside_training_fixed_context_support": 0,
        "nonfinite_prediction": 0,
        "negative_prediction": 0,
        "outside_training_target_range": 0,
        "excluded_incomplete_training_templates": len(excluded_templates),
        "candidate_evaluations": 0,
    }
    support_feature_names: set[str] = set()
    context_feature_names: set[str] = set()
    if not candidate_inputs:
        raise NoValidRecommendationError(
            "No complete training behavior templates could be constructed",
            counts,
            [],
            valid_candidates_seen=0,
            baseline_valid=False,
            support_diagnostics={
                "support_rule": "exact feature-wise training min/max before input clipping",
                "candidate_template_count": 0,
                "excluded_training_templates": excluded_templates,
                "candidate_evaluations": 0,
            },
        )

    all_inputs = pd.concat(candidate_inputs, ignore_index=True)
    all_scaled = preprocessor.transform(all_inputs, clip=None)
    genetic_violations = feature_support_violations(
        all_scaled, training_scaled, genetic_support_cols
    )
    fixed_violations = (
        feature_support_violations(all_scaled, training_scaled, fixed_support_cols)
        if fixed_support_cols
        else [[] for _ in candidate_inputs]
    )
    supported_indices = []
    for index, (genetic_names, fixed_names) in enumerate(
        zip(genetic_violations, fixed_violations)
    ):
        support_feature_names.update(genetic_names)
        context_feature_names.update(fixed_names)
        if fixed_names:
            counts["outside_training_fixed_context_support"] += 1
        if genetic_names or fixed_names:
            counts["outside_training_feature_support"] += 1
        else:
            supported_indices.append(index)

    categories = {
        feature: _support_feature_category(feature) for feature in feature_cols
    }
    gene_map = {
        feature: _genes_affecting_feature(feature) for feature in feature_cols
    }
    diagnostics = {
        "support_rule": "exact feature-wise training min/max before input clipping",
        "strategy": "training_observed_D7_D9_trajectory_templates",
        "baseline_definition": (
            "Nearest support-valid training participant by standardized D1-D6 history "
            "and available bio-profile features; not a repeated personal baseline."
        ),
        "training_participant_count": len(training),
        "candidate_template_count": len(candidate_inputs),
        "support_valid_template_count": len(supported_indices),
        "candidate_source_training_ids": donor_ids,
        "support_valid_source_training_ids": [
            donor_ids[index] for index in supported_indices
        ],
        "excluded_training_templates": excluded_templates,
        "candidate_evaluations": 0,
    }
    diagnostics["per_feature"] = feature_support_diagnostics(
        all_scaled,
        training_scaled,
        feature_cols,
        scaler=getattr(preprocessor, "scaler", None),
        scaler_features=getattr(preprocessor, "feature_cols", None),
        categories=categories,
        affected_genes=gene_map,
    )
    diagnostics["joint_support"] = joint_support_diagnostics(
        all_scaled,
        training_scaled,
        {
            "all_model_features": feature_cols,
            "genetically_controlled_features": genetic_support_cols,
        },
    )
    if not supported_indices:
        raise NoValidRecommendationError(
            "No training behavior template is within empirical feature support",
            counts,
            sorted(support_feature_names | context_feature_names),
            valid_candidates_seen=0,
            baseline_valid=False,
            support_diagnostics=diagnostics,
        )

    context_features = [
        feature for feature in feature_cols
        if feature.startswith("hist_") or feature in P.BIO_FEATURES
    ]
    if context_features:
        training_context = training_scaled.loc[:, context_features]
        context_by_id = {
            int(participant_id): np.asarray(row, dtype=float)
            for participant_id, row in zip(
                training["participant_id"], training_context.to_numpy()
            )
        }
        recipient_context = all_scaled.iloc[0][context_features].to_numpy(dtype=float)
        distances = {
            index: float(np.sqrt(np.mean(np.square(
                context_by_id[donor_ids[index]] - recipient_context
            ))))
            for index in supported_indices
        }
    else:
        distances = {index: 0.0 for index in supported_indices}
    baseline_source_index = min(supported_indices, key=distances.__getitem__)
    baseline_index = supported_indices.index(baseline_source_index)
    search_inputs = all_inputs.iloc[supported_indices].reset_index(drop=True)
    search_plans = [candidate_plans[index] for index in supported_indices]
    search_donor_ids = [donor_ids[index] for index in supported_indices]
    search_distances = [distances[index] for index in supported_indices]
    baseline_donor_id = donor_ids[baseline_source_index]

    prediction_cache: dict[int, float] = {}
    valid_candidates_seen = 0

    def cache_predictions(indices: Sequence[int]) -> None:
        nonlocal valid_candidates_seen
        pending = [index for index in dict.fromkeys(indices) if index not in prediction_cache]
        if not pending:
            return
        predictions = np.asarray(
            predict_fn(search_inputs.iloc[pending]), dtype=float
        )
        if predictions.shape != (len(pending),):
            raise ValueError(
                f"Predictor returned shape {predictions.shape}, expected {(len(pending),)}"
            )
        for index, prediction in zip(pending, predictions):
            if not np.isfinite(prediction):
                counts["nonfinite_prediction"] += 1
                prediction_cache[index] = float("inf")
            elif prediction < 0:
                counts["negative_prediction"] += 1
                prediction_cache[index] = float("inf")
            elif prediction < target_lower or prediction > target_upper:
                counts["outside_training_target_range"] += 1
                prediction_cache[index] = float("inf")
            else:
                prediction_cache[index] = float(prediction)
                valid_candidates_seen += 1

    cache_predictions([baseline_index])
    baseline_prediction = prediction_cache[baseline_index]
    baseline_valid = np.isfinite(baseline_prediction)
    if not baseline_valid:
        diagnostics["baseline"] = {
            "training_participant_id": baseline_donor_id,
            "valid": False,
            "nearest_context_distance_rms": distances[baseline_source_index],
        }
        raise NoValidRecommendationError(
            "The nearest training-template baseline has no valid in-range prediction",
            counts,
            sorted(support_feature_names | context_feature_names),
            valid_candidates_seen=valid_candidates_seen,
            baseline_valid=False,
            support_diagnostics=diagnostics,
        )

    specs = [GeneSpec("training_template", 0, len(search_inputs) - 1, "integer")]
    baseline_genes = {"training_template": baseline_index}

    def evaluate(population: np.ndarray) -> np.ndarray:
        indices = np.rint(population[:, 0]).astype(int)
        if (indices < 0).any() or (indices >= len(search_inputs)).any():
            raise ValueError("GA selected a training template outside the candidate library")
        counts["candidate_evaluations"] += len(indices)
        cache_predictions(indices.tolist())
        return np.asarray(
            [prediction_cache.get(index, float("inf")) for index in indices],
            dtype=float,
        )

    try:
        ga_result = run_genetic_algorithm(
            specs, baseline_genes, evaluate, config or GAConfig()
        )
    except NoValidCandidatesError as error:
        diagnostics["candidate_evaluations"] = counts["candidate_evaluations"]
        raise NoValidRecommendationError(
            "No valid prediction remained among supported training templates",
            counts,
            sorted(support_feature_names | context_feature_names),
            valid_candidates_seen=valid_candidates_seen,
            baseline_valid=baseline_valid,
            support_diagnostics=diagnostics,
        ) from error

    best_index = int(ga_result.best_genes["training_template"])
    diagnostics["candidate_evaluations"] = counts["candidate_evaluations"]
    diagnostics["baseline"] = {
        "training_participant_id": baseline_donor_id,
        "valid": True,
        "nearest_context_distance_rms": distances[baseline_source_index],
    }
    diagnostics["recommended_template"] = {
        "training_participant_id": search_donor_ids[best_index],
        "nearest_context_distance_rms": search_distances[best_index],
    }
    diagnostics["limitations"] = [
        "Donor trajectories come from the training split; transfer to another participant is an experimental scenario.",
        "The candidate library is small and observational; recommendations are not individualized interventions.",
        "Feature-wise min/max support does not guarantee joint distribution support.",
        "Predicted differences do not establish clinical benefit or causality.",
    ]
    baseline_plan = search_plans[baseline_index].copy()
    recommended_plan = search_plans[best_index].copy()
    validate_recommendation(
        baseline_plan, baseline_prediction, baseline_prediction
    )
    validate_recommendation(
        recommended_plan, ga_result.best_fitness, baseline_prediction
    )
    return RecommendationResult(
        participant_id=pid,
        baseline_plan=baseline_plan,
        recommended_plan=recommended_plan,
        baseline_prediction=baseline_prediction,
        recommended_prediction=ga_result.best_fitness,
        predicted_change=ga_result.best_fitness - baseline_prediction,
        ga_result=ga_result,
        imputed_input_features=[
            feature for feature in feature_cols
            if search_inputs.iloc[baseline_index][feature] is None
            or pd.isna(search_inputs.iloc[baseline_index][feature])
        ],
        rejected_candidates=counts,
        support_features_checked=list(feature_cols),
        fixed_context_out_of_support_features=sorted(context_feature_names),
        support_diagnostics=diagnostics,
        strategy="training_observed_trajectories",
        baseline_source_participant_id=baseline_donor_id,
        recommended_source_participant_id=search_donor_ids[best_index],
        limitations=[
            "The nearest training trajectory is a support-based comparator, not the participant's observed personal baseline.",
            "Donor trajectories come from the training split; transfer to another participant is an experimental scenario.",
            "The candidate library is small and observational; recommendations are not individualized interventions.",
            "Feature-wise min/max support does not guarantee joint distribution support.",
            "Predicted differences do not establish clinical benefit or causality.",
        ],
    )


def recommend(
    history_d1_d6: pd.DataFrame,
    participant_profile: pd.Series,
    model,
    preprocessor,
    *,
    training_wide: pd.DataFrame,
    training_participant_ids: Sequence[int],
    config: GAConfig | None = None,
    predict_fn: Callable[[pd.DataFrame], Sequence[float]] | None = None,
    strategy: Literal["training_templates", "portion_scales"] = "training_templates",
) -> RecommendationResult:
    """Optimize a three-day plan using complete behavior templates from training.

    The default template strategy preserves observed nutrient/count dependencies and
    keeps participant meal times and wearable-derived activity fixed. The optional
    portion_scales strategy uses local computational bounds, not clinical limits.
    """
    pid, history = _validate_history(history_d1_d6, participant_profile)
    reference = _historical_reference(history)
    if reference.isna().any():
        missing_history = reference[reference.isna()].index.tolist()
        raise _blocked_history(
            f"Cannot construct a complete historical reference; missing: {missing_history}",
            missing_history,
        )
    meal_hours = [float(reference[f"{meal}_hour"]) for meal in P.MEAL_TYPES]
    if not meal_hours[0] <= meal_hours[1] <= meal_hours[2]:
        raise _blocked_history(
            "Historical mean meal times are not chronological; refusing to create an arbitrary schedule",
            [f"{meal}_hour" for meal in P.MEAL_TYPES],
        )
    if not hasattr(preprocessor, "feature_cols"):
        raise TypeError("Preprocessor must expose feature_cols")
    feature_cols = list(preprocessor.feature_cols)
    if not feature_cols or len(feature_cols) != getattr(model, "n_features", len(feature_cols)):
        raise ValueError("Model and preprocessor feature counts are incompatible")
    input_clip = getattr(model, "input_clip", None)
    if input_clip is not None and (not np.isfinite(input_clip) or input_clip <= 0):
        raise ValueError(f"Invalid model input_clip: {input_clip}")

    if predict_fn is None:
        import model as M
        predict_fn = lambda frame: M.predict(model, frame, preprocessor, clip=input_clip)

    # All support references are derived from training participants only.
    training_ids = set(int(value) for value in training_participant_ids)
    training = training_wide.loc[training_wide["participant_id"].isin(training_ids)].copy()
    if training.empty:
        raise ValueError("No training participants found for support checks")
    if "target_d9_gl_mean" not in training.columns:
        raise ValueError("Training wide data must include target_d9_gl_mean for support checks")
    training_targets = pd.to_numeric(training["target_d9_gl_mean"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(training_targets).all():
        raise ValueError("Training D9 targets must be finite for support checks")
    target_lower, target_upper = float(training_targets.min()), float(training_targets.max())
    missing_training_features = sorted(set(feature_cols) - set(training.columns))
    if missing_training_features:
        raise ValueError(f"Training wide data is missing model features: {missing_training_features}")
    training_scaled = preprocessor.transform(training, clip=None)
    if list(training_scaled.columns) != feature_cols:
        raise ValueError("Training support feature order differs from the model feature order")
    genetic_support_cols = _genetic_feature_columns(feature_cols)
    if not genetic_support_cols:
        raise ValueError("No model features are available for genetic support checks")
    fixed_support_cols = [column for column in feature_cols if column not in genetic_support_cols]
    if strategy == "training_templates":
        return _recommend_from_training_templates(
            pid,
            history,
            participant_profile,
            reference,
            model,
            preprocessor,
            training,
            training_scaled,
            feature_cols,
            genetic_support_cols,
            fixed_support_cols,
            target_lower,
            target_upper,
            predict_fn,
            config,
        )
    if strategy != "portion_scales":
        raise ValueError(f"Unsupported recommendation strategy: {strategy}")
    support_counts = {
        "outside_training_feature_support": 0,
        "outside_training_fixed_context_support": 0,
        "nonfinite_prediction": 0,
        "negative_prediction": 0,
        "outside_training_target_range": 0,
    }
    support_feature_names: set[str] = set()
    context_feature_names: set[str] = set()
    valid_candidates_seen = 0
    evaluated_candidates = 0
    candidate_scaled_batches: list[pd.DataFrame] = []
    candidate_gene_batches: list[np.ndarray] = []

    # Derive discrete snack bounds only from training participants; never inspect test labels.
    count_columns = [f"d{day}_n_snacks" for day in PLAN_DAYS]
    bounds = observed_feature_bounds(training, training_ids, count_columns)
    max_snacks = max(int(np.floor(bounds[column][1])) for column in count_columns)
    specs = _gene_specs(reference, max_snacks)
    baseline_genes = _baseline_genes(reference, specs, max_snacks)
    raw_main_meal_count = reference["n_meals"] - reference["n_snacks"]
    if raw_main_meal_count < 0:
        raise ValueError("Historical meal counts are inconsistent (n_meals < n_snacks)")
    main_meal_count = int(np.rint(raw_main_meal_count))

    def candidate_rows(population: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        frames = []
        names = [spec.name for spec in specs]
        for chromosome in population:
            values = dict(zip(names, chromosome))
            plan = _decode_plan(values, reference, main_meal_count)
            frames.append(build_wide_input(history, participant_profile, plan))
        candidates = pd.concat(frames, ignore_index=True)
        missing = sorted(set(feature_cols) - set(candidates.columns))
        if missing:
            raise ValueError(f"Candidate inputs are missing model features: {missing}")
        for column in feature_cols:
            try:
                candidates[column] = pd.to_numeric(candidates[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Model feature {column} is not numeric") from exc
        unbounded = preprocessor.transform(candidates, clip=None)
        transformed = preprocessor.transform(candidates, clip=input_clip)
        if (
            list(unbounded.columns) != feature_cols
            or list(transformed.columns) != feature_cols
            or unbounded.shape != (len(population), len(feature_cols))
            or transformed.shape != (len(population), len(feature_cols))
        ):
            raise ValueError("Preprocessor output shape/order is incompatible with the model")
        if not np.isfinite(unbounded.to_numpy(dtype=float)).all() or not np.isfinite(
            transformed.to_numpy(dtype=float)
        ).all():
            raise ValueError("Preprocessor produced non-finite model inputs")
        return candidates, unbounded, transformed

    baseline_matrix = np.asarray([[baseline_genes[spec.name] for spec in specs]], dtype=float)
    baseline_input, baseline_unbounded, _ = candidate_rows(baseline_matrix)
    imputed_input_features = [
        column for column in feature_cols if baseline_input[column].isna().any()
    ]
    baseline_violations = feature_support_violations(
        baseline_unbounded, training_scaled, genetic_support_cols
    )[0]
    baseline_context_violations = feature_support_violations(
        baseline_unbounded, training_scaled, fixed_support_cols
    )[0] if fixed_support_cols else []
    support_feature_names.update(baseline_violations)
    context_feature_names.update(baseline_context_violations)

    def evaluate(population: np.ndarray) -> np.ndarray:
        nonlocal valid_candidates_seen, evaluated_candidates
        candidates, unbounded, _ = candidate_rows(population)
        evaluated_candidates += len(population)
        candidate_scaled_batches.append(unbounded.copy())
        candidate_gene_batches.append(population.copy())
        candidate_violations = feature_support_violations(
            unbounded, training_scaled, genetic_support_cols
        )
        context_violations = feature_support_violations(
            unbounded, training_scaled, fixed_support_cols
        ) if fixed_support_cols else [[] for _ in range(len(population))]
        for names in candidate_violations:
            support_feature_names.update(names)
        for names in context_violations:
            context_feature_names.update(names)

        context_supported = np.asarray(
            [not names for names in context_violations], dtype=bool
        )
        support_counts["outside_training_fixed_context_support"] += int(
            (~context_supported).sum()
        )
        supported = np.asarray(
            [
                not genetic_names and not context_names
                for genetic_names, context_names in zip(
                    candidate_violations, context_violations
                )
            ],
            dtype=bool,
        )
        support_counts["outside_training_feature_support"] += int((~supported).sum())
        scores = np.full(len(population), np.inf, dtype=float)
        valid_indices = np.flatnonzero(supported)
        if not len(valid_indices):
            return scores

        predictions = np.asarray(predict_fn(candidates.iloc[valid_indices]), dtype=float)
        if predictions.shape != (len(valid_indices),):
            raise ValueError(
                f"Predictor returned shape {predictions.shape}, expected {(len(valid_indices),)}"
            )
        for index, prediction in zip(valid_indices, predictions):
            if not np.isfinite(prediction):
                support_counts["nonfinite_prediction"] += 1
            elif prediction < 0:
                support_counts["negative_prediction"] += 1
            elif prediction < target_lower or prediction > target_upper:
                support_counts["outside_training_target_range"] += 1
            else:
                scores[index] = prediction
                valid_candidates_seen += 1
        return scores

    def build_support_diagnostics() -> dict:
        if candidate_scaled_batches:
            all_candidates = pd.concat(candidate_scaled_batches, ignore_index=True)
            all_genes = np.concatenate(candidate_gene_batches, axis=0)
        else:
            all_candidates = baseline_unbounded.copy()
            all_genes = baseline_matrix.copy()
        categories = {
            feature: _support_feature_category(feature) for feature in feature_cols
        }
        gene_map = {
            feature: _genes_affecting_feature(feature) for feature in feature_cols
        }
        all_feature_support = feature_support_diagnostics(
            all_candidates,
            training_scaled,
            feature_cols,
            scaler=getattr(preprocessor, "scaler", None),
            scaler_features=getattr(preprocessor, "feature_cols", None),
            categories=categories,
            affected_genes=gene_map,
        )
        baseline_support = feature_support_diagnostics(
            baseline_unbounded,
            training_scaled,
            feature_cols,
            scaler=getattr(preprocessor, "scaler", None),
            scaler_features=getattr(preprocessor, "feature_cols", None),
            categories=categories,
            affected_genes=gene_map,
        )
        joint = joint_support_diagnostics(
            all_candidates,
            training_scaled,
            {
                "all_model_features": feature_cols,
                "genetically_controlled_features": genetic_support_cols,
            },
        )
        theoretical_ranges = _theoretical_gene_ranges(
            specs,
            baseline_genes,
            reference,
            main_meal_count,
            genetic_support_cols,
        )
        gene_reachability = []
        for feature, reachable in theoretical_ranges.items():
            observed = training[feature].dropna().to_numpy(dtype=float)
            if not len(observed):
                continue
            training_min, training_max = float(observed.min()), float(observed.max())
            overlap = max(reachable[0], training_min) <= min(
                reachable[1], training_max
            )
            gene_reachability.append({
                "feature": feature,
                "category": _support_feature_category(feature),
                "affected_genes": _genes_affecting_feature(feature),
                "theoretical_gene_range_raw": list(reachable),
                "training_observed_range_raw": [training_min, training_max],
                "gene_bounds_can_reach_training_range": overlap,
            })
        gene_reachability.sort(
            key=lambda item: (
                item["gene_bounds_can_reach_training_range"],
                item["feature"],
            )
        )
        gene_distributions = []
        for index, spec in enumerate(specs):
            values = all_genes[:, index]
            gene_distributions.append({
                "gene": spec.name,
                "kind": spec.kind,
                "lower": spec.lower,
                "upper": spec.upper,
                "baseline": float(baseline_matrix[0, index]),
                "evaluated_min": float(values.min()),
                "evaluated_max": float(values.max()),
            })
        categories_with_violations: dict[str, dict[str, int]] = {}
        for item in all_feature_support["features"]:
            group = categories_with_violations.setdefault(
                item["category"], {"features": 0, "violation_events": 0}
            )
            group["features"] += int(item["violations"] > 0)
            group["violation_events"] += item["violations"]
        return {
            "support_rule": "exact feature-wise training min/max before input clipping",
            "training_participant_count": len(training),
            "candidate_evaluations": evaluated_candidates,
            "feature_category_totals": categories_with_violations,
            "per_feature": all_feature_support,
            "baseline": baseline_support,
            "joint_support": joint,
            "gene_reachability": gene_reachability,
            "gene_distributions": gene_distributions,
            "limitations": [
                "The per-feature interval check does not guarantee joint distribution support.",
                "Nearest-neighbor RMS distances and leave-one-out percentiles are diagnostic heuristics, not calibrated acceptance probabilities.",
                "Support distances are approximate raw feature units reconstructed from standardized model inputs.",
                "These are computational support checks, not clinical or nutritional bounds.",
            ],
        }

    try:
        ga_result = run_genetic_algorithm(specs, baseline_genes, evaluate, config)
    except NoValidCandidatesError as exc:
        support_diagnostics = build_support_diagnostics()
        raise NoValidRecommendationError(
            "No candidate remained within training feature and target support",
            support_counts,
            sorted(support_feature_names | context_feature_names),
            valid_candidates_seen=valid_candidates_seen,
            baseline_valid=False,
            support_diagnostics=support_diagnostics,
        ) from exc
    baseline_valid = np.isfinite(ga_result.baseline_fitness)
    support_diagnostics = build_support_diagnostics()
    if not baseline_valid:
        raise NoValidRecommendationError(
            "The prospective baseline is outside training support; no comparable recommendation is returned",
            support_counts,
            sorted(support_feature_names | context_feature_names),
            valid_candidates_seen=valid_candidates_seen,
            baseline_valid=False,
            support_diagnostics=support_diagnostics,
        )

    baseline_plan = _decode_plan(baseline_genes, reference, main_meal_count)
    recommended_plan = _decode_plan(ga_result.best_genes, reference, main_meal_count)
    validate_recommendation(
        baseline_plan, ga_result.baseline_fitness, ga_result.baseline_fitness
    )
    validate_recommendation(
        recommended_plan, ga_result.best_fitness, ga_result.baseline_fitness
    )
    return RecommendationResult(
        participant_id=pid,
        baseline_plan=baseline_plan,
        recommended_plan=recommended_plan,
        baseline_prediction=ga_result.baseline_fitness,
        recommended_prediction=ga_result.best_fitness,
        predicted_change=ga_result.best_fitness - ga_result.baseline_fitness,
        ga_result=ga_result,
        imputed_input_features=imputed_input_features,
        rejected_candidates=support_counts,
        support_features_checked=feature_cols,
        fixed_context_out_of_support_features=sorted(context_feature_names),
        support_diagnostics=support_diagnostics,
        limitations=[
            "Predictions are model estimates, not evidence of clinical benefit or causality.",
            "Meal amounts vary by computational multipliers [0.5, 1.5], not clinical limits.",
            "Wearable-derived activity features are held at the participant's historical mean.",
            "Some future meal-level columns were removed as constant during wide-model preprocessing.",
            "Candidates outside training support or the training target range are rejected.",
        ],
        strategy="portion_scales",
    )

