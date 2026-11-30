import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import preprocessing as P
from ai_lab.validation import (
    feature_support_violations,
    feature_support_diagnostics,
    joint_support_diagnostics,
    validate_feature_frame,
    validate_model_bundle,
    validate_predictions,
    validate_recommendation,
)
from genetic_algorithm import (
    GAConfig,
    GeneSpec,
    NoValidCandidatesError,
    crossover,
    mutate,
    run_genetic_algorithm,
    select_tournament,
    validate_chromosome,
)
from recommendation import (
    NoValidRecommendationError,
    _genes_affecting_feature,
    _support_feature_category,
    recommend,
)


class FakeModel:
    n_features = 4


class FakePreprocessor:
    feature_cols = [
        "hist_gl_mean",
        "hist_hr_mean",
        "d9_dinner_calories",
        "d9_carbs_total",
    ]

    def transform(self, frame, clip=None):
        return frame.reindex(columns=self.feature_cols).astype(float)


def _fitness(population):
    return np.square(population[:, 0] - 0.25) + np.square(population[:, 1] + 0.5)


def _run(specs, config):
    return run_genetic_algorithm(
        specs, {"x": 0.0, "y": 0.0}, _fitness, config
    )


def _history_and_profile():
    rows = []
    for day in P.INPUT_DAYS:
        row = {
            "participant_id": 101,
            "day": day,
            "day_complete": True,
            "n_meals": 4,
            "n_snacks": 1,
            "breakfast_hour": 8.0,
            "lunch_hour": 12.0,
            "dinner_hour": 18.0,
            "hr_mean": 72.0,
            "mets_mean": 1.4,
            "active_min": 60.0,
            "cal_activity_sum": 1800.0,
            "gl_mean": 110.0 + day,
            "gl_std": 20.0,
            "gl_min": 70.0,
            "gl_max": 180.0,
            "gl_cv": 18.0,
            "tir": 70.0,
            "tar": 20.0,
            "tbr": 10.0,
        }
        amounts = {
            "breakfast": (200.0, 30.0, 20.0, 8.0, 5.0),
            "lunch": (500.0, 60.0, 30.0, 15.0, 8.0),
            "dinner": (600.0, 70.0, 35.0, 20.0, 9.0),
            "snack": (100.0, 15.0, 5.0, 3.0, 2.0),
        }
        for meal, nutrients in amounts.items():
            for name, value in zip(P.NUTRIENTS, nutrients):
                row[f"{meal}_{name}"] = value
        row["cal_total"] = sum(x[0] for x in amounts.values())
        for i, nutrient in enumerate(("carbs", "protein", "fat", "fiber"), start=1):
            row[f"{nutrient}_total"] = sum(x[i] for x in amounts.values())
        rows.append(row)
    return pd.DataFrame(rows), pd.Series({"participant_id": 101})


def _training_wide(*, constant_model_features=False):
    if constant_model_features:
        dinner_calories = [700.0, 700.0, 700.0]
        carbs_total = [200.0, 200.0, 200.0]
    else:
        dinner_calories = [500.0, 700.0, 550.0]
        carbs_total = [150.0, 200.0, 160.0]
    return pd.DataFrame({
        "participant_id": [1, 2, 3],
        "d7_n_snacks": [0, 2, 1],
        "d8_n_snacks": [0, 2, 1],
        "d9_n_snacks": [0, 2, 1],
        "hist_gl_mean": [100.0, 130.0, 115.0],
        "hist_hr_mean": [70.0, 80.0, 75.0],
        "d9_dinner_calories": dinner_calories,
        "d9_carbs_total": carbs_total,
        "target_d9_gl_mean": [80.0, 140.0, 110.0],
    })


def _training_template_wide():
    training = _training_wide()
    training["target_d9_gl_mean"] = [80.0, 82.0, 140.0]
    meal_values = {
        "breakfast": (200.0, 30.0, 20.0, 8.0, 5.0),
        "lunch": (500.0, 60.0, 30.0, 15.0, 8.0),
        "snack": (100.0, 15.0, 5.0, 3.0, 2.0),
    }
    for _, donor in training.iterrows():
        dinner_carbs = donor["d9_carbs_total"] - 30.0 - 60.0 - 15.0
        for day in (7, 8, 9):
            daily = {
                **{f"{meal}_{nutrient}": value
                   for meal, values in meal_values.items()
                   for nutrient, value in zip(P.NUTRIENTS, values)},
                "dinner_calories": donor["d9_dinner_calories"],
                "dinner_carbs": dinner_carbs,
                "dinner_protein": 35.0,
                "dinner_fat": 20.0,
                "dinner_fiber": 9.0,
                "breakfast_hour": 8.0,
                "lunch_hour": 12.0,
                "dinner_hour": 18.0,
                "n_meals": 4,
                "n_snacks": 1,
                "hr_mean": 72.0,
                "mets_mean": 1.4,
                "active_min": 60.0,
                "cal_activity_sum": 1800.0,
            }
            daily["cal_total"] = sum(
                daily[f"{meal}_calories"] for meal in ("breakfast", "lunch", "dinner", "snack")
            )
            for nutrient in ("carbs", "protein", "fat", "fiber"):
                daily[f"{nutrient}_total"] = sum(
                    daily[f"{meal}_{nutrient}"]
                    for meal in ("breakfast", "lunch", "dinner", "snack")
                )
            for feature in P.BEHAVIOR_FEATURES:
                training.loc[training["participant_id"] == donor["participant_id"],
                             f"d{day}_{feature}"] = daily[feature]
    return training


def _recommendation_result(predict_fn=None, *, constant_model_features=False):
    history, profile = _history_and_profile()
    config = GAConfig(population_size=30, generations=20, seed=7, patience=20)
    return recommend(
        history, profile, FakeModel(), FakePreprocessor(),
        training_wide=_training_wide(constant_model_features=constant_model_features),
        training_participant_ids=[1, 2, 3],
        config=config,
        predict_fn=predict_fn or (lambda frame: np.full(len(frame), 110.0)),
        strategy="portion_scales",
    )


def test_input_data_integrity():
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert validate_feature_frame(frame, ["a", "b"]) == {
        "rows": 2, "features": 2, "missing_values": 0
    }
    with pytest.raises(ValueError, match="Missing required"):
        validate_feature_frame(frame, ["a", "missing"])


def test_non_finite_input_values_are_rejected():
    with pytest.raises(ValueError, match="infinite"):
        validate_feature_frame(pd.DataFrame({"x": [1.0, np.inf]}), ["x"])
    with pytest.raises(ValueError, match="missing"):
        validate_feature_frame(pd.DataFrame({"x": [1.0, np.nan]}), ["x"], allow_missing_values=False)


def test_preprocessing_history_is_invariant_to_future_changes():
    periods = 12 * 1440
    timestamps = pd.date_range("2022-01-01", periods=periods, freq="min")
    minute = np.arange(periods)
    libre = 110.0 + np.sin(minute / 40.0)
    dexcom = libre + 30.0
    future = timestamps >= timestamps[6 * 1440]
    meal_type = np.full(periods, None, dtype=object)
    nutrients = {name: np.full(periods, np.nan) for name in P.NUTRIENTS}
    for day in range(12):
        index = day * 1440 + 8 * 60
        meal_type[index] = "breakfast"
        nutrients["calories"][index] = 300.0
        nutrients["carbs"][index] = 40.0
        nutrients["protein"][index] = 15.0
        nutrients["fat"][index] = 8.0
        nutrients["fiber"][index] = np.nan if day == 0 else (2.0 if day < 6 else 90.0)

    raw = pd.DataFrame({
        "timestamp": timestamps,
        "libre_gl": libre,
        "dexcom_gl": dexcom,
        "hr": 70.0,
        "cal_activity": 1.2,
        "mets": np.where(future, 10.0, np.nan),
        "meal_type": meal_type,
        **nutrients,
        "amount_consumed": np.nan,
    })
    changed = raw.copy()
    changed.loc[future, "dexcom_gl"] += 40.0
    changed.loc[future, "cal_activity"] = 12.0
    changed.loc[future, "mets"] = 100.0
    future_meals = future & changed["meal_type"].notna()
    changed.loc[future_meals, "fiber"] = 80.0

    cleaned, stats = P.clean_participant(raw, 501)
    changed_cleaned, changed_stats = P.clean_participant(changed, 501)
    daily = P.build_daily_features(cleaned)
    changed_daily = P.build_daily_features(changed_cleaned)
    history_columns = ["day", *P.BEHAVIOR_FEATURES, *P.GLUCOSE_FEATURES]
    history = daily.loc[daily["day"].between(1, 6), history_columns].reset_index(drop=True)
    changed_history = changed_daily.loc[
        changed_daily["day"].between(1, 6), history_columns
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(history, changed_history, check_exact=True)
    assert stats["dexcom_minus_libre_median"] == pytest.approx(30.0)
    assert changed_stats["dexcom_minus_libre_median"] == pytest.approx(30.0)
    assert stats["kcal_per_met"] == changed_stats["kcal_per_met"] == pytest.approx(1.2)
    assert daily.loc[daily["day"] == 1, "breakfast_fiber"].iloc[0] == pytest.approx(2.0)


def test_feature_compatibility():
    validate_model_bundle(FakeModel(), FakePreprocessor(), FakePreprocessor.feature_cols)
    with pytest.raises(ValueError, match="feature names/order"):
        validate_model_bundle(FakeModel(), FakePreprocessor(), ["d9_carbs_total"])
    with pytest.raises(ValueError, match="expects"):
        validate_model_bundle(type("BadModel", (), {"n_features": 2})(), FakePreprocessor())


def test_prediction_shape_and_values():
    assert np.array_equal(validate_predictions([100.0, 110.0], 2), [100.0, 110.0])
    with pytest.raises(ValueError, match="shape"):
        validate_predictions([100.0], 2)
    with pytest.raises(ValueError, match="non-finite"):
        validate_predictions([np.nan], 1)


def test_training_feature_support_rejects_out_of_range_values():
    training = pd.DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]})
    candidates = pd.DataFrame({"a": [1.5, 2.1], "b": [15.0, 9.0]})
    assert feature_support_violations(candidates, training, ["a", "b"]) == [
        [],
        ["a", "b"],
    ]


def test_fixed_future_meal_times_are_not_classified_as_genes():
    assert _support_feature_category("d7_lunch_hour") == "fixed_future_feature"
    assert _genes_affecting_feature("d7_lunch_hour") == []
    assert _support_feature_category("d7_lunch_calories") == "gene_controlled_future_feature"
    assert _genes_affecting_feature("d7_lunch_calories") == ["d7_scale_lunch"]


def test_support_diagnostics_report_rates_distances_and_joint_reference():
    training = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [10.0, 15.0, 20.0]})
    candidates = pd.DataFrame({"a": [-0.5, 1.0], "b": [15.0, 21.0]})
    summary = feature_support_diagnostics(
        candidates,
        training,
        ["a", "b"],
        categories={"a": "gene", "b": "derived"},
        affected_genes={"b": ["scale_lunch"]},
    )
    by_feature = {entry["feature"]: entry for entry in summary["features"]}
    assert by_feature["a"]["violations"] == 1
    assert by_feature["a"]["violation_percent"] == 50.0
    assert by_feature["a"]["max_distance_outside_raw_approx"] == 0.5
    assert by_feature["b"]["category"] == "derived"
    assert by_feature["b"]["affected_genes"] == ["scale_lunch"]
    joint = joint_support_diagnostics(
        candidates, training, {"toy": ["a", "b"]}
    )
    assert joint["toy"]["candidate_count"] == 2
    assert joint["toy"]["interpretation"] == (
        "exploratory_distance_heuristic_not_an_acceptance_guarantee"
    )


def test_support_diagnostics_reconstruct_raw_units_without_scaler_feature_names():
    training = pd.DataFrame({"a": [10.0, 20.0, 30.0], "b": [100.0, 150.0, 200.0]})
    scaler = StandardScaler().fit(training.to_numpy())
    candidate_raw = pd.DataFrame({"a": [5.0], "b": [210.0]})
    candidate_scaled = pd.DataFrame(
        scaler.transform(candidate_raw.to_numpy()),
        columns=["a", "b"],
    )
    training_scaled = pd.DataFrame(
        scaler.transform(training.to_numpy()),
        columns=["a", "b"],
    )
    summary = feature_support_diagnostics(
        candidate_scaled,
        training_scaled,
        ["a", "b"],
        scaler=scaler,
        scaler_features=["a", "b"],
    )
    by_feature = {entry["feature"]: entry for entry in summary["features"]}
    assert by_feature["a"]["training_min_raw_approx"] == pytest.approx(10.0)
    assert by_feature["a"]["candidate_min_raw_approx"] == pytest.approx(5.0)
    assert by_feature["b"]["training_max_raw_approx"] == pytest.approx(200.0)
    assert by_feature["b"]["candidate_max_raw_approx"] == pytest.approx(210.0)


def test_chromosome_bounds_and_discrete_types():
    specs = [GeneSpec("portion", 0.5, 1.5), GeneSpec("snacks", 0, 4, "integer")]
    assert np.array_equal(validate_chromosome([1.0, 2], specs), [1.0, 2.0])
    with pytest.raises(ValueError, match="outside"):
        validate_chromosome([2.0, 2], specs)
    with pytest.raises(ValueError, match="integer"):
        validate_chromosome([1.0, 1.5], specs)


def test_tournament_selection_returns_best_when_all_compete():
    population = np.array([[0.0], [1.0], [2.0]])
    selected = select_tournament(
        population, np.array([3.0, 1.0, 2.0]), np.random.default_rng(1), tournament_size=3
    )
    assert np.array_equal(selected, [1.0])


def test_crossover_preserves_gene_bounds_and_integer_types():
    specs = [GeneSpec("x", -2.0, 2.0), GeneSpec("count", 0, 6, "integer")]
    children = crossover([0.0, 2], [1.0, 4], specs, np.random.default_rng(4))
    for child in children:
        validate_chromosome(child, specs)


def test_mutation_preserves_bounds_and_discrete_types():
    specs = [GeneSpec("x", 0.0, 1.0), GeneSpec("count", 0, 5, "integer")]
    for seed in range(10):
        child = mutate([0.5, 2], specs, np.random.default_rng(seed), mutation_rate=1.0)
        validate_chromosome(child, specs)


def test_same_seed_produces_deterministic_search():
    specs = [GeneSpec("x", -1.0, 1.0), GeneSpec("y", -1.0, 1.0)]
    config = GAConfig(population_size=20, generations=12, seed=17, patience=12)
    first, second = _run(specs, config), _run(specs, config)
    assert first.best_genes == second.best_genes
    assert first.best_fitness == second.best_fitness
    assert first.history == second.history


def test_elitism_preserves_best_fitness_across_generations():
    specs = [GeneSpec("x", -1.0, 1.0), GeneSpec("y", -1.0, 1.0)]
    result = _run(specs, GAConfig(population_size=20, generations=15, seed=2, patience=15))
    values = [entry["best_fitness"] for entry in result.history]
    assert all(current <= previous for previous, current in zip(values, values[1:]))


def test_recommendation_plan_is_valid_and_complete():
    result = _recommendation_result()
    validate_recommendation(
        result.recommended_plan, result.recommended_prediction, result.baseline_prediction
    )
    assert result.recommended_plan["day"].tolist() == [7, 8, 9]
    assert result.recommended_plan["n_snacks"].map(lambda value: float(value).is_integer()).all()


def test_recommendation_compares_optimizer_with_baseline():
    result = _recommendation_result()
    assert result.baseline_prediction == result.ga_result.baseline_fitness
    assert result.recommended_prediction <= result.baseline_prediction
    assert result.predicted_change == result.recommended_prediction - result.baseline_prediction


def test_training_template_search_uses_supported_training_plans_and_context_baseline():
    history, profile = _history_and_profile()
    result = recommend(
        history,
        profile,
        FakeModel(),
        FakePreprocessor(),
        training_wide=_training_template_wide(),
        training_participant_ids=[1, 2, 3],
        config=GAConfig(population_size=6, generations=4, seed=3),
        predict_fn=lambda frame: (
            100.0 + (frame["d9_dinner_calories"].to_numpy(dtype=float) - 500.0) / 100.0
        ),
    )
    assert result.strategy == "training_observed_trajectories"
    assert result.baseline_source_participant_id == 3
    assert result.recommended_source_participant_id == 1
    assert result.baseline_prediction == pytest.approx(100.5)
    assert result.recommended_prediction == pytest.approx(100.0)
    validate_recommendation(
        result.recommended_plan,
        result.recommended_prediction,
        result.baseline_prediction,
    )


def test_recommendation_rejects_inconsistent_snack_count():
    result = _recommendation_result()
    invalid_plan = result.recommended_plan.copy()
    invalid_plan.loc[invalid_plan["day"] == 7, "n_snacks"] = 0
    with pytest.raises(ValueError, match="Snack nutrients"):
        validate_recommendation(
            invalid_plan, result.recommended_prediction, result.baseline_prediction
        )


def test_recommendation_rejects_positive_snack_count_without_snack_calories():
    result = _recommendation_result()
    invalid_plan = result.recommended_plan.copy()
    invalid_plan.loc[invalid_plan["day"] == 7, "n_snacks"] = 1
    for nutrient in P.NUTRIENTS:
        invalid_plan.loc[invalid_plan["day"] == 7, f"snack_{nutrient}"] = 0.0
    with pytest.raises(ValueError, match="Snack calories must be positive"):
        validate_recommendation(
            invalid_plan, result.recommended_prediction, result.baseline_prediction
        )


def test_recommendation_rejects_negative_predictions_without_fitness():
    with pytest.raises(NoValidRecommendationError) as error:
        _recommendation_result(lambda frame: np.full(len(frame), -1.0))
    assert error.value.rejected_candidates["negative_prediction"] > 0
    assert error.value.valid_candidates_seen == 0
    assert "No candidate remained" in str(error.value)
    assert error.value.support_diagnostics["candidate_evaluations"] > 0
    assert error.value.support_diagnostics["baseline"]["features_with_violations"] == 0


def test_recommendation_rejects_nonfinite_predictions_without_fitness():
    with pytest.raises(NoValidRecommendationError) as error:
        _recommendation_result(lambda frame: np.full(len(frame), np.nan))
    assert error.value.rejected_candidates["nonfinite_prediction"] > 0
    assert error.value.valid_candidates_seen == 0


def test_recommendation_rejects_predictions_outside_training_target_range():
    with pytest.raises(NoValidRecommendationError) as error:
        _recommendation_result(lambda frame: np.full(len(frame), 500.0))
    assert error.value.rejected_candidates["outside_training_target_range"] > 0
    assert error.value.valid_candidates_seen == 0


def test_recommendation_reports_no_baseline_if_outside_training_support():
    with pytest.raises(NoValidRecommendationError) as error:
        _recommendation_result(
            lambda frame: np.full(len(frame), 110.0),
            constant_model_features=True,
        )
    assert not error.value.baseline_valid
    assert error.value.valid_candidates_seen == 0
    assert "d9_dinner_calories" in error.value.out_of_support_features


def test_recommendation_rejects_fixed_context_outside_training_support():
    history, profile = _history_and_profile()
    history["hr_mean"] = 60.0
    predictor_calls = []
    with pytest.raises(NoValidRecommendationError) as error:
        recommend(
            history,
            profile,
            FakeModel(),
            FakePreprocessor(),
            training_wide=_training_wide(),
            training_participant_ids=[1, 2, 3],
            config=GAConfig(population_size=6, generations=2, seed=3),
            predict_fn=lambda frame: predictor_calls.append(len(frame))
            or np.full(len(frame), 110.0),
            strategy="portion_scales",
        )
    assert predictor_calls == []
    assert error.value.rejected_candidates["outside_training_fixed_context_support"] > 0
    assert "hist_hr_mean" in error.value.out_of_support_features
    assert not error.value.baseline_valid


def test_genetic_algorithm_raises_when_every_fitness_is_invalid():
    specs = [GeneSpec("x", 0.0, 1.0)]
    with pytest.raises(NoValidCandidatesError) as error:
        run_genetic_algorithm(
            specs,
            {"x": 0.5},
            lambda candidates: np.full(len(candidates), np.inf),
            GAConfig(population_size=4, generations=3, patience=2, seed=1),
        )
    assert error.value.invalid_solutions > 0
    assert error.value.generations_run == 2

