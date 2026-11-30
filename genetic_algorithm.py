"""A small, batch-evaluated genetic algorithm for continuous and integer genes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class GeneSpec:
    name: str
    lower: float
    upper: float
    kind: Literal["continuous", "integer"] = "continuous"

    def __post_init__(self):
        if not self.name:
            raise ValueError("Gene names must not be empty")
        if not np.isfinite(self.lower) or not np.isfinite(self.upper) or self.lower > self.upper:
            raise ValueError(f"Invalid bounds for {self.name}: {self.lower}, {self.upper}")
        if self.kind not in ("continuous", "integer"):
            raise ValueError(f"Unsupported gene kind: {self.kind}")
        if self.kind == "integer" and (
            not float(self.lower).is_integer() or not float(self.upper).is_integer()
        ):
            raise ValueError(f"Integer gene {self.name} requires integer bounds")


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 30
    generations: int = 30
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    tournament_size: int = 3
    elitism: int = 1
    patience: int = 10
    seed: int = 42

    def __post_init__(self):
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not 0 <= self.crossover_rate <= 1 or not 0 <= self.mutation_rate <= 1:
            raise ValueError("Crossover and mutation rates must be between 0 and 1")
        if self.tournament_size < 1 or not 1 <= self.elitism < self.population_size:
            raise ValueError("Invalid tournament_size or elitism")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size must not exceed population_size")
        if self.patience < 1:
            raise ValueError("patience must be positive")


@dataclass
class GAResult:
    best_genes: dict[str, float | int]
    best_fitness: float
    baseline_fitness: float
    history: list[dict[str, float | int]]
    invalid_solutions: int
    generations_run: int
    seed: int


BatchEvaluator = Callable[[np.ndarray], Sequence[float] | np.ndarray]


class NoValidCandidatesError(ValueError):
    def __init__(self, invalid_solutions: int, generations_run: int):
        self.invalid_solutions = invalid_solutions
        self.generations_run = generations_run
        super().__init__(
            f"All candidate evaluations were invalid across {generations_run} generations "
            f"({invalid_solutions} rejected evaluations)"
        )


def validate_chromosome(chromosome: Sequence[float], specs: Sequence[GeneSpec]) -> np.ndarray:
    """Return a validated 1-D float representation; never silently repair external input."""
    genes = np.asarray(chromosome, dtype=float)
    if genes.shape != (len(specs),):
        raise ValueError(f"Expected {len(specs)} genes, got shape {genes.shape}")
    if not np.isfinite(genes).all():
        raise ValueError("Chromosome contains non-finite values")
    for value, spec in zip(genes, specs):
        if value < spec.lower or value > spec.upper:
            raise ValueError(f"Gene {spec.name}={value} outside [{spec.lower}, {spec.upper}]")
        if spec.kind == "integer" and not float(value).is_integer():
            raise ValueError(f"Gene {spec.name} must be an integer")
    return genes


def select_tournament(population: np.ndarray, fitness: np.ndarray, rng: np.random.Generator,
                      tournament_size: int = 3) -> np.ndarray:
    if population.ndim != 2 or fitness.shape != (len(population),):
        raise ValueError("Population and fitness dimensions do not match")
    if not 1 <= tournament_size <= len(population):
        raise ValueError("Invalid tournament_size")
    contenders = rng.choice(len(population), size=tournament_size, replace=False)
    winner = contenders[np.argmin(fitness[contenders])]
    return population[winner].copy()


def crossover(parent_a: Sequence[float], parent_b: Sequence[float], specs: Sequence[GeneSpec],
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    a = validate_chromosome(parent_a, specs)
    b = validate_chromosome(parent_b, specs)
    child_a, child_b = a.copy(), b.copy()
    for i, spec in enumerate(specs):
        if spec.kind == "integer":
            if rng.random() < 0.5:
                child_a[i], child_b[i] = b[i], a[i]
        else:
            alpha = rng.random()
            child_a[i] = alpha * a[i] + (1 - alpha) * b[i]
            child_b[i] = alpha * b[i] + (1 - alpha) * a[i]
    return _repair(child_a, specs), _repair(child_b, specs)


def mutate(chromosome: Sequence[float], specs: Sequence[GeneSpec], rng: np.random.Generator,
           mutation_rate: float = 0.1) -> np.ndarray:
    genes = validate_chromosome(chromosome, specs).copy()
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1")
    for i, spec in enumerate(specs):
        if rng.random() >= mutation_rate or spec.lower == spec.upper:
            continue
        if spec.kind == "integer":
            lo, hi = int(spec.lower), int(spec.upper)
            choices = np.delete(np.arange(lo, hi + 1), int(genes[i]) - lo)
            if len(choices):
                genes[i] = rng.choice(choices)
        else:
            genes[i] += rng.normal(0, 0.1 * (spec.upper - spec.lower))
    return _repair(genes, specs)


def _repair(genes: np.ndarray, specs: Sequence[GeneSpec]) -> np.ndarray:
    for i, spec in enumerate(specs):
        genes[i] = np.clip(genes[i], spec.lower, spec.upper)
        if spec.kind == "integer":
            genes[i] = np.rint(genes[i])
    return genes


def run_genetic_algorithm(
    specs: Sequence[GeneSpec],
    baseline: Mapping[str, float | int] | Sequence[float],
    evaluate_candidates: BatchEvaluator,
    config: GAConfig | None = None,
) -> GAResult:
    """Minimize a batched evaluator. The baseline is always included in generation zero."""
    if not specs:
        raise ValueError("At least one gene is required")
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("Gene names must be unique")
    config = config or GAConfig()
    if isinstance(baseline, Mapping):
        if set(baseline) != set(names):
            raise ValueError("Baseline keys must exactly match gene names")
        baseline_vector = np.asarray([baseline[n] for n in names], dtype=float)
    else:
        baseline_vector = np.asarray(baseline, dtype=float)
    baseline_vector = validate_chromosome(baseline_vector, specs)

    rng = np.random.default_rng(config.seed)
    population = np.empty((config.population_size, len(specs)), dtype=float)
    population[0] = baseline_vector
    for i in range(1, config.population_size):
        for j, spec in enumerate(specs):
            if spec.kind == "integer":
                population[i, j] = rng.integers(int(spec.lower), int(spec.upper) + 1)
            else:
                population[i, j] = rng.uniform(spec.lower, spec.upper)

    invalid_solutions = 0
    history: list[dict[str, float | int]] = []
    best_genes = baseline_vector.copy()
    best_fitness = float("inf")
    baseline_fitness = float("inf")
    stale_generations = 0
    generations_run = 0

    for generation in range(config.generations):
        scores = np.asarray(evaluate_candidates(population.copy()), dtype=float).copy()
        if scores.shape != (config.population_size,):
            raise ValueError(
                f"Evaluator must return {config.population_size} scores, got shape {scores.shape}"
            )
        invalid = ~np.isfinite(scores)
        invalid_solutions += int(invalid.sum())
        scores[invalid] = float("inf")
        if generation == 0:
            baseline_fitness = float(scores[0])

        generation_best_index = int(np.argmin(scores))
        generation_best = float(scores[generation_best_index])
        improved = generation_best < best_fitness - 1e-12
        if improved:
            best_fitness = generation_best
            best_genes = population[generation_best_index].copy()
            stale_generations = 0
        else:
            stale_generations += 1

        finite_scores = scores[np.isfinite(scores)]
        history.append({
            "generation": generation,
            "best_fitness": generation_best,
            "mean_fitness": float(finite_scores.mean()) if len(finite_scores) else float("inf"),
            "invalid_solutions": int(invalid.sum()),
            "diversity": float(np.mean(np.std(population, axis=0))),
        })
        generations_run = generation + 1
        if stale_generations >= config.patience or generation + 1 >= config.generations:
            break

        ranked = np.argsort(scores)
        next_population = [population[i].copy() for i in ranked[:config.elitism]]
        while len(next_population) < config.population_size:
            p1 = select_tournament(population, scores, rng, config.tournament_size)
            p2 = select_tournament(population, scores, rng, config.tournament_size)
            if rng.random() < config.crossover_rate:
                children = crossover(p1, p2, specs, rng)
            else:
                children = (p1.copy(), p2.copy())
            for child in children:
                child = mutate(child, specs, rng, config.mutation_rate)
                next_population.append(child)
                if len(next_population) == config.population_size:
                    break
        population = np.asarray(next_population, dtype=float)

    if not np.isfinite(best_fitness):
        raise NoValidCandidatesError(invalid_solutions, generations_run)
    return GAResult(
        best_genes={name: (int(value) if spec.kind == "integer" else float(value))
                    for name, value, spec in zip(names, best_genes, specs)},
        best_fitness=best_fitness,
        baseline_fitness=baseline_fitness,
        history=history,
        invalid_solutions=invalid_solutions,
        generations_run=generations_run,
        seed=config.seed,
    )


def observed_feature_bounds(
    wide: "object",
    participant_ids: Sequence[int],
    gene_columns: Sequence[str],
) -> dict[str, tuple[float, float]]:
    """Compute train-participant bounds from observed D7-D9 columns; no test IDs are used."""
    frame = wide[wide["participant_id"].isin(participant_ids)]
    if frame.empty:
        raise ValueError("No training participants found for bounds")
    bounds = {}
    for column in gene_columns:
        if column not in frame:
            raise ValueError(f"Missing observed gene column: {column}")
        values = frame[column].dropna().astype(float)
        if values.empty:
            raise ValueError(f"No observed training values for gene: {column}")
        bounds[column] = (float(values.min()), float(values.max()))
    return bounds
