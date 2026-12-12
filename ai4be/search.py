"""Seeded hyperparameter and feature subset searches."""
from dataclasses import dataclass
import json
from time import perf_counter

from mealpy import FloatVar
from mealpy.evolutionary_based import EP, GA
from mealpy.human_based import BSO
from mealpy.swarm_based import COA, PSO
import numpy as np
import optuna

from .config import RF_SELECTOR, SEED
from .models import score_cv


class CopyingSingleGA(GA.SingleGA):
    """Keep MEALPY's swap mutation from modifying shared parent solutions."""

    def selection_process__(self, list_fitness):
        first, second = super().selection_process__(list_fitness)
        return first.copy(), second.copy()


OPTIMIZERS = {"GA": CopyingSingleGA, "PSO": PSO.OriginalPSO, "COA": COA.OriginalCOA,
              "EP": EP.OriginalEP, "BSOA": BSO.OriginalBSO}


def decode(z: np.ndarray, model: str) -> dict:
    # MEALPY operators may occasionally return a solution outside FloatVar bounds.
    # Clip before decoding so the evaluated and reported parameters always respect
    # the declared search space.
    lo, hi = bounds(model)
    z = np.clip(np.asarray(z, dtype=float), np.asarray(lo), np.asarray(hi))
    if model == "LR":
        return {"alpha": 10 ** float(z[0]), "fit_intercept": bool(z[1] >= .5)}
    if model == "M5P":
        return {"max_depth": int(np.clip(round(z[0]), 2, 30)),
                "min_samples_leaf": int(np.clip(round(z[1]), 1, 12))}
    return {"n_estimators": int(np.clip(round(z[0]), 10, 200)),
            "max_depth": int(np.clip(round(z[1]), 2, 30)),
            "min_samples_leaf": int(np.clip(round(z[2]), 1, 10)),
            "max_features": float(np.clip(z[3], .3, 1.0))}


def bounds(model: str):
    if model == "LR":
        return [-4., 0.], [4., 1.]
    if model == "M5P":
        return [2., 1.], [30., 12.]
    return [10., 2., 1., .3], [200., 30., 10., 1.]


@dataclass
class SearchResult:
    choice: dict | tuple
    score: float
    history: list[dict]
    evaluations: int
    unique_evaluations: int
    seconds: float


def _run_search(method, iterations, population, limits, decode_choice, score_choice, direction, suggest=None):
    start = perf_counter()
    cache = {}
    calls = 0

    def evaluate(choice):
        nonlocal calls
        calls += 1
        key = json.dumps(choice, sort_keys=True)
        if key not in cache:
            value = score_choice(choice)
            if not np.isfinite(value):
                raise ValueError(f"{method} obtained a nonfinite objective")
            cache[key] = float(value)
        return cache[key]

    if method == "OPTUNA":
        history = []
        study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=SEED))

        def objective(trial):
            return evaluate(suggest(trial))

        def record(study, trial):
            history.append({"score": float(study.best_value), "choice": study.best_params})

        study.optimize(objective, n_trials=iterations, callbacks=[record], show_progress_bar=False)
        choice, reported = study.best_params, study.best_value
    else:
        options = {"BSOA": {"m_clusters": 2}, "GA": {"selection": "tournament", "k_way": .2}}
        optimizer = OPTIMIZERS[method](epoch=iterations, pop_size=population, **options.get(method, {}))
        low, high = limits
        problem = {"bounds": FloatVar(lb=low, ub=high, name="candidate"),
                   "minmax": "max" if direction == "maximize" else "min",
                   "obj_func": lambda solution: evaluate(decode_choice(solution)), "log_to": None}
        best = optimizer.solve(problem, seed=SEED)
        choice, reported = decode_choice(best.solution), best.target.fitness
        history = []
        for agent in optimizer.history.list_global_best:
            candidate = decode_choice(agent.solution)
            score = cache.get(json.dumps(candidate, sort_keys=True))
            if score is None or not np.isclose(score, agent.target.fitness, rtol=1e-8, atol=1e-10):
                raise RuntimeError(f"{method} convergence score does not match its recorded choice")
            history.append({"score": score, "choice": candidate})

    verified = cache.get(json.dumps(choice, sort_keys=True))
    if (len(history) != iterations or verified is None
            or not np.isclose(verified, reported, rtol=1e-8, atol=1e-10)
            or not np.isclose(verified, history[-1]["score"], rtol=1e-8, atol=1e-10)):
        raise RuntimeError(f"{method} final result does not match the evaluated choice and history")
    history[-1] = {"score": verified, "choice": choice}
    return SearchResult(choice, verified, history, calls, len(cache), perf_counter() - start)


def hyperparameters(data, model, method, iterations, population):
    X, y = data.rows("training")

    def suggest(trial):
        if model == "LR":
            return {"alpha": trial.suggest_float("alpha", 1e-4, 1e4, log=True),
                    "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False])}
        if model == "M5P":
            return {"max_depth": trial.suggest_int("max_depth", 2, 30),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12)}
        return {"n_estimators": trial.suggest_int("n_estimators", 10, 200),
                "max_depth": trial.suggest_int("max_depth", 2, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_float("max_features", .3, 1.)}

    return _run_search(method, iterations, population, bounds(model), lambda z: decode(z, model),
                       lambda params: score_cv(model, params, X, y, data.folds), "maximize", suggest)


def feature_selection(data, method, iterations, population):
    X, y = data.rows("training")
    names = tuple(X.columns)

    def features(solution):
        mask = np.asarray(solution) >= .5
        if not mask.any():
            mask[np.argmax(solution)] = True
        return tuple(names[i] for i in np.flatnonzero(mask))

    def fitness(cols):
        r2 = score_cv("RF", RF_SELECTOR, X[list(cols)], y, data.folds)
        return .9 * (1 - r2) + .1 * len(cols) / len(names)

    return _run_search(method, iterations, population, ([0.] * len(names), [1.] * len(names)),
                       features, fitness, "minimize")
