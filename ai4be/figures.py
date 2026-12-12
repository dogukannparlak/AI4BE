"""Render consistent plots from the exported experiment results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import RUNS

COLORS = {"Baseline": "#555555", "OPTUNA": "#A35C00", "GA": "#276FBF", "PSO": "#9A2850",
          "COA": "#19776C", "EP": "#6345A2", "BSOA": "#526022"}


def units(target, oe_unit):
    if target == "EUI":
        return "kBtu/ft²/year"
    return "kBtu/year" if oe_unit == "annualized" else "raw kBtu"


def best_by_cv(metrics):
    tuned = metrics.loc[metrics.optimizer != "Baseline"]
    return tuned.sort_values(["best_cv_r2", "optimizer"], ascending=[False, True])


def _save(fig, path, formats):
    fig.tight_layout()
    for suffix in formats:
        fig.savefig(path.with_suffix("." + suffix), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _convergence(curves, score, title, path, formats):
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for method, rows in curves.groupby("optimizer"):
        rows = rows.sort_values("iteration")
        axis_label = f"{method} ({rows[score].iloc[-1]:.5f})"
        for ax in (full, zoom):
            ax.plot(rows.iteration, rows[score], label=axis_label, color=COLORS[method], linewidth=1.5)
    final = curves.sort_values("iteration").groupby("optimizer")[score].last()
    spread = max(float(final.max() - final.min()) * .15, .0005)
    zoom.set_ylim(final.min() - spread, final.max() + spread)
    full.set_title("Full range")
    zoom.set_title("Final score range")
    fig.suptitle(title)
    for ax in (full, zoom):
        ax.set_xlabel("Epoch / trial")
        ax.set_ylabel("CV R²" if score == "best_cv_r2" else "Fitness (lower is better)")
        ax.grid(alpha=.2)
    full.legend(fontsize=7)
    _save(fig, path, formats)


def _diagnostics(rows, target, model, method, oe_unit, path, formats):
    unit = units(target, oe_unit)
    fig, (actual, residual) = plt.subplots(1, 2, figsize=(9, 4))
    for label in ("Baseline", method):
        selected = rows[rows.optimizer == label]
        color = COLORS[label]
        actual.scatter(selected.actual, selected.predicted, label=label, alpha=.65, color=color)
        residual.scatter(selected.predicted, selected.residual, label=label, alpha=.65, color=color)
    low = min(rows.actual.min(), rows.predicted.min())
    high = max(rows.actual.max(), rows.predicted.max())
    actual.plot([low, high], [low, high], color=".35", linestyle="--")
    actual.set(xlabel=f"Actual ({unit})", ylabel=f"Predicted ({unit})", title="Actual vs. predicted")
    residual.axhline(0, color=".35", linestyle="--")
    residual.set(xlabel=f"Predicted ({unit})", ylabel=f"Actual minus predicted ({unit})", title="Residuals")
    actual.legend(fontsize=8)
    fig.suptitle(f"{target} / {model} test predictions")
    _save(fig, path, formats)


def generate_figures(directory, output=None):
    directory = directory.resolve()
    output = output or directory / "Report_Figures"
    settings = json.loads((directory / "run_settings.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    formats = ("png", "svg")
    paths = []
    if (directory / "convergence.csv").exists():
        curves = pd.read_csv(directory / "convergence.csv")
        metrics = pd.read_csv(directory / "part1_metrics.csv")
        predictions = pd.read_csv(directory / "part1_predictions.csv")
        for (target, model), rows in curves.groupby(["target", "model"]):
            path = output / f"part1_convergence_{target}_{model}"
            _convergence(rows, "best_cv_r2", f"{target} / {model} hyperparameter search", path, formats)
            paths.append(path.with_suffix(".png"))
            group = metrics.loc[(metrics.target == target) & (metrics.model == model)]
            method = best_by_cv(group).iloc[0].optimizer
            mask = ((predictions.target == target) & (predictions.model == model)
                    & predictions.optimizer.isin(["Baseline", method]))
            path = output / f"part1_diagnostics_{target}_{model}"
            _diagnostics(predictions.loc[mask], target, model, method, settings["oe_unit"], path, formats)
            paths.append(path.with_suffix(".png"))
    if (directory / "part2_convergence.csv").exists():
        curves = pd.read_csv(directory / "part2_convergence.csv")
        for target, rows in curves.groupby("target"):
            path = output / f"part2_convergence_{target}"
            _convergence(rows, "best_fitness", f"{target} feature selection", path, formats)
            paths.append(path.with_suffix(".png"))
    if not paths:
        raise ValueError(f"No completed experiments to plot in {directory}")
    return paths


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RUNS / "grouped")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        paths = generate_figures(args.results, args.output)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Generated {len(paths)} PNG and {len(paths)} SVG figures in {paths[0].parent}")
