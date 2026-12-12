"""Command-line entry points for the grouped experiments."""
import argparse
from pathlib import Path

from .config import FULL_ITERATIONS, MODELS, RUNS, TARGETS, TUNERS
from .data import load_dataset
from .experiments import run_experiments
from .storage import RunStore, run_settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("1", "2", "all"), default="all")
    parser.add_argument("--iterations", type=int, default=FULL_ITERATIONS)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--target", choices=TARGETS, action="append")
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--optimizer", choices=TUNERS, action="append")
    parser.add_argument("--oe-unit", choices=("raw", "annualized"), default="raw",
                        help="Choose annualized only if the source OE is confirmed to be lifetime kBtu.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Run one iteration in a separate results directory")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.quick:
        args.iterations = 1
    if args.iterations < 1 or args.population < 10 or args.folds < 2:
        parser.error("Use iterations >= 1, population >= 10, and folds >= 2.")
    if args.part == "2" and args.optimizer and "OPTUNA" in args.optimizer:
        parser.error("Part 2 uses the five metaheuristics. Optuna is available in Part 1.")
    output = args.output or RUNS / ("smoke" if args.quick else "grouped")
    try:
        datasets = [load_dataset(target, args.folds, args.oe_unit) for target in TARGETS]
        settings = run_settings(args.iterations, args.population, args.folds, args.oe_unit, args.quick)
        store = RunStore(output, settings, args.resume)
        run_experiments(store, datasets, args.part, args.target or TARGETS,
                        args.model or MODELS, args.optimizer or TUNERS)
        store.export(datasets)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Results: {output.resolve()}")
