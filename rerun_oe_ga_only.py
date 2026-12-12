"""Run OE–GA feature selection using the same protocol as all other methods."""
import sys

from ai4be.cli import main
from ai4be.config import RUNS

if __name__ == "__main__":
    args = sys.argv[1:]
    if not any(arg == "--output" or arg.startswith("--output=") for arg in args):
        directory = "oe-ga-smoke" if "--quick" in args else "oe-ga"
        args += ["--output", str(RUNS / directory)]
    main([*args, "--part", "2", "--target", "OE", "--optimizer", "GA"])
