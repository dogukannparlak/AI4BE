from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_SOURCE = ROOT / "data" / "source"
RUNS = ROOT / "runs"
TARGETS = {"EUI": "annual_energy_use_intensity", "OE": "operational_energy"}
MODELS = ("LR", "M5P", "RF")
METHODS = ("GA", "PSO", "COA", "EP", "BSOA")
TUNERS = ("OPTUNA", *METHODS)
SEED = 42
FULL_ITERATIONS = 1000
RF_SELECTOR = {"n_estimators": 25, "max_depth": 20, "min_samples_leaf": 1, "max_features": 0.8}
