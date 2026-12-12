# AI4BE Assignment 1

**English** · [Türkçe](README.tr.md)

Predict energy use intensity (EUI) and operational energy (OE) from BIM simulation data using Ridge linear regression, M5 Prime and Random Forest. [Assignment architecture](docs/ARCHITECTURE.md)

## Set up and check

Use Python 3.12. The setup script creates `.venv-ai4be/` and installs and checks the versions in `requirements.txt`.

```bash
bash scripts/setup.sh
source .venv-ai4be/bin/activate
python -m unittest discover -s tests -v
python part1.py --quick
```

Quick results go to `runs/smoke/`. Add `--part 1 --target EUI --model LR --output runs/smoke-eui-lr` for a smaller check. Use `PYTHON_BIN=/path/to/python3.12 bash scripts/setup.sh` to select another Python 3.12 executable.

## Run the experiments

- Verify that **COA, EP and BSOA** are the three methods assigned to your group. The project uses them alongside GA and PSO. Part 1 also compares Optuna.
- Confirm the OE period. The source workbook labels OE in kBtu. The assignment requests kBtu/year. The `raw` mode preserves source values. Choose `annualized` if the source values are confirmed to be lifetime totals, which the code divides by the recorded lifespan.

```bash
python part1.py --part all --iterations 1000 --oe-unit raw
```

The full run uses `runs/grouped/`. To continue an interrupted run, repeat the same command with `--resume`. The checkpoint requires unchanged training code, inputs, package versions and experiment settings. Use `--output runs/<run-name>` for a different run. The targeted `rerun_oe_ga_only.py` command uses the same Part 2 workflow and defaults to `runs/oe-ga/`.

## Build the submission

Use the local `config/submission-members.csv` file. If needed, copy `config/submission-members.example.csv` and enter each member’s student number and name. This file stays outside Git.

```bash
python generate_report_figures.py
python build_submission.py
```

The graph command writes PNG and SVG files under the chosen run. The submission command takes one complete 1,000-iteration run and writes the Word report and student-number ZIP under `submission/`.

## Project layout

| Path | Contents |
| --- | --- |
| `ai4be/` | Data, models, optimization, experiments and reporting |
| `data/source/` | EUI and OE ARFFs and the source spreadsheet |
| `docs/` | Architecture and local assignment PDF |
| `tests/` | Regression checks |
| `runs/`, `archive/legacy/` | Grouped runs and earlier row-based outputs |

The initial setup targets a local coursework repository. Origin configuration and publishing are separate operations.
