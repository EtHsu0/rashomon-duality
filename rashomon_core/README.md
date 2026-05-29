# Rashomon Duality: Privacy and Robustness

Research code for experiments on Rashomon sets, data reconstruction privacy attacks (DRAFT), and adversarial robustness in tree ensembles.

## Setup

```bash
pip install numpy pandas scikit-learn scipy matplotlib gmpy2 treefarms gosdt
```

Ensure dataset CSV files are in `data/` directory.

## Quick Start

### Run Single Experiment

```bash
python experiments/run_experiments.py \
    --dataset compas \
    --rule farthest \
    --n_estimators 10 \
    --max_depth 4 \
    --seed 42
```

### Generate Plots

```bash
python plotting/plot_results.py --dataset compas
```

## Directory Structure

```
rashomon-duality/
├── src/                      # Core library
│   ├── tree_classifier.py
│   ├── models.py             # Rashomon set wrappers
│   ├── draft.py              # Data reconstruction
│   ├── verification/         # Adversarial attacks
│   └── utils.py
│
├── experiments/
│   ├── config.py             # Dataset configurations
│   ├── run_experiments.py    # Main runner
│   └── precompute_rashomon.py
│
├── plotting/
│   └── plot_results.py
│
├── data/                     # CSV files (not included, see below)
├── results/                  # JSON outputs
└── figures/                  # Generated plots
```

## Data

Place the following CSV datasets in `data/`:
- `adult.csv`, `bank-marketing.csv`, `compas.csv`, `default-credit.csv`, `diabetes.csv`, `fico.csv`

## Arguments

**run_experiments.py:**
- `--dataset`: compas, adult, fico, bank-marketing, default_credit, diabetes
- `--rule`: random, closest, farthest, increment, sparsest, densest
- `--n_estimators`: Number of trees
- `--max_depth`: Tree depth (default: 4)
- `--seed`: Random seed (0-4)
- `--timeout`: Solver timeout in seconds (default: 18000)
- `--force_retrain`: Ignore cache
- `--debug`: Verbose output

**plot_results.py:**
- `--dataset`: Dataset name
- `--results_dir`: Input directory (default: results)
- `--output_dir`: Output directory (default: figures)
- `--max_trees`: Maximum trees to plot (default: 100)
- `--depth`: Tree depth (default: 4)

## Manual Workflow

### Phase 1: Precompute Rashomon Sets

```bash
python experiments/precompute_rashomon.py --dataset compas --depth 4 --seed 0
python experiments/check_cache.py
```

### Phase 2: Run Experiments

```bash
python experiments/run_experiments.py --dataset compas --rule farthest --n_estimators 10 --seed 0
```

## Tree Selection Strategies

- **random**: Random selection
- **closest**: Similar to optimal tree
- **farthest**: Maximally diverse
- **increment**: Incrementally spaced
- **sparsest**: Fewest leaves
- **densest**: Most leaves

## Performance

**Optimization:** Cache Rashomon sets by (dataset, depth, seed) to avoid redundant training.

- **Before:** 4,500 TREEFARMS trainings per dataset (~40,500 CPU-hours for 6 datasets)
- **After:** 30 TREEFARMS trainings total (~270 CPU-hours for 6 datasets)
- **Speedup:** 150x

Cache files stored in `rashomon_cache/` (~10-500 MB each).
