# A Rashomon Perspective on the Robustness–Privacy Trade-off for Interpretable Models

This repository contains the official code for reproducing all experiments from our paper.

## Repository Structure

```
├── kl_simulation/            # KL divergence synthetic experiments (Figure 5)
├── rashomon_core/            # Core Rashomon set framework and experiments
├── reconstruction_attack/    # Privacy/reconstruction attacks (§6.2, §6.3, Appendix D.1)
├── tree_robustness/          # Tree-based robustness experiments (§6.1, Appendix D.2)
├── nn_robustness/            # Neural network robustness experiments (Appendix D.3)
└── nn_privacy/               # Combined NN robustness-privacy experiments (Appendix D.4)
```

Each directory contains its own README with detailed instructions for running the specific experiments.

## Requirements

- Python 3.8+
- [Gurobi](https://www.gurobi.com/) (free academic license) — required for tree-based optimization experiments

### Installation

```bash
pip install -r requirements.txt
```

> **Note**: PyTorch is required for neural network experiments (`robustness_nn/`, `rob_priv_nn/`). 
> See [PyTorch installation guide](https://pytorch.org/get-started/locally/) for platform-specific instructions if the default `pip install torch` does not work for your system.

## Quick Start

### 1. Synthetic Simulation Experiments (Figure 5)

```bash
cd kl_simulation
python simu_run.py
python simu_plot.py
```

### 2. Privacy Reconstruction Experiments (§6.2, §6.3, Appendix D.1)

```bash
cd reconstruction_attack
python data_extraction_from_rf_experiments.py --expe_id <config_id>
python plot_results.py
```

Each configuration has a unique ID for easy parallel execution. See [reconstruction_attack/README.md](reconstruction_attack/README.md) for details.

### 3. Tree Robustness Experiments (§6.1, Appendix D.2)

```bash
cd tree_robustness
python run_exp.py \
  --dataset compas \
  --encoder threshold_guess \
  --metrics_config config/metrics_0_1.yaml \
  --output_dir out/ \
  --skip_confirm \
  --random_state 10 \
  --retrain \
  --reset_results \
  --fold 0 \
  RSET \
  --rset_eps 0.03
```

To evaluate and generate results:

```bash
python run_result.py --output_dir out/ --dataset_list compas,fico
```

### 4. Neural Network Robustness Experiments (Appendix D.3)

```bash
cd nn_robustness
python run_awp.py
python run_experiment.py
python plot.py
```

### 5. Combined NN Robustness-Privacy Experiments (Appendix D.4)

```bash
cd nn_privacy
python experiments/generate_rashomon_sets.py
python experiments/adversarial_robustness.py
python experiments/privacy_experiment.py
python plotting/plot_combined.py
```

## Datasets

The experiments use the following publicly available datasets (included in `data/` folders):
- [Adult Income](https://archive.ics.uci.edu/ml/datasets/adult)
- [COMPAS Recidivism](https://github.com/propublica/compas-analysis)
- [FICO Credit Scoring](https://community.fico.com/s/explainable-machine-learning-challenge)
- [Default Credit](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
- [Diabetes](https://archive.ics.uci.edu/ml/datasets/diabetes)
- [Bank Marketing](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgments

The privacy reconstruction experiments are adapted from the [DRAFT repository](https://github.com/vidalt/DRAFT) with significant modifications for our experimental setup.
