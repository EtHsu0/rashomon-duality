# KL Divergence Synthetic Simulation

This directory contains code for the synthetic simulation experiments that demonstrate the KL divergence between models in the Rashomon set. These experiments generate **Figure 1** in the paper.

## Overview

The simulation illustrates how the diversity of models in a Rashomon set affects the robustness-privacy trade-off. By generating synthetic data and training multiple models within a Rashomon set, we can analyze the distribution of model predictions and their implications for both adversarial robustness and privacy.

## Files

- `simu_run.py` - Main script to run the synthetic simulations
- `simu_plot.py` - Script to generate visualization plots from simulation results
- `rset_wrapper.py` - Wrapper for Rashomon set generation and management
- `tree_classifier.py` - Decision tree classifier implementation for experiments

## Running the Experiments

### Step 1: Run Simulations

Execute the simulation experiments:

```bash
python simu_run.py
```

This will:
- Generate synthetic datasets
- Train models within specified Rashomon sets
- Compute KL divergence metrics between models
- Save results for plotting

### Step 2: Generate Plots

Create visualization plots from the simulation results:

```bash
python simu_plot.py
```

This generates Figure 1 and related visualizations showing:
- KL divergence distributions
- Model diversity within Rashomon sets
- Trade-off relationships

## Expected Output

The scripts will generate:
- Numerical results showing KL divergence statistics
- Plot files (PNG/PDF format) corresponding to Figure 1 in the paper
- Summary statistics of the simulation results

## Configuration

You can modify simulation parameters in `simu_run.py`:
- Sample sizes
- Feature dimensions
- Rashomon set epsilon values
- Number of simulation runs

## Notes

- The simulation uses synthetic data to ensure reproducibility
- Results may vary slightly due to random initialization, but trends should be consistent
- Running time depends on the number of simulations and complexity of the Rashomon set enumeration
