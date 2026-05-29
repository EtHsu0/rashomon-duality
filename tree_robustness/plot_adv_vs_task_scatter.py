"""
Figure 1: Adversarial Accuracy vs Task Accuracy for all trees in the Rashomon Set.

For each dataset, we:
1. Fit a Rashomon set (TREEFARMS) on binarized features
2. For all trees (downsampled to 100,000 if larger), compute:
   - Task accuracy on test set (Y axis)
   - Adversarial accuracy under attack targeted at the optimal tree (X axis)
3. Plot as a point cloud / scatter
"""
import sys
import os
import logging
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from module.datasets import DatasetLoader
from module.threshold_guess import ThresholdGuess
from module.model import RsetWrapper, KantchModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
DATASETS = {
    "compas": {"lamb": 0.01, "depth_budget": 5, "eps": 0.05},
    "fico": {"lamb": 0.02, "depth_budget": 5, "eps": 0.05},
    "default-credit": {"lamb": 0.0125, "depth_budget": 5, "eps": 0.05},
}
MAX_TREES = 100_000
ATTACK_EPSILON = 0.1
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ThresholdGuess params (same as run_exp defaults)
GUESS_PARAMS = {
    "n_estimators": 40,
    "max_depth": 1,
}


def run_dataset(dataset_name, config):
    """Run the full pipeline for a single dataset."""
    logger.info("=" * 60)
    logger.info("Dataset: %s", dataset_name)
    logger.info("=" * 60)

    rng = np.random.default_rng(RANDOM_STATE)

    # Load dataset
    dataset = DatasetLoader(dataset_name, random_state=RANDOM_STATE)
    X, y = dataset.X, dataset.y

    # Normalize features to [0, 1] so L-inf epsilon is meaningful
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Binarize with ThresholdGuess
    encoder = ThresholdGuess(GUESS_PARAMS, random_state=RANDOM_STATE)
    encoder.fit(X_train, y_train, feat=dataset.feat_name)
    X_train_bin = encoder.transform(X_train)
    X_test_bin = encoder.transform(X_test)

    # Fit Rashomon set
    rset_config = {
        "regularization": config["lamb"],
        "depth_budget": config["depth_budget"],
        "rashomon_bound_adder": config["eps"],
        "allow_small_reg": True,
    }
    model = RsetWrapper(rset_config)
    model.fit(X_train_bin, y_train)
    model.find_special_tree(rng)

    ntrees = model.ntrees()
    logger.info("Number of trees in Rashomon set: %d", ntrees)

    # Downsample if needed
    if ntrees > MAX_TREES:
        indices = np.sort(rng.choice(ntrees, MAX_TREES, replace=False))
        # Ensure optimal tree is included
        optimal_idx_in_set = model.special_tree.get("optimal_tree", 0)
        if optimal_idx_in_set not in indices:
            indices = np.sort(np.append(indices, optimal_idx_in_set))
    else:
        indices = np.arange(ntrees)
    logger.info("Evaluating %d trees", len(indices))

    # Get optimal tree and generate adversarial examples in CONTINUOUS space
    # The attack targets the optimal tree with the encoder (binarizes internally)
    optimal_tree = model.get_optimal_tree(encoder=encoder)
    optimal_json = optimal_tree.to_json()
    kantch_model = KantchModel(optimal_json, 2)

    # Generate adversarial examples on raw (continuous) test data
    options = {"epsilon": ATTACK_EPSILON, "disable_progress_bar": True}
    X_adv_raw = kantch_model.adversarial_examples(
        X_test.copy(), y_test.copy(), options=options, order=np.inf
    )

    # Binarize the adversarial examples
    X_adv_bin = encoder.transform(X_adv_raw)

    # Compute task accuracy and adversarial accuracy for each tree
    task_accs = []
    adv_accs = []

    for i, idx in enumerate(indices):
        tree = model.get_tree(idx)

        # Task accuracy on clean test data
        y_pred = tree.predict(X_test_bin)
        task_acc = np.mean(y_pred == y_test)
        task_accs.append(task_acc)

        # Adversarial accuracy (accuracy on adversarial examples)
        y_pred_adv = tree.predict(X_adv_bin)
        adv_acc = np.mean(y_pred_adv == y_test)
        adv_accs.append(adv_acc)

        if (i + 1) % 10000 == 0:
            logger.info("  Processed %d / %d trees", i + 1, len(indices))

    task_accs = np.array(task_accs)
    adv_accs = np.array(adv_accs)

    # Find optimal tree index in our subset
    optimal_idx_in_set = model.special_tree.get("optimal_tree", 0)
    optimal_in_subset = np.where(indices == optimal_idx_in_set)[0]

    logger.info("Task acc range: [%.4f, %.4f]", task_accs.min(), task_accs.max())
    logger.info("Adv acc range: [%.4f, %.4f]", adv_accs.min(), adv_accs.max())

    return {
        "task_accs": task_accs,
        "adv_accs": adv_accs,
        "optimal_idx": optimal_in_subset[0] if len(optimal_in_subset) > 0 else None,
        "ntrees_total": ntrees,
        "ntrees_eval": len(indices),
    }


def main():
    results = {}
    for ds_name, config in DATASETS.items():
        results[ds_name] = run_dataset(ds_name, config)

    # Plot
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4.5))
    if len(DATASETS) == 1:
        axes = [axes]

    for idx, (ds_name, res) in enumerate(results.items()):
        ax = axes[idx]
        ax.scatter(
            res["adv_accs"], res["task_accs"],
            s=2, alpha=0.15, rasterized=True, color="tab:blue", label="Rashomon Set"
        )

        # Highlight optimal tree
        if res["optimal_idx"] is not None:
            ax.scatter(
                res["adv_accs"][res["optimal_idx"]],
                res["task_accs"][res["optimal_idx"]],
                s=80, color="red", marker="*", zorder=5, label="Optimal Tree"
            )

        ax.set_xlabel("Adversarial Accuracy", fontsize=13)
        if idx == 0:
            ax.set_ylabel("Task Accuracy", fontsize=13)
        ax.set_title(ds_name.replace("-", " ").title(), fontsize=14)
        ax.legend(fontsize=10, loc="lower left")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=11)

    plt.tight_layout()
    os.makedirs("figures", exist_ok=True)
    out_path = "figures/adv_vs_task_accuracy.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved figure to %s", out_path)


if __name__ == "__main__":
    main()
