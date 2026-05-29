"""
Generate a comparison plot similar to Figure 3 from the paper.
Plots reconstruction_error vs n_trees for default_credit and fico,
with closest and farthest rules, showing mean ± std shading across seeds.
Compares old results vs new results.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

datasets = ["default_credit", "fico"]
rules = ["closest", "farthest"]
tree_counts = [1, 2, 3, 5, 10, 15, 20, 30, 40, 50]
seeds = [0, 1, 2, 3, 4]

new_results_dir = Path("./results")
# old_results_dir = Path("../plotting_delete_before_publish/results")  # removed


def load_results_all_seeds(results_dir, datasets, rules, tree_counts, seeds):
    """Load results from JSON files across all seeds, return mean and std."""
    data = {}
    for ds in datasets:
        data[ds] = {}
        for rule in rules:
            recon_per_tree = []
            adv_per_tree = []
            valid_trees = []
            for t in tree_counts:
                recon_vals = []
                adv_vals = []
                for s in seeds:
                    fname = f"{ds}_{t}_4_{s}_{rule}.json"
                    fpath = results_dir / fname
                    if fpath.exists():
                        with open(fpath) as f:
                            d = json.load(f)
                        recon_vals.append(d["values"]["mean-error"])
                        adv_vals.append(d["values"]["best_adv_accuracy"])
                if recon_vals:
                    recon_per_tree.append(recon_vals)
                    adv_per_tree.append(adv_vals)
                    valid_trees.append(t)
            data[ds][rule] = {
                "n_trees": valid_trees,
                "recon_mean": [np.mean(v) for v in recon_per_tree],
                "recon_std": [np.std(v) for v in recon_per_tree],
                "adv_mean": [np.mean(v) for v in adv_per_tree],
                "adv_std": [np.std(v) for v in adv_per_tree],
                "n_seeds": [len(v) for v in recon_per_tree],
            }
    return data


# Load both old and new results
new_data = load_results_all_seeds(new_results_dir, datasets, rules, tree_counts, seeds)
old_data = load_results_all_seeds(old_results_dir, datasets, rules, tree_counts, seeds)

# Create figure with 2 subplots (one per dataset)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

rule_colors = {"closest": "tab:blue", "farthest": "tab:red"}

for idx, ds in enumerate(datasets):
    ax = axes[idx]

    for rule in rules:
        color = rule_colors[rule]

        # Plot old results (dashed line, lighter shade)
        old = old_data[ds][rule]
        if old["n_trees"]:
            x = np.array(old["n_trees"])
            mean = np.array(old["recon_mean"])
            std = np.array(old["recon_std"])
            ax.plot(x, mean, linestyle="--", color=color, alpha=0.6, linewidth=1.5,
                    label=f"{rule} (old)")
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.1)

        # Plot new results (solid line, darker shade)
        new = new_data[ds][rule]
        if new["n_trees"]:
            x = np.array(new["n_trees"])
            mean = np.array(new["recon_mean"])
            std = np.array(new["recon_std"])
            ax.plot(x, mean, linestyle="-", color=color, alpha=0.9, linewidth=2,
                    label=f"{rule} (new)")
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)

    ax.set_xlabel("Number of Trees", fontsize=14)
    ax.set_ylabel("Reconstruction Error", fontsize=14)
    ax.set_title(ds.replace("_", " ").title(), fontsize=16)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.tick_params(axis="both", labelsize=12)

plt.tight_layout()
out_path = "./figures/figure3_comparison.png"
Path("./figures").mkdir(exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved to {out_path}")
plt.close()

# Print summary
print("\n=== Results Summary (mean ± std) ===")
for ds in datasets:
    print(f"\n--- {ds} ---")
    print(f"{'Rule':<10} {'Trees':<6} {'Old Recon':<20} {'New Recon':<20} {'Seeds(old/new)'}")
    for rule in rules:
        old = old_data[ds][rule]
        new = new_data[ds][rule]
        for t in tree_counts:
            old_str = new_str = "—"
            old_ns = new_ns = 0
            if t in old["n_trees"]:
                i = old["n_trees"].index(t)
                old_str = f"{old['recon_mean'][i]:.4f} ± {old['recon_std'][i]:.4f}"
                old_ns = old["n_seeds"][i]
            if t in new["n_trees"]:
                i = new["n_trees"].index(t)
                new_str = f"{new['recon_mean'][i]:.4f} ± {new['recon_std'][i]:.4f}"
                new_ns = new["n_seeds"][i]
            print(f"{rule:<10} {t:<6} {old_str:<20} {new_str:<20} {old_ns}/{new_ns}")
