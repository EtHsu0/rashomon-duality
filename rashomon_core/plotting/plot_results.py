"""
Unified plotting script for Rashomon set experiment results.

Generates plots showing:
- Reconstruction error vs. number of trees
- Adversarial accuracy vs. reconstruction error
- Comparison across different tree selection strategies
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def parse_args():
    parser = argparse.ArgumentParser(description='Plot experiment results')
    parser.add_argument('--dataset', type=str, required=True,
                       choices=["adult", "bank-marketing", "compas", "default_credit", "diabetes", "fico"],
                       help='Dataset to plot')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory containing result JSON files')
    parser.add_argument('--output_dir', type=str, default='figures',
                       help='Directory to save figures')
    parser.add_argument('--max_trees', type=int, default=200,
                       help='Maximum number of trees to plot')
    parser.add_argument('--depth', type=int, default=4,
                       help='Tree depth to analyze')
    return parser.parse_args()


def load_results(dataset_name, results_dir, val_trees, val_depths, val_seeds, rule_list):
    """Load all results for a dataset."""
    results_dict = {}
    missing_files = []
    
    for rule in rule_list + ["random_baseline"]:
        results_dict[rule] = {}
        
        for n_estimators in val_trees:
            results_dict[rule][n_estimators] = {}
            
            for max_depth in val_depths:
                errors = []
                adv_accs = []
                
                for seed in val_seeds:
                    # Handle special seed cases
                    current_seed = 6 if dataset_name == "default_credit" and seed == 3 else seed
                    current_seed = 8 if dataset_name == "bank-marketing" and seed == 4 else current_seed
                    
                    filename = f"{dataset_name}_{n_estimators}_{max_depth}_{current_seed}_{rule}.json"
                    filepath = os.path.join(results_dir, filename)
                    
                    if os.path.exists(filepath):
                        try:
                            with open(filepath, 'r') as f:
                                data = json.load(f)
                            
                            if "values" not in data:
                                continue
                            
                            vals = data["values"]
                            
                            # Get reconstruction error
                            if rule == "random_baseline":
                                error = vals.get("random_error")
                            else:
                                error = vals.get("mean-error")
                                
                            # Only include OPTIMAL solutions
                            solve_status = vals.get("solve_status", "OPTIMAL")
                            if solve_status == "OPTIMAL" and error is not None:
                                errors.append(error)
                                
                                # Get adversarial accuracy
                                adv_acc = vals.get("best_adv_accuracy")
                                if adv_acc is not None:
                                    adv_accs.append(adv_acc)
                        except (json.JSONDecodeError, KeyError) as e:
                            continue
                    else:
                        missing_files.append(filename)
                
                # Store averages
                if errors:
                    results_dict[rule][n_estimators][max_depth] = {
                        'mean_error': np.mean(errors),
                        'std_error': np.std(errors),
                        'mean_adv_acc': np.mean(adv_accs) if adv_accs else None,
                        'std_adv_acc': np.std(adv_accs) if adv_accs else None,
                    }
    
    if missing_files:
        print(f"Warning: {len(missing_files)} files missing")
    
    return results_dict


def plot_reconstruction_error_vs_trees(results_dict, dataset_name, depth, max_trees, output_dir):
    """Plot reconstruction error vs number of trees."""
    
    rule_list = ["densest", "sparsest", "closest", "increment", "farthest", "random"]
    colors = {
        "densest": "#1f77b4",
        "sparsest": "#ff7f0e",
        "closest": "#2ca02c",
        "increment": "#d62728",
        "farthest": "#9467bd",
        "random": "#8c564b",
        "random_baseline": "#e377c2",
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Get x-axis values (number of trees)
    all_trees = sorted([n for rule in rule_list for n in results_dict[rule].keys() if n <= max_trees])
    x_vals = sorted(set(all_trees))
    
    # Plot each rule
    for rule in rule_list:
        y_vals = []
        y_errs = []
        x_plot = []
        
        for n_trees in x_vals:
            if n_trees in results_dict[rule] and str(depth) in results_dict[rule][n_trees]:
                data = results_dict[rule][n_trees][str(depth)]
                y_vals.append(data['mean_error'])
                y_errs.append(data['std_error'])
                x_plot.append(n_trees)
        
        if x_plot:
            ax.plot(x_plot, y_vals, marker='o', label=rule, color=colors.get(rule, None),
                   linewidth=2, markersize=4)
            # Optionally add error bars (can be noisy)
            # ax.fill_between(x_plot, 
            #                 np.array(y_vals) - np.array(y_errs),
            #                 np.array(y_vals) + np.array(y_errs),
            #                 alpha=0.2, color=colors.get(rule, None))
    
    # Plot random baseline
    if "random_baseline" in results_dict and x_vals:
        baseline_vals = []
        for n_trees in x_vals:
            if n_trees in results_dict["random_baseline"] and str(depth) in results_dict["random_baseline"][n_trees]:
                baseline_vals.append(results_dict["random_baseline"][n_trees][str(depth)]['mean_error'])
        
        if baseline_vals:
            baseline_mean = np.mean(baseline_vals)
            ax.axhline(y=baseline_mean, color=colors["random_baseline"], 
                      linestyle='--', linewidth=2, label='random baseline')
    
    ax.set_xlabel('Number of Trees', fontsize=12)
    ax.set_ylabel('Reconstruction Error', fontsize=12)
    ax.set_title(f'Reconstruction Error vs. Trees - {dataset_name} (depth={depth})', fontsize=14)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{dataset_name}_depth{depth}_reconstruction_error.png"
    filepath = os.path.join(output_dir, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Saved: {filepath}")
    plt.close()


def plot_adversarial_vs_reconstruction(results_dict, dataset_name, depth, max_trees, output_dir):
    """Plot adversarial accuracy vs reconstruction error."""
    
    rule_list = ["densest", "sparsest", "closest", "increment", "farthest", "random"]
    colors = {
        "densest": "#1f77b4",
        "sparsest": "#ff7f0e",
        "closest": "#2ca02c",
        "increment": "#d62728",
        "farthest": "#9467bd",
        "random": "#8c564b",
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for rule in rule_list:
        x_vals = []  # reconstruction errors
        y_vals = []  # adversarial accuracies
        
        for n_trees in sorted(results_dict[rule].keys()):
            if n_trees > max_trees:
                continue
            if str(depth) in results_dict[rule][n_trees]:
                data = results_dict[rule][n_trees][str(depth)]
                if data['mean_adv_acc'] is not None:
                    x_vals.append(data['mean_error'])
                    y_vals.append(data['mean_adv_acc'])
        
        if x_vals:
            ax.scatter(x_vals, y_vals, label=rule, color=colors.get(rule, None),
                      s=50, alpha=0.7)
    
    ax.set_xlabel('Reconstruction Error', fontsize=12)
    ax.set_ylabel('Best Adversarial Accuracy', fontsize=12)
    ax.set_title(f'Adversarial Accuracy vs. Reconstruction Error - {dataset_name} (depth={depth})', 
                fontsize=14)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{dataset_name}_depth{depth}_adv_vs_recon.png"
    filepath = os.path.join(output_dir, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Saved: {filepath}")
    plt.close()


def plot_rule_comparison(results_dict, dataset_name, depth, specific_trees, output_dir):
    """Plot comparison of rules for specific tree counts."""
    
    rule_list = ["densest", "sparsest", "closest", "increment", "farthest", "random"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Reconstruction error comparison
    for rule in rule_list:
        x_vals = []
        y_vals = []
        
        for n_trees in specific_trees:
            if n_trees in results_dict[rule] and str(depth) in results_dict[rule][n_trees]:
                x_vals.append(n_trees)
                y_vals.append(results_dict[rule][n_trees][str(depth)]['mean_error'])
        
        if x_vals:
            ax1.plot(x_vals, y_vals, marker='o', label=rule, linewidth=2)
    
    ax1.set_xlabel('Number of Trees', fontsize=11)
    ax1.set_ylabel('Reconstruction Error', fontsize=11)
    ax1.set_title('Reconstruction Error', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Adversarial accuracy comparison
    for rule in rule_list:
        x_vals = []
        y_vals = []
        
        for n_trees in specific_trees:
            if n_trees in results_dict[rule] and str(depth) in results_dict[rule][n_trees]:
                data = results_dict[rule][n_trees][str(depth)]
                if data['mean_adv_acc'] is not None:
                    x_vals.append(n_trees)
                    y_vals.append(data['mean_adv_acc'])
        
        if x_vals:
            ax2.plot(x_vals, y_vals, marker='o', label=rule, linewidth=2)
    
    ax2.set_xlabel('Number of Trees', fontsize=11)
    ax2.set_ylabel('Best Adversarial Accuracy', fontsize=11)
    ax2.set_title('Adversarial Robustness', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(f'Strategy Comparison - {dataset_name} (depth={depth})', fontsize=14, y=1.02)
    
    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{dataset_name}_depth{depth}_strategy_comparison.png"
    filepath = os.path.join(output_dir, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"Saved: {filepath}")
    plt.close()


def main():
    args = parse_args()
    
    # Define experiment parameters
    val_trees = list(range(1, 50))
    val_trees.extend([50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 
                      120, 125, 130, 135, 140, 145, 150, 175, 200])
    val_depths = [str(args.depth)]
    val_seeds = list(range(5))
    rule_list = ["densest", "sparsest", "closest", "increment", "farthest", "random"]
    
    print(f"Loading results for {args.dataset}...")
    results_dict = load_results(args.dataset, args.results_dir, val_trees, val_depths, val_seeds, rule_list)
    
    print(f"Generating plots...")
    
    # Plot 1: Reconstruction error vs number of trees
    plot_reconstruction_error_vs_trees(results_dict, args.dataset, args.depth, args.max_trees, args.output_dir)
    
    # Plot 2: Adversarial accuracy vs reconstruction error
    plot_adversarial_vs_reconstruction(results_dict, args.dataset, args.depth, args.max_trees, args.output_dir)
    
    # Plot 3: Comparison for specific tree counts
    specific_trees = [1, 5, 10, 20, 30, 40, 50, 75, 100]
    plot_rule_comparison(results_dict, args.dataset, args.depth, specific_trees, args.output_dir)
    
    print(f"\nAll plots saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
