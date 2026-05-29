import json
import os
from os.path import exists

import matplotlib.pyplot as plt
import numpy as np


model = "rset"
method = "cp-sat"
figures_sizes = (24, 6)
subplot_data = {}

combined = True
datasets = ["adult", "bank-marketing", "compas", "default_credit", "diabetes", "fico"]
attack_types = ["single", "multi"]
metric_attack_type_tuples = [("best", "single"), ("best", "multi"), ("worst", "multi"), ("worst", "single")]
name = "worst"

val_trees = list(range(1, 11))
val_depths = ["4"]
val_seed = list(range(5))
rule_list = ["farthest"]


def get_single_file(dataset, folder, params_list, seed):
    results_dict = {}
    missing_cnt = 0

    for rule, n_estimators, max_depth in params_list:
        filename = f"{dataset}_{n_estimators}_{max_depth}_{seed}_{rule}"
        path_to_file = f"./{folder}/{filename}.json"

        if exists(path_to_file):
            with open(path_to_file) as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    print("Error decoding JSON for file: ", path_to_file)
                    raise

            results_dict.setdefault(rule, {})
            results_dict[rule].setdefault(n_estimators, {})
            results_dict[rule][n_estimators].setdefault(max_depth, {})
            results_dict[rule][n_estimators][max_depth]["best"] = data["values"]["best_adv_accuracy"]
            results_dict[rule][n_estimators][max_depth]["median"] = data["values"]["median_adv_accuracy"]
            results_dict[rule][n_estimators][max_depth]["mean"] = data["values"]["mean_adv_accuracy"]
            results_dict[rule][n_estimators][max_depth]["worst"] = min(data["values"]["accuracies"])
        else:
            print("missing file %s" % path_to_file)
            missing_cnt += 1

    print("missing %d files" % missing_cnt)
    return results_dict


def collect_results(dataset, attack_type):
    print("==== EXPERIMENT: " + str(dataset) + " / " + str(attack_type) + " ====")
    folder = f"results/{attack_type}"
    params_list = []
    for rule in rule_list:
        for t in val_trees:
            for d in val_depths:
                params_list.append([rule, t, d])

    all_seeds_results = []
    for seed in val_seed:
        local_results = get_single_file(dataset, folder, params_list, seed)
        all_seeds_results.append(local_results)

    adv_average_results = {}
    adv_std_results = {}
    available_rules = all_seeds_results[0].keys() if all_seeds_results else []

    for rule in available_rules:
        adv_average_results[rule] = {}
        adv_std_results[rule] = {}
        for stat in ["best", "median", "worst", "mean"]:
            adv_errors_list_avg = []
            adv_errors_list_std = []
            for n_trees in val_trees:
                acc_adv_results_local = []
                for one_seed_results in all_seeds_results:
                    try:
                        acc_adv_results_local.append(one_seed_results[rule][n_trees]["4"][stat])
                    except KeyError:
                        continue

                if acc_adv_results_local:
                    adv_errors_list_avg.append(np.average(acc_adv_results_local))
                    adv_errors_list_std.append(np.std(acc_adv_results_local))
                else:
                    adv_errors_list_avg.append(np.nan)
                    adv_errors_list_std.append(np.nan)

            adv_average_results[rule][stat] = adv_errors_list_avg
            adv_std_results[rule][stat] = adv_errors_list_std

    return {
        "adv_average_results": adv_average_results,
        "adv_std_results": adv_std_results,
    }


if combined:
    for attack_type in attack_types:
        subplot_data[attack_type] = {}
        for dataset in datasets:
            subplot_data[attack_type][dataset] = collect_results(dataset, attack_type)

    subplot_count = len(metric_attack_type_tuples)
    ncols = subplot_count
    nrows = 1
    fig, axes = plt.subplots(nrows, ncols, figsize=figures_sizes, squeeze=False, sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for index, (metric, attack_type) in enumerate(
        (metric_attack for metric_attack in metric_attack_type_tuples)
    ):
        ax = axes_flat[index]
        for dataset in datasets:
            attack_results = subplot_data[attack_type][dataset]
            for rule in attack_results["adv_average_results"].keys():
                adv_acc = attack_results["adv_average_results"][rule][metric]
                adv_std = attack_results["adv_std_results"][rule][metric]
                ax.plot(val_trees, adv_acc, label=dataset)

        ax.set_title(f"{metric.capitalize()} / {attack_type.capitalize()}")
        ax.set_xlabel("Number of Trees")
        ax.set_ylabel("Adversarial Accuracy")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x * 100:.0f}%"))
        ax.grid(True, alpha=0.3)

    for index in range(subplot_count, len(axes_flat)):
        fig.delaxes(axes_flat[index])

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 3))
    fig.suptitle("Number of Trees vs Adversarial Accuracy")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))

    os.makedirs("./figures", exist_ok=True)
    plt.savefig(f"./figures/combined_all_{name}_results_num_trees_vs_adv_acc.png", bbox_inches="tight")
    plt.close()
