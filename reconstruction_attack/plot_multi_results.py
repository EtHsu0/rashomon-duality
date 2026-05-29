import json
import os
from os.path import exists

import matplotlib.pyplot as plt
import numpy as np


model = "rset"
method = "cp-sat"
figures_sizes = (8, 8)
subplot_data = {}

combined = True
metric = "best"
# metric = "median"
# metric = "mean"
# metric = "worst"

attack_type = "multi"
# attack_type = "single"

datasets = ["adult", "bank-marketing", "compas", "default_credit", "diabetes", "fico"]
val_trees = list(range(1, 11))
val_depths = ['4']
val_seed = list(range(5))
rule_list = ["increment"]

if combined:
    plt.figure(figsize=figures_sizes)

for dataset in datasets:
    print("==== EXPERIMENT: " + str(dataset) + " ====")
    folder = f"results/{attack_type}"

    params_list = []
    for rule in rule_list:
        for t in val_trees:
            for d in val_depths:
                params_list.append([rule, t, d])

    def get_single_file(params_list, seed):
        results_dict = {}
        missing_cnt = 0

        for params in params_list:
            rule = params[0]
            n_estimators = params[1]
            max_depth = params[2]

            filename = str(dataset) + "_" + str(n_estimators) +"_"+ str(max_depth)+ "_" + str(seed) + "_" + str(rule)
            path_to_file = f"./{folder}/{filename}.json"

            if exists(path_to_file):
                with open(path_to_file) as f:
                    try:
                        data = json.load(f)
                    except json.JSONDecodeError:
                        print("Error decoding JSON for file: ", path_to_file)
                        exit()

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

    all_seeds_results = []
    for seed in val_seed:
        local_results = get_single_file(params_list, seed)
        all_seeds_results.append(local_results)

    # Compute averages
    adv_average_results = {}
    adv_std_results = {}
    for rule in all_seeds_results[0].keys():
        adv_average_results[rule] = {}
        adv_std_results[rule] = {}
        for stat in ["best", "median", "worst", "mean"]:
            adv_errors_list_avg = []
            adv_errors_list_std = []
            for n_trees in val_trees:
                acc_adv_results_local = []
                for one_seed_results in all_seeds_results:
                    try:
                        acc_adv_results_local.append(one_seed_results[rule][n_trees]['4'][stat])
                    except KeyError:
                        continue
                adv_errors_list_avg.append(np.average(acc_adv_results_local))
                adv_errors_list_std.append(np.std(acc_adv_results_local))

            adv_average_results[rule][stat] = adv_errors_list_avg
            adv_std_results[rule][stat] = adv_errors_list_std

    subplot_data[dataset] = {
        "adv_average_results": adv_average_results,
        "adv_std_results": adv_std_results,
    }

    # Combined plots
    if combined:
        for rule in all_seeds_results[0].keys():
            adv_acc = adv_average_results[rule][metric]
            plt.plot(val_trees, adv_acc, label=dataset)

if combined:
    plt.legend()
    plt.xlabel("Number of Trees")
    plt.ylabel("Adversarial Accuracy")
    plt.title("Number of Trees vs Adversarial Accuracy")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
    plt.figtext(0.5, 0, f"{metric} Adversarial Accuracy under {attack_type.capitalize()} Attack", ha="center", fontsize=12)
    os.makedirs("./figures", exist_ok=True)
    plt.savefig(f'./figures/combined_{attack_type}_{metric}_{rule_list[0]}_num_trees_vs_adv_acc.png', bbox_inches='tight')
    plt.close()
