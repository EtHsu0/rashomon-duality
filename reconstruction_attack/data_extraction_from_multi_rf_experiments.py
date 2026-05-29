###Libraries imports
import pandas as pd
import numpy as np
import sklearn
import json
import argparse
import time
from verification.toolbox import KantchModel

from datasets_infos import datasets_ohe_vectors, predictions
from utils import * 

parser = argparse.ArgumentParser(description='Dataset reconstruction from random forest (multi-tree attack)')
parser.add_argument('--expe_id', type=int, default=0)
args = parser.parse_args()
expe_id=args.expe_id

# Manually set parameters
debug = True
n_threads = -1 # -1 = all threads available
print_logs = 1
rank = expe_id

time_out =  5*60*60
n_random_sols=100
datasets = ["adult", "bank-marketing", "compas", "default_credit", "diabetes","fico"]
sample_size = 1500
train_size = 100
method = "cp-sat"
model = "rset"

if method in ['cp-sat', 'milp', 'bench']:
    val_trees = list(range(1, 11))
    val_depths = [4]
    val_seed = [i for i in range(5)]

    rule_list = ["farthest"]

    params_list = []
    for rule in rule_list:
        for t in val_trees:
            for d in val_depths:
                for s in val_seed:
                    for dd in datasets:
                        params_list.append([rule, t, d, s, dd])

bagging = False
rule = params_list[rank][0]
n_estimators = params_list[rank][1]
max_depth_t =  params_list[rank][2]
seed = params_list[rank][3]
dataset = params_list[rank][4]

np.random.seed(seed)

if debug:
    print("#params: ", len(params_list))
    print("Local Config: ")
    print(" dataset = ", dataset)
    print(" method = ", method)
    print(" model = ", model)
    print(" rule = ", rule)
    print(" n_estimators = ", n_estimators)
    print(" max_depth_t = ", max_depth_t)
    print(" seed = ", seed)
    print("--------------------", flush=True)

# Prepare data
ohe_vector = datasets_ohe_vectors[dataset]

df = pd.read_csv("data/%s.csv" %dataset)
df = df.sample(n=sample_size, random_state = seed, ignore_index=True)

X_train, X_test, y_train, y_test = data_splitting(df, predictions[dataset], sample_size - train_size, seed)
X_train = X_train.to_numpy()
X_test = X_test.to_numpy()
y_train = y_train.to_numpy()
y_test = y_test.to_numpy()
if debug:
    print("Using dataset %s, training set size is %d with %d attributes." %(dataset, train_size, X_test.shape[1]))
    checked_ohe = check_ohe(X_train, datasets_ohe_vectors[dataset])
    print("OHE verified: ", checked_ohe)
    if not checked_ohe:
        exit()

from rset_wrapper import RsetWrapper
from rf_wrapper import RFWrapper
eps = 0.02
lamb = 0.01
if dataset == "fico":
    lamb = 0.02
if dataset == "default_credit":
    lamb = 0.0125
if dataset == "bank-marketing":
    lamb = 0.013
if dataset == "diabetes":
    lamb = 0.0165
config = {
    "regularization": lamb,
    "depth_budget": max_depth_t + 1,
    "rashomon_bound_adder": eps,
}
rset_clf = RsetWrapper(config)
rset_clf.fit(X_train, y_train)
rng = np.random.default_rng(seed)
rset_clf.find_special_tree(rng)
clf = RFWrapper(rset_clf, n_estimators, rule, rng, X_train, y_train)


import matplotlib.pyplot as plt

accuracy_train = clf.score(X_train, y_train)
accuracy_test = clf.score(X_test, y_test)
if debug:
    print("accuracy_train=", accuracy_train, "accuracy_test=",accuracy_test)

# Perform the multi-tree attack
print("Rashomon set size:", len(clf.estimators_))
optimal_models = clf.estimators_
assert(len(optimal_models) == n_estimators)
model_jsons = [model.tree_.to_json()[0] for model in optimal_models]
kantch_model = KantchModel(model_jsons, 2)
X_adv = kantch_model.adversarial_examples(X_test, y_test, attack="multitree", order=0, options={"disable_progress_bar": True, "epsilon": 1})

accuracies = [clf.estimators_[i].score(X_adv, y_test) for i in range(n_estimators)]
best_valid_accuracy = max(accuracies)
median_valid_accuracy = np.median(accuracies)
mean_valid_accuracy = np.mean(accuracies)

pointwise_maximum_accuracy = np.mean(np.max([estimator.predict(X_adv) == y_test for estimator in clf.estimators_], axis=0))

filename = str(dataset) + "_" + str(n_estimators) +"_"+ str(max_depth_t)+ "_" + str(seed) + "_" + str(rule)

sol_dict = {}
sol_dict["values"] = {"n_trees": n_estimators,
                    "max_depth": max_depth_t,
                    "seed": seed,
                    "accuracy test": accuracy_test,
                    "accuracy train": accuracy_train,
                    "best_adv_accuracy": best_valid_accuracy,
                    "median_adv_accuracy": median_valid_accuracy,
                    "mean_adv_accuracy": mean_valid_accuracy,
                    "accuracies": accuracies,
                    "pointwise_maximum_accuracy": pointwise_maximum_accuracy}

import os
os.makedirs("./results/multi", exist_ok=True)

with open(f"./results/multi/{filename}.json", 'w') as f:
    json.dump(sol_dict, f, indent =4)

if debug:
    print("Best adversarial accuracy: ", best_valid_accuracy)
