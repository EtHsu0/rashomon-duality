"""
Main experiment runner for data reconstruction from Rashomon sets.

This script runs the DRAFT reconstruction algorithm on ensembles selected
from Rashomon sets using various tree selection strategies.

IMPORTANT: This script now uses CACHED Rashomon sets to avoid redundant
TREEFARMS training. Run precompute_rashomon.py first!
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import json
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

# Import from src
from src.models import RsetWrapper, RFWrapper
from src.utils import data_splitting, average_error, generate_random_sols, check_ohe
from experiments.config import datasets_ohe_vectors, predictions

# Import DRAFT and adversarial evaluation
try:
    from src.draft import DRAFT
    from src.verification.binary_tree_attack import BinaryTreeAttack
except ImportError:
    print("Warning: DRAFT or verification modules not found. Some features may not work.")
    DRAFT = None
    BinaryTreeAttack = None


def parse_args():
    parser = argparse.ArgumentParser(description='Rashomon set reconstruction experiments')
    parser.add_argument('--expe_id', type=int, default=0, help='Experiment ID for batch processing')
    parser.add_argument('--dataset', type=str, default=None, help='Dataset name')
    parser.add_argument('--rule', type=str, default='random', 
                       choices=['random', 'closest', 'farthest', 'increment', 'sparsest', 'densest'],
                       help='Tree selection rule')
    parser.add_argument('--n_estimators', type=int, default=10, help='Number of trees to select')
    parser.add_argument('--max_depth', type=int, default=4, help='Maximum tree depth')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--sample_size', type=int, default=1500, help='Total dataset size to sample')
    parser.add_argument('--train_size', type=int, default=100, help='Training set size')
    parser.add_argument('--timeout', type=int, default=18000, help='Solver timeout in seconds (default: 5 hours)')
    parser.add_argument('--n_random_sols', type=int, default=100, help='Number of random baselines')
    parser.add_argument('--method', type=str, default='cp-sat', choices=['cp-sat', 'milp'], 
                       help='Reconstruction solver method')
    parser.add_argument('--debug', action='store_true', help='Enable debug output')
    parser.add_argument('--n_threads', type=int, default=-1, help='Number of threads (-1 = all)')
    parser.add_argument('--rashomon_cache', type=str, default='rashomon_cache',
                       help='Directory with precomputed Rashomon sets')
    parser.add_argument('--force_retrain', action='store_true',
                       help='Force retraining even if cache exists')
    return parser.parse_args()


def setup_experiment_grid():
    """Define the full experiment grid."""
    datasets = ["compas", "adult", "bank-marketing", "default_credit", "diabetes", "fico"]
    val_trees = list(range(1, 50))
    val_trees.extend([50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 
                      120, 125, 130, 135, 140, 145, 150, 175, 200])
    val_depths = [4]
    val_seeds = list(range(5))
    rule_list = ["closest", "random", "farthest", "increment", "densest", "sparsest"]
    
    params_list = []
    for rule in rule_list:
        for t in val_trees:
            for d in val_depths:
                for s in val_seeds:
                    for dd in datasets:
                        params_list.append({
                            'rule': rule,
                            'n_estimators': t,
                            'max_depth': d,
                            'seed': s,
                            'dataset': dd
                        })
    return params_list


def get_lambda_for_dataset(dataset):
    """Get regularization parameter for each dataset."""
    lambdas = {
        "fico": 0.02,
        "default_credit": 0.0125,
        "bank-marketing": 0.013,
        "diabetes": 0.0165,
    }
    return lambdas.get(dataset, 0.01)


def load_rashomon_from_cache(cache_dir, dataset, max_depth, seed):
    """Load a precomputed Rashomon set from cache.
    
    Returns:
        (rset_wrapper, X_train, y_train, X_test, y_test) or None if not found
    """
    filename = f"{dataset}_depth{max_depth}_seed{seed}.pkl"
    filepath = os.path.join(cache_dir, filename)
    
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'rb') as f:
        save_data = pickle.load(f)
    
    # Reconstruct RsetWrapper
    rset_wrapper = RsetWrapper(save_data['config'])
    rset_wrapper.model.model_set = save_data['model_set']
    rset_wrapper.special_tree = save_data['special_tree']
    rset_wrapper.n_features_ = save_data['n_features']
    rset_wrapper.n_features_in_ = save_data['n_features']
    rset_wrapper.classes_ = save_data['classes']
    rset_wrapper.n_classes_ = save_data['n_classes']
    
    return rset_wrapper, save_data['X_train'], save_data['y_train']


def train_rashomon_set(dataset, max_depth, seed, train_size, sample_size, debug=False):
    """Train a new Rashomon set (fallback if cache doesn't exist)."""
    np.random.seed(seed)
    
            # Load and prepare data (map dataset name to filename)
            dataset_filename = dataset.replace('_', '-')
            df = pd.read_csv(f"data/{dataset_filename}.csv")
            df = df.sample(n=sample_size, random_state=seed, ignore_index=True)    X_train, X_test, y_train, y_test = data_splitting(
        df, predictions[dataset], sample_size - train_size, seed
    )
    X_train = X_train.to_numpy()
    X_test = X_test.to_numpy()
    y_train = y_train.to_numpy()
    y_test = y_test.to_numpy()
    
    if debug:
        print(f"Dataset: {dataset}, Train size: {train_size}, Features: {X_train.shape[1]}")
        checked_ohe = check_ohe(X_train, datasets_ohe_vectors[dataset])
        print(f"OHE verified: {checked_ohe}")
        if not checked_ohe:
            raise ValueError("One-hot encoding verification failed")
    
    # Configure and train Rashomon set
    lamb = get_lambda_for_dataset(dataset)
    eps = 0.02
    config = {
        "regularization": lamb,
        "depth_budget": max_depth + 1,
        "rashomon_bound_adder": eps,
    }
    
    if debug:
        print(f"Training TREEFARMS (lambda={lamb}, depth={max_depth+1})...")
    
    start_time = time.time()
    rset_clf = RsetWrapper(config)
    rset_clf.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    if debug:
        print(f"TREEFARMS trained in {training_time:.2f}s, {rset_clf.ntrees()} trees")
    
    return rset_clf, X_train, y_train, X_test, y_test, training_time


def run_single_experiment(dataset, rule, n_estimators, max_depth, seed, args):
    """Run a single reconstruction experiment."""
    
    # Handle special seed cases
    original_seed = seed
    if dataset == "default_credit" and seed == 3:
        seed = 6
    if dataset == "bank-marketing" and seed == 4:
        seed = 8
    
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    
    if args.debug:
        print(f"\n{'='*60}")
        print(f"Experiment: {dataset}, rule={rule}, n_trees={n_estimators}, depth={max_depth}, seed={seed}")
        print(f"{'='*60}")
    
    # Try to load from cache first
    fitting_time = 0
    cache_used = False
    
    if not args.force_retrain:
        cached = load_rashomon_from_cache(args.rashomon_cache, dataset, max_depth, seed)
        if cached is not None:
            rset_clf, X_train, y_train = cached
            cache_used = True
            
            # Still need to load test data (map dataset name to filename)
            dataset_filename = dataset.replace('_', '-')
            df = pd.read_csv(f"data/{dataset_filename}.csv")
            df = df.sample(n=args.sample_size, random_state=seed, ignore_index=True)
            _, X_test, _, y_test = data_splitting(
                df, predictions[dataset], args.sample_size - args.train_size, seed
            )
            X_test = X_test.to_numpy()
            y_test = y_test.to_numpy()
            
            if args.debug:
                print(f"✓ Loaded cached Rashomon set: {rset_clf.ntrees()} trees")
        else:
            if args.debug:
                print(f"✗ Cache miss, training TREEFARMS...")
            cached = None
    else:
        cached = None
    
    # Train if cache not available or forced
    if cached is None:
        rset_clf, X_train, y_train, X_test, y_test, fitting_time = train_rashomon_set(
            dataset, max_depth, seed, args.train_size, args.sample_size, args.debug
        )
    
    # Select trees from Rashomon set
    start_time = time.time()
    clf = RFWrapper(rset_clf, n_estimators, rule, rng, X_train, y_train)
    selection_time = time.time() - start_time
    
    if args.debug:
        print(f"Tree selection ({rule}): {selection_time:.2f}s")
    
    # Evaluate ensemble
    accuracy_train = clf.score(X_train, y_train)
    accuracy_test = clf.score(X_test, y_test)
    
    if args.debug:
        print(f"Train accuracy: {accuracy_train:.4f}, Test accuracy: {accuracy_test:.4f}")
    
    # Perform reconstruction
    if DRAFT is None:
        raise ImportError("DRAFT module not available")
    
    extractor = DRAFT(clf, datasets_ohe_vectors[dataset])
    dict_res = extractor.fit(
        bagging=False, 
        method=args.method, 
        timeout=args.timeout, 
        verbosity=args.debug, 
        n_jobs=args.n_threads, 
        seed=seed
    )
    
    solve_status = dict_res['status']
    duration = dict_res['duration']
    x_sol = dict_res['reconstructed_data']
    max_max_depth = dict_res['max_max_depth']
    
    # Evaluate reconstruction
    x_train_list = X_train.tolist()
    e_mean, list_matching = average_error(x_sol, x_train_list)
    
    # Compute random baseline
    liste_random_sol = generate_random_sols(
        len(x_train_list), X_test.shape[1], 
        dataset_ohe_groups=datasets_ohe_vectors[dataset], 
        n_sols=args.n_random_sols, 
        seed=seed
    )
    moyenne_rand = np.mean([average_error(e, x_train_list)[0] for e in liste_random_sol])
    
    if solve_status == 'UNKNOWN':
        e_mean = moyenne_rand
    
    # Adversarial robustness evaluation
    best_adv_accuracy = None
    median_adv_accuracy = None
    mean_adv_accuracy = None
    
    if BinaryTreeAttack is not None and rule != "random":
        try:
            import signal
            
            def timeout_handler(signum, frame):
                raise TimeoutError("Adversarial attack timed out")
            
            # Set 60-second timeout for adversarial attack
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(60)
            
            try:
                optimal_model = clf.estimators_[0]
                # Convert tree to XGBoost JSON format for binary attack
                model_json = [optimal_model.to_xgboost_json(leaf_value="class")]
                binary_attack = BinaryTreeAttack(model_json, 2)
                
                if args.debug:
                    print("Generating adversarial examples (binary flips)...")
                
                # For binary features: epsilon = max number of feature flips
                # epsilon=1 means we can flip at most 1 feature
                X_adv = binary_attack.adversarial_examples(
                    X_test, y_test, order=0, 
                    options={"disable_progress_bar": True, "epsilon": 1}
                )
                
                if args.debug:
                    print(f"Scoring {n_estimators} trees on adversarial examples...")
                    
                accuracies = [clf.estimators_[i].score(X_adv, y_test) for i in range(n_estimators)]
                best_adv_accuracy = max(accuracies)
                median_adv_accuracy = float(np.median(accuracies))
                mean_adv_accuracy = float(np.mean(accuracies))
                
                if args.debug:
                    print(f"Adversarial accuracies: {accuracies}")
            finally:
                signal.alarm(0)  # Cancel the alarm
                
        except TimeoutError:
            if args.debug:
                print("Adversarial evaluation timed out (60s)")
        except Exception as e:
            if args.debug:
                print(f"Adversarial evaluation failed: {e}")
    
    # Prepare results
    results = {
        "values": {
            "n_trees": n_estimators,
            "max_depth": max_depth,
            "real_max_depth": max_max_depth,
            "seed": original_seed,
            "actual_seed": seed,
            "rule": rule,
            "dataset": dataset,
            "accuracy_test": float(accuracy_test),
            "accuracy_train": float(accuracy_train),
            "solve_status": solve_status,
            "mean-error": float(e_mean),
            "random_error": float(moyenne_rand),
            "solve_duration_time": float(duration),
            "fitting_time": float(fitting_time),
            "selection_time": float(selection_time),
            "cache_used": cache_used,
            "best_adv_accuracy": float(best_adv_accuracy) if best_adv_accuracy is not None else None,
            "median_adv_accuracy": median_adv_accuracy,
            "mean_adv_accuracy": mean_adv_accuracy,
        }
    }
    
    # Save results
    filename = f"{dataset}_{n_estimators}_{max_depth}_{seed}_{rule}"
    os.makedirs("./results", exist_ok=True)
    
    with open(f"./results/{filename}.json", 'w') as f:
        json.dump(results, f, indent=4)
    
    if args.debug:
        print(f"\nResults:")
        print(f"  Solving duration: {duration:.2f}s")
        print(f"  Reconstruction error: {e_mean:.4f}")
        print(f"  Random baseline: {moyenne_rand:.4f}")
        if best_adv_accuracy is not None:
            print(f"  Best adversarial accuracy: {best_adv_accuracy:.4f}")
        print(f"Results saved to: results/{filename}.json")
    
    return results


def main():
    args = parse_args()
    
    # If using batch mode with expe_id
    if args.dataset is None:
        params_list = setup_experiment_grid()
        if args.expe_id >= len(params_list):
            print(f"Error: expe_id {args.expe_id} out of range (max: {len(params_list)-1})")
            return
        
        params = params_list[args.expe_id]
        dataset = params['dataset']
        rule = params['rule']
        n_estimators = params['n_estimators']
        max_depth = params['max_depth']
        seed = params['seed']
    else:
        # Use command-line arguments
        dataset = args.dataset
        rule = args.rule
        n_estimators = args.n_estimators
        max_depth = args.max_depth
        seed = args.seed
    
    # Run experiment
    run_single_experiment(dataset, rule, n_estimators, max_depth, seed, args)


if __name__ == "__main__":
    main()
