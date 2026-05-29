"""
Phase 1: Precompute and cache Rashomon sets.

This script trains TREEFARMS once per (dataset, depth, seed) combination
and saves the entire Rashomon set to disk. This avoids redundant training
in the main experiment loop.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import json
import pickle
import time
import numpy as np
import pandas as pd

from src.models import RsetWrapper
from src.utils import data_splitting, check_ohe
from experiments.config import datasets_ohe_vectors, predictions


def parse_args():
    parser = argparse.ArgumentParser(description='Precompute Rashomon sets')
    parser.add_argument('--dataset', type=str, required=True,
                       choices=["compas", "adult", "bank-marketing", "default_credit", "diabetes", "fico"],
                       help='Dataset name')
    parser.add_argument('--max_depth', type=int, default=4, help='Maximum tree depth')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--sample_size', type=int, default=1500, help='Total dataset size')
    parser.add_argument('--train_size', type=int, default=100, help='Training set size')
    parser.add_argument('--output_dir', type=str, default='rashomon_cache',
                       help='Directory to save Rashomon sets')
    parser.add_argument('--debug', action='store_true', help='Enable debug output')
    return parser.parse_args()


def get_lambda_for_dataset(dataset):
    """Get regularization parameter for each dataset."""
    lambdas = {
        "fico": 0.02,
        "default_credit": 0.0125,
        "bank-marketing": 0.013,
        "diabetes": 0.0165,
    }
    return lambdas.get(dataset, 0.01)


def save_rashomon_set(rset_wrapper, X_train, y_train, filepath):
    """Save the Rashomon set and associated data to disk.
    
    We save:
    - The full model_set from TREEFARMS
    - Training data (needed for tree selection strategies)
    - Metadata about the Rashomon set
    """
    save_data = {
        'model_set': rset_wrapper.model.model_set,  # The TREEFARMS model set
        'special_tree': rset_wrapper.special_tree,
        'n_features': rset_wrapper.n_features_,
        'classes': rset_wrapper.classes_,
        'n_classes': rset_wrapper.n_classes_,
        'X_train': X_train,
        'y_train': y_train,
        'config': rset_wrapper.config,
    }
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(save_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    return save_data


def load_rashomon_set(filepath):
    """Load a precomputed Rashomon set from disk."""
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


def main():
    args = parse_args()
    
    # Handle special seed cases
    seed = args.seed
    if args.dataset == "default_credit" and seed == 3:
        seed = 6
    if args.dataset == "bank-marketing" and seed == 4:
        seed = 8
    
    np.random.seed(seed)
    
    print(f"\n{'='*70}")
    print(f"Precomputing Rashomon Set")
    print(f"Dataset: {args.dataset}, Depth: {args.max_depth}, Seed: {seed}")
    print(f"{'='*70}\n")
    
    # Load and prepare data (map dataset name to filename)
    dataset_filename = args.dataset.replace('_', '-')
    df = pd.read_csv(f"data/{dataset_filename}.csv")
    df = df.sample(n=args.sample_size, random_state=seed, ignore_index=True)
    
    X_train, X_test, y_train, y_test = data_splitting(
        df, predictions[args.dataset], args.sample_size - args.train_size, seed
    )
    X_train = X_train.to_numpy()
    y_train = y_train.to_numpy()
    
    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    
    if args.debug:
        checked_ohe = check_ohe(X_train, datasets_ohe_vectors[args.dataset])
        print(f"OHE verified: {checked_ohe}")
    
    # Configure Rashomon set
    lamb = get_lambda_for_dataset(args.dataset)
    eps = 0.02
    config = {
        "regularization": lamb,
        "depth_budget": args.max_depth + 1,
        "rashomon_bound_adder": eps,
    }
    
    print(f"\nTREEFARMS config: lambda={lamb}, depth_budget={args.max_depth+1}, epsilon={eps}")
    print("Training TREEFARMS...")
    
    # Fit Rashomon set (this is the expensive operation we want to do once)
    start_time = time.time()
    rset_clf = RsetWrapper(config)
    rset_clf.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    n_trees = rset_clf.ntrees()
    print(f"\nTREEFARMS training complete!")
    print(f"  Time: {training_time:.2f} seconds")
    print(f"  Trees in Rashomon set: {n_trees:,}")
    print(f"  Optimal tree index: {rset_clf.special_tree.get('optimal_tree', 'N/A')}")
    
    # Save to disk
    filename = f"{args.dataset}_depth{args.max_depth}_seed{seed}.pkl"
    filepath = os.path.join(args.output_dir, filename)
    
    print(f"\nSaving Rashomon set to: {filepath}")
    save_rashomon_set(rset_clf, X_train, y_train, filepath)
    
    # Get file size
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"File size: {file_size_mb:.2f} MB")
    
    # Create metadata file
    metadata = {
        'dataset': args.dataset,
        'max_depth': args.max_depth,
        'seed': seed,
        'original_seed': args.seed,
        'n_trees': n_trees,
        'training_time': training_time,
        'train_size': args.train_size,
        'n_features': X_train.shape[1],
        'config': config,
        'file_size_mb': file_size_mb,
    }
    
    metadata_file = filepath.replace('.pkl', '_metadata.json')
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to: {metadata_file}")
    print(f"\n{'='*70}")
    print("DONE! Rashomon set cached successfully.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
