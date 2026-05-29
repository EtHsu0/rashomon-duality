#!/usr/bin/env python3
"""
Check status of cached Rashomon sets and display statistics.
"""
import os
import json
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Check Rashomon cache status')
    parser.add_argument('--cache_dir', type=str, default='rashomon_cache',
                       help='Cache directory')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Show detailed information')
    return parser.parse_args()


def format_size(size_bytes):
    """Format bytes to human-readable size."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def main():
    args = parse_args()
    
    cache_dir = Path(args.cache_dir)
    if not cache_dir.exists():
        print(f"Cache directory not found: {cache_dir}")
        print("Run ./experiments/precompute_all.sh to create cache")
        return
    
    # Find all cache files
    pkl_files = list(cache_dir.glob("*.pkl"))
    json_files = list(cache_dir.glob("*_metadata.json"))
    
    print(f"{'='*70}")
    print(f"Rashomon Cache Status: {cache_dir}")
    print(f"{'='*70}\n")
    
    if not pkl_files:
        print("No cached Rashomon sets found.")
        print("Run ./experiments/precompute_all.sh to populate cache")
        return
    
    # Expected combinations
    datasets = ["compas", "adult", "bank-marketing", "default_credit", "diabetes", "fico"]
    depths = [4]
    seeds = [0, 1, 2, 3, 4, 6, 8]  # Including special seeds
    
    expected_files = []
    for dataset in datasets:
        for depth in depths:
            for seed in seeds:
                # Skip invalid combinations
                if dataset == "default_credit" and seed == 3:
                    continue  # Uses seed 6 instead
                if dataset == "bank-marketing" and seed == 4:
                    continue  # Uses seed 8 instead
                if seed == 6 and dataset != "default_credit":
                    continue
                if seed == 8 and dataset != "bank-marketing":
                    continue
                expected_files.append(f"{dataset}_depth{depth}_seed{seed}.pkl")
    
    cached_files = set([f.name for f in pkl_files])
    expected_set = set(expected_files)
    
    print(f"Cache files: {len(pkl_files)} / {len(expected_set)} expected\n")
    
    # Summary statistics
    total_size = sum(f.stat().st_size for f in pkl_files)
    total_trees = 0
    total_training_time = 0
    
    by_dataset = {}
    
    for pkl_file in pkl_files:
        json_file = pkl_file.with_name(pkl_file.stem + "_metadata.json")
        
        if json_file.exists():
            with open(json_file, 'r') as f:
                metadata = json.load(f)
            
            dataset = metadata.get('dataset', 'unknown')
            if dataset not in by_dataset:
                by_dataset[dataset] = {
                    'count': 0,
                    'trees': 0,
                    'time': 0,
                    'size': 0
                }
            
            by_dataset[dataset]['count'] += 1
            by_dataset[dataset]['trees'] += metadata.get('n_trees', 0)
            by_dataset[dataset]['time'] += metadata.get('training_time', 0)
            by_dataset[dataset]['size'] += pkl_file.stat().st_size
            
            total_trees += metadata.get('n_trees', 0)
            total_training_time += metadata.get('training_time', 0)
    
    # Print summary by dataset
    print(f"{'Dataset':<20} {'Files':<8} {'Avg Trees':<12} {'Avg Time':<12} {'Total Size':<12}")
    print(f"{'-'*70}")
    
    for dataset in sorted(by_dataset.keys()):
        stats = by_dataset[dataset]
        avg_trees = stats['trees'] / stats['count'] if stats['count'] > 0 else 0
        avg_time = stats['time'] / stats['count'] if stats['count'] > 0 else 0
        
        print(f"{dataset:<20} {stats['count']:<8} "
              f"{avg_trees:<12,.0f} {avg_time:<12.1f}s {format_size(stats['size']):<12}")
    
    print(f"{'-'*70}")
    print(f"{'TOTAL':<20} {len(pkl_files):<8} "
          f"{total_trees/len(pkl_files) if pkl_files else 0:<12,.0f} "
          f"{total_training_time/len(pkl_files) if pkl_files else 0:<12.1f}s "
          f"{format_size(total_size):<12}")
    
    # Missing files
    missing = expected_set - cached_files
    if missing:
        print(f"\n{'='*70}")
        print(f"Missing {len(missing)} cache files:")
        print(f"{'='*70}")
        for filename in sorted(missing)[:10]:  # Show first 10
            print(f"  • {filename}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")
        print("\nRun ./experiments/precompute_all.sh to generate missing files")
    
    # Verbose output
    if args.verbose and json_files:
        print(f"\n{'='*70}")
        print(f"Detailed Cache Information:")
        print(f"{'='*70}\n")
        
        for json_file in sorted(json_files)[:10]:  # Show first 10
            with open(json_file, 'r') as f:
                metadata = json.load(f)
            
            pkl_file = json_file.with_name(json_file.name.replace('_metadata.json', '.pkl'))
            size = format_size(pkl_file.stat().st_size) if pkl_file.exists() else "N/A"
            
            print(f"{json_file.stem.replace('_metadata', '')}:")
            print(f"  Trees: {metadata.get('n_trees', 'N/A'):,}")
            print(f"  Training time: {metadata.get('training_time', 0):.2f}s")
            print(f"  File size: {size}")
            print(f"  Features: {metadata.get('n_features', 'N/A')}")
            print()
        
        if len(json_files) > 10:
            print(f"... and {len(json_files) - 10} more (use -v to see all)")
    
    print(f"\n{'='*70}")
    if len(pkl_files) == len(expected_set):
        print("✓ All expected Rashomon sets are cached!")
        print("  You can now run: ./experiments/submit_jobs.sh")
    else:
        print(f"✗ {len(missing)} Rashomon sets still need to be computed")
        print("  Run: ./experiments/precompute_all.sh")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
