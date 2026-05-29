#!/usr/bin/env python3
"""
Verify that datasets match the expected format in experiments/config.py
"""
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments.config import datasets_ohe_vectors, predictions

def verify_datasets():
    issues = []
    all_good = True
    
    print("="*60)
    print("DATASET VERIFICATION")
    print("="*60)
    
    datasets = [
        ('compas', 'compas'),
        ('adult', 'adult'),
        ('fico', 'fico'),
        ('bank-marketing', 'bank_marketing'),
        ('default-credit', 'default_credit'),
        ('diabetes', 'diabetes')
    ]
    
    for csv_name, config_key in datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {csv_name}")
        print(f"{'='*60}")
        
        try:
            df = pd.read_csv(f"data/{csv_name}.csv")
            
            # Basic info
            print(f"Shape: {df.shape} ({df.shape[0]} rows, {df.shape[1]} columns)")
            
            # Check label column
            expected_label = predictions.get(config_key)
            if expected_label:
                if expected_label in df.columns:
                    print(f"✓ Label column found: '{expected_label}'")
                else:
                    print(f"❌ Label column MISSING: expected '{expected_label}'")
                    print(f"   Available columns: {list(df.columns[:5])}...")
                    issues.append((csv_name, 'label_missing'))
                    all_good = False
            
            # Check for NaN values
            nan_count = df.isna().sum().sum()
            if nan_count > 0:
                print(f"⚠️  NaN values found: {nan_count}")
                nan_cols = df.columns[df.isna().any()].tolist()
                print(f"   Columns with NaN: {nan_cols[:5]}...")
                issues.append((csv_name, 'nan_values'))
                all_good = False
            else:
                print(f"✓ No NaN values")
            
            # Check binary values
            non_binary_cols = []
            for col in df.columns:
                unique_vals = df[col].dropna().unique()
                if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                    non_binary_cols.append(col)
            
            if non_binary_cols:
                print(f"⚠️  Non-binary columns: {len(non_binary_cols)}")
                print(f"   Examples: {non_binary_cols[:3]}")
                issues.append((csv_name, 'non_binary'))
                all_good = False
            else:
                print(f"✓ All columns are binary (0/1)")
            
            # Check OHE groups
            if config_key in datasets_ohe_vectors:
                ohe_groups = datasets_ohe_vectors[config_key]
                max_idx = max([idx for group in ohe_groups for idx in group]) if ohe_groups else -1
                
                print(f"OHE Groups: {len(ohe_groups)}")
                print(f"Max OHE index: {max_idx}")
                
                if max_idx >= len(df.columns):
                    print(f"❌ OHE index OUT OF BOUNDS: {max_idx} >= {len(df.columns)} columns")
                    issues.append((csv_name, 'ohe_bounds'))
                    all_good = False
                else:
                    print(f"✓ OHE indices within bounds")
                    
                    # Verify OHE constraints (exactly one 1 per group)
                    sample_size = min(100, len(df))
                    sample = df.iloc[:sample_size]
                    
                    violations = 0
                    for group in ohe_groups:
                        group_cols = [df.columns[idx] for idx in group]
                        sums = sample[group_cols].sum(axis=1)
                        if not all(sums == 1):
                            violations += 1
                    
                    if violations > 0:
                        print(f"⚠️  OHE constraint violations in {violations}/{len(ohe_groups)} groups")
                        print(f"   (checking first 100 rows)")
                        issues.append((csv_name, 'ohe_violations'))
                    else:
                        print(f"✓ OHE constraints satisfied (sample check)")
            
        except Exception as e:
            print(f"❌ ERROR: {e}")
            issues.append((csv_name, 'error'))
            all_good = False
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if all_good:
        print("✅ ALL DATASETS VERIFIED SUCCESSFULLY!")
        print("\nReady to run experiments:")
        print("  ./experiments/run_full_pipeline.sh 0 10")
        return 0
    else:
        print(f"❌ Found {len(issues)} issue(s):")
        for ds, issue in issues:
            print(f"   - {ds}: {issue}")
        print("\nPlease fix the issues before running experiments.")
        return 1

if __name__ == "__main__":
    exit_code = verify_datasets()
    sys.exit(exit_code)
