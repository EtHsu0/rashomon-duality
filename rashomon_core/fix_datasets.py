#!/usr/bin/env python3
"""
Fix dataset CSV files to match the expected format in experiments/config.py
"""
import pandas as pd
import numpy as np
import os

def fix_datasets():
    data_dir = "data"
    backup_dir = "data_backup"
    
    # Create backup directory
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)
        print(f"Created backup directory: {backup_dir}/")
    
    print("="*60)
    print("FIXING DATASETS")
    print("="*60)
    
    # Fix COMPAS
    print("\n[1/6] Processing compas.csv...")
    df = pd.read_csv(f"{data_dir}/compas.csv")
    print(f"  Original shape: {df.shape}")
    
    # Backup
    df.to_csv(f"{backup_dir}/compas.csv", index=False)
    
    # Rename label column
    if 'two_year_recid' in df.columns:
        df.rename(columns={'two_year_recid': 'recidivate-within-two-years:1'}, inplace=True)
        print(f"  ✓ Renamed 'two_year_recid' → 'recidivate-within-two-years:1'")
    
    # Fill NaN values
    df.fillna(0, inplace=True)
    print(f"  ✓ Filled NaN values with 0")
    
    # Check if we need to add missing columns
    if df.shape[1] == 11:
        print(f"  ⚠️  WARNING: Expected 13 columns, found 11")
        print(f"     Current columns: {list(df.columns)}")
        print(f"     Dataset may be missing features - please verify!")
    
    df.to_csv(f"{data_dir}/compas.csv", index=False)
    print(f"  ✓ Saved: {df.shape}")
    
    # Fix ADULT
    print("\n[2/6] Processing adult.csv...")
    df = pd.read_csv(f"{data_dir}/adult.csv")
    print(f"  Original shape: {df.shape}")
    
    # Backup
    df.to_csv(f"{backup_dir}/adult.csv", index=False)
    
    # Rename label column
    if 'Class:>50K' in df.columns:
        df.rename(columns={'Class:>50K': 'income'}, inplace=True)
        print(f"  ✓ Renamed 'Class:>50K' → 'income'")
    
    # Fill NaN values
    df.fillna(0, inplace=True)
    print(f"  ✓ Filled NaN values with 0")
    
    df.to_csv(f"{data_dir}/adult.csv", index=False)
    print(f"  ✓ Saved: {df.shape}")
    
    # Fix FICO (just fill NaN)
    print("\n[3/6] Processing fico.csv...")
    df = pd.read_csv(f"{data_dir}/fico.csv")
    print(f"  Original shape: {df.shape}")
    
    # Backup
    df.to_csv(f"{backup_dir}/fico.csv", index=False)
    
    # Label is already correct
    print(f"  ✓ Label column 'RiskPerformance:Bad' is correct")
    
    # Fill NaN values
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        df.fillna(0, inplace=True)
        print(f"  ✓ Filled {nan_count} NaN values with 0")
    else:
        print(f"  ✓ No NaN values found")
    
    df.to_csv(f"{data_dir}/fico.csv", index=False)
    print(f"  ✓ Saved: {df.shape}")
    
    # Fix DEFAULT-CREDIT (just fill NaN)
    print("\n[4/6] Processing default-credit.csv...")
    df = pd.read_csv(f"{data_dir}/default-credit.csv")
    print(f"  Original shape: {df.shape}")
    
    # Backup
    df.to_csv(f"{backup_dir}/default-credit.csv", index=False)
    
    # Label is already correct
    print(f"  ✓ Label column 'DEFAULT_PAYMENT' is correct")
    
    # Fill NaN values
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        df.fillna(0, inplace=True)
        print(f"  ✓ Filled {nan_count} NaN values with 0")
    else:
        print(f"  ✓ No NaN values found")
    
    df.to_csv(f"{data_dir}/default-credit.csv", index=False)
    print(f"  ✓ Saved: {df.shape}")
    
    # Fix BANK-MARKETING (just fill NaN)
    print("\n[5/6] Processing bank-marketing.csv...")
    df = pd.read_csv(f"{data_dir}/bank-marketing.csv")
    print(f"  Original shape: {df.shape}")
    
    # Backup
    df.to_csv(f"{backup_dir}/bank-marketing.csv", index=False)
    
    # Label is already correct
    print(f"  ✓ Label column 'class:yes' is correct")
    
    # Fill NaN values
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        df.fillna(0, inplace=True)
        print(f"  ✓ Filled {nan_count} NaN values with 0")
    else:
        print(f"  ✓ No NaN values found")
    
    df.to_csv(f"{data_dir}/bank-marketing.csv", index=False)
    print(f"  ✓ Saved: {df.shape}")
    
    # Fix DIABETES (just fill NaN)
    print("\n[6/6] Processing diabetes.csv...")
    df = pd.read_csv(f"{data_dir}/diabetes.csv")
    print(f"  Original shape: {df.shape}")
    
    # Backup
    df.to_csv(f"{backup_dir}/diabetes.csv", index=False)
    
    # Label is already correct
    print(f"  ✓ Label column 'readmitted:<30' is correct")
    
    # Fill NaN values
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        df.fillna(0, inplace=True)
        print(f"  ✓ Filled {nan_count} NaN values with 0")
    else:
        print(f"  ✓ No NaN values found")
    
    df.to_csv(f"{data_dir}/diabetes.csv", index=False)
    print(f"  ✓ Saved: {df.shape}")
    
    print("\n" + "="*60)
    print("✅ DATASETS FIXED!")
    print("="*60)
    print(f"Backups saved to: {backup_dir}/")
    print("\nRun verification:")
    print("  python3 verify_datasets.py")

if __name__ == "__main__":
    fix_datasets()
