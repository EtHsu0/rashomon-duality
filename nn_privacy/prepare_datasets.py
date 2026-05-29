"""
Prepare datasets for neural network experiments.

Creates datasets/{name}/ directories with X_data.npy, Y_data0.npy, Y_data1.npy files.
Y_data0 and Y_data1 are two binary classification targets derived from each dataset.

Usage:
    python prepare_datasets.py
"""
import numpy as np
import os
from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import StandardScaler
import pandas as pd


def save_dataset(folder, X, Y0, Y1):
    os.makedirs(folder, exist_ok=True)
    np.save(folder + "/X_data", X)
    np.save(folder + "/Y_data0", Y0)
    np.save(folder + "/Y_data1", Y1)
    print(f"  Saved to {folder}: X={X.shape}, Y0 classes={np.unique(Y0)}, Y1 classes={np.unique(Y1)}")


def prepare_iris():
    """Iris: class 0 vs rest (Y0), class 2 vs rest (Y1)"""
    data = load_iris()
    X = StandardScaler().fit_transform(data.data)
    Y0 = (data.target == 0).astype(np.int64)
    Y1 = (data.target == 2).astype(np.int64)
    save_dataset("datasets/iris", X.astype(np.float32), Y0, Y1)


def prepare_seeds():
    """Seeds dataset from UCI (3 classes of wheat seeds)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"
    try:
        df = pd.read_csv(url, sep=r'\s+', header=None,
                         names=['area', 'perimeter', 'compactness', 'kernel_length',
                                'kernel_width', 'asymmetry', 'groove_length', 'class'])
    except Exception:
        print("  WARNING: Could not download seeds dataset. Creating synthetic placeholder.")
        rng = np.random.default_rng(42)
        X = rng.standard_normal((210, 7)).astype(np.float32)
        Y0 = (rng.random(210) > 0.5).astype(np.int64)
        Y1 = (rng.random(210) > 0.5).astype(np.int64)
        save_dataset("datasets/seeds", X, Y0, Y1)
        return

    X = StandardScaler().fit_transform(df.iloc[:, :-1].values)
    labels = df.iloc[:, -1].values  # 1, 2, 3
    Y0 = (labels == 1).astype(np.int64)  # class 1 vs rest
    Y1 = (labels == 3).astype(np.int64)  # class 3 vs rest
    save_dataset("datasets/seeds", X.astype(np.float32), Y0, Y1)


def prepare_wine():
    """Wine: class 0 vs rest (Y0), class 2 vs rest (Y1)"""
    data = load_wine()
    X = StandardScaler().fit_transform(data.data)
    Y0 = (data.target == 0).astype(np.int64)
    Y1 = (data.target == 2).astype(np.int64)
    save_dataset("datasets/wine", X.astype(np.float32), Y0, Y1)


def prepare_compas():
    """COMPAS: Use the CSV from reconstruction/data/ or robustness_tree/module/data/"""
    # Try multiple paths
    for path in ["../reconstruction/data/compas.csv",
                 "../robustness_tree/module/data/compas.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break
    else:
        raise FileNotFoundError("compas.csv not found in reconstruction/data/ or robustness_tree/module/data/")

    # Last column is typically the target
    target_col = df.columns[-1]
    y = df[target_col].values
    X = df.drop(columns=[target_col]).values

    X = StandardScaler().fit_transform(X)
    Y0 = y.astype(np.int64)
    Y1 = (1 - y).astype(np.int64)  # flipped target as second task
    save_dataset("datasets/compas", X.astype(np.float32), Y0, Y1)


if __name__ == "__main__":
    print("Preparing datasets for neural network experiments...\n")

    print("1. Iris")
    prepare_iris()

    print("2. Seeds")
    prepare_seeds()

    print("3. Wine")
    prepare_wine()

    print("4. COMPAS")
    prepare_compas()

    print("\nDone! All datasets saved to datasets/")
