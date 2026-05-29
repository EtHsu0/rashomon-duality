"""Binary feature adversarial attack for decision trees.

This module implements adversarial attacks specifically for binary features,
where perturbations are feature flips (0→1 or 1→0) rather than continuous changes.
"""

import numpy as np
from collections import defaultdict
from tqdm import tqdm


class BinaryTreeAttack:
    """Adversarial attack for decision trees with binary features.
    
    Uses L0 norm (Hamming distance) to measure perturbations as number of feature flips.
    Finds minimal adversarial examples by flipping features to move samples into
    different decision tree leaves with opposite predictions.
    """
    
    def __init__(self, json_model, n_classes):
        """Initialize binary tree attack.
        
        Args:
            json_model: List containing one tree in XGBoost JSON format
            n_classes: Number of classes (must be 2 for binary classification)
        """
        if len(json_model) != 1:
            raise ValueError("This attack only supports single decision trees")
        if n_classes != 2:
            raise ValueError("Only binary classification is supported")
        
        self.json_model = json_model
        self.n_classes = n_classes
        
        # Extract leaf bounding boxes (feature constraints)
        bounds = defaultdict(lambda: np.array([0, 1]))  # Binary features: 0 or 1
        self.leaves = self._extract_binary_leaves(json_model[0], bounds)
    
    def _extract_binary_leaves(self, tree, bounds):
        """Recursively extract leaf nodes with their binary feature constraints.
        
        Args:
            tree: Tree node dictionary
            bounds: Dictionary mapping feature_id -> [lower, upper] bounds
            
        Returns:
            List of (constraints_dict, leaf_value) tuples
        """
        if "leaf" in tree:
            # Leaf node: return constraints and prediction
            from copy import deepcopy
            return [(deepcopy(bounds), tree["leaf"])]
        
        leaves = []
        feature_id = tree["split"]
        threshold = tree["split_condition"]
        
        # For binary features, threshold should be 0.5
        # Left child (yes): feature <= 0.5 → feature = 0
        # Right child (no): feature > 0.5 → feature = 1
        
        # Traverse left child (feature = 0)
        old_upper = bounds[feature_id][1]
        bounds[feature_id][1] = 0
        for child in tree["children"]:
            if child["nodeid"] == tree["yes"]:
                leaves.extend(self._extract_binary_leaves(child, bounds))
        bounds[feature_id][1] = old_upper
        
        # Traverse right child (feature = 1)
        old_lower = bounds[feature_id][0]
        bounds[feature_id][0] = 1
        for child in tree["children"]:
            if child["nodeid"] == tree["no"]:
                leaves.extend(self._extract_binary_leaves(child, bounds))
        bounds[feature_id][0] = old_lower
        
        return leaves
    
    def adversarial_examples(self, X, y, order=0, options={}):
        """Generate adversarial examples by flipping binary features.
        
        Args:
            X: Input samples (n_samples, n_features), values should be 0 or 1
            y: True labels (n_samples,)
            order: L-norm order (must be 0 for binary flips)
            options: Dict with keys:
                - epsilon: Maximum number of feature flips allowed
                - disable_progress_bar: Whether to show progress (default True)
        
        Returns:
            Adversarial examples (n_samples, n_features)
        """
        if order != 0:
            raise ValueError("Binary attack only supports L0 norm (order=0)")
        
        epsilon = options.get("epsilon", None)
        disable = options.get("disable_progress_bar", True)
        
        # Extract leaf constraints and predictions
        leaf_constraints, leaf_values = zip(*self.leaves)
        leaf_predictions = [int(value > 0) for value in leaf_values]
        
        success = 0
        total = len(y)
        X_adv = []
        
        for sample, label in tqdm(zip(X, y), total=len(X), disable=disable):
            best_flips = np.inf
            best_adv = None
            
            # Find which leaf the sample currently falls into
            current_leaf = None
            for idx, (constraints, pred) in enumerate(zip(leaf_constraints, leaf_predictions)):
                if self._sample_satisfies_constraints(sample, constraints):
                    current_leaf = idx
                    break
            
            # Try to find adversarial examples in leaves with different predictions
            for idx, (constraints, pred) in enumerate(zip(leaf_constraints, leaf_predictions)):
                if pred != label:
                    # Find minimal flips to satisfy this leaf's constraints
                    adv_sample, num_flips = self._min_flips_to_satisfy(sample, constraints)
                    
                    if num_flips < best_flips:
                        best_flips = num_flips
                        best_adv = adv_sample
            
            # Apply epsilon constraint
            if best_flips == np.inf:
                # No adversarial example found
                X_adv.append(sample)
            elif epsilon is None:
                # No epsilon limit
                X_adv.append(best_adv)
                if best_flips <= 1:  # Default threshold
                    success += 1
            else:
                # Check epsilon constraint
                if best_flips <= epsilon:
                    X_adv.append(best_adv)
                    success += 1
                else:
                    X_adv.append(sample)
        
        if not disable or epsilon is not None:
            print(f"Success count: {success}/{total}")
        
        return np.array(X_adv)
    
    def _sample_satisfies_constraints(self, sample, constraints):
        """Check if sample satisfies all feature constraints.
        
        Args:
            sample: Feature vector (n_features,)
            constraints: Dict mapping feature_id -> [lower, upper]
            
        Returns:
            True if sample satisfies all constraints
        """
        for feat_id, (lower, upper) in constraints.items():
            if sample[feat_id] < lower or sample[feat_id] > upper:
                return False
        return True
    
    def _min_flips_to_satisfy(self, sample, constraints):
        """Find minimum flips needed to satisfy constraints.
        
        Args:
            sample: Original feature vector
            constraints: Dict mapping feature_id -> [lower, upper]
            
        Returns:
            (adversarial_sample, num_flips) tuple
        """
        adv_sample = sample.copy()
        num_flips = 0
        
        for feat_id, (lower, upper) in constraints.items():
            current_value = sample[feat_id]
            
            # Check if current value violates constraint
            if current_value < lower:
                # Need to flip to 1 (upper bound)
                adv_sample[feat_id] = 1
                if current_value != 1:
                    num_flips += 1
            elif current_value > upper:
                # Need to flip to 0 (lower bound)
                adv_sample[feat_id] = 0
                if current_value != 0:
                    num_flips += 1
            # else: current value satisfies constraint, no flip needed
        
        return adv_sample, num_flips
    
    def predict(self, X):
        """Predict class labels for samples.
        
        Args:
            X: Input samples (n_samples, n_features)
            
        Returns:
            Predicted labels (n_samples,)
        """
        leaf_constraints, leaf_values = zip(*self.leaves)
        leaf_predictions = [int(value > 0) for value in leaf_values]
        
        predictions = []
        for sample in X:
            # Find which leaf the sample falls into
            pred = None
            for constraints, leaf_pred in zip(leaf_constraints, leaf_predictions):
                if self._sample_satisfies_constraints(sample, constraints):
                    pred = leaf_pred
                    break
            
            if pred is None:
                # Shouldn't happen, but default to 0
                pred = 0
            
            predictions.append(pred)
        
        return np.array(predictions)
    
    def adversarial_accuracy(self, X, y, epsilon):
        """Compute accuracy after adversarial attack.
        
        Args:
            X: Input samples
            y: True labels
            epsilon: Maximum number of flips allowed
            
        Returns:
            Accuracy after attack (float)
        """
        X_adv = self.adversarial_examples(X, y, order=0, options={"epsilon": epsilon, "disable_progress_bar": True})
        predictions = self.predict(X_adv)
        return np.mean(predictions == y)
