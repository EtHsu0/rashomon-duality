"""
Model wrappers for Rashomon set experiments.
Adapted from treefarms.py and archive wrappers, simplified for research use.
"""
import os
import json
import logging
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import accuracy_score

from treefarms import TREEFARMS
from src.tree_classifier import TreeClassifier


class RsetWrapper:
    """Wrapper around TREEFARMS for Rashomon set generation and management."""
    
    def __init__(self, config):
        """Initialize the RsetWrapper with configuration.
        
        Args:
            config (dict): Configuration for TREEFARMS model, e.g.:
                - regularization: float
                - depth_budget: int
                - rashomon_bound_adder: float (optional)
        """
        self.config = config
        self.model = TREEFARMS(config)
        self.special_tree = {}
        self.n_features_ = None
        self.n_features_in_ = None
        self.classes_ = None
        self.n_classes_ = None
        self.n_train_ = None  # Store training set size for normalization
        self.class_counts_ = None  # Store per-class counts for consistent tree synthesis

    def fit(self, X, y):
        """Fit the TREEFARMS model to the data.
        
        Args:
            X (np.ndarray or pd.DataFrame): Feature matrix (must be binary).
            y (np.ndarray or pd.Series): Target vector.
        """
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)
        if isinstance(y, np.ndarray):
            y = pd.Series(y)
            
        self.model.fit(X, y)
        self.n_features_ = X.shape[1]
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_train_ = len(y)  # Store training set size
        
        # Store per-class counts for consistent tree synthesis
        self.class_counts_ = {}
        for c in self.classes_:
            self.class_counts_[c] = int(np.sum(y == c))
        
        # Find special trees
        self._find_optimal_tree()
        
    def _find_optimal_tree(self):
        """Find and store the optimal tree index."""
        model_set = self.model.model_set
        metric_values = np.array(model_set.available_metrics["metric_values"])
        
        if metric_values.shape[0] == 0:
            logging.warning("No trees found in Rashomon set")
            return
            
        # Find optimal tree (lowest objective value)
        optimal_idx = np.argmin(metric_values[:, 1])
        pointer = model_set.available_metrics["metric_pointers"][optimal_idx]
        
        # Store the optimal tree index directly (use optimal_idx as tree index)
        self.special_tree["optimal_tree"] = optimal_idx
        
    def _get_raw_idx_from_pointer(self, pointer, idx_within_pointer=0):
        """Convert pointer and index to raw tree index."""
        # Simplified: just return the pointer as the index
        return pointer
        
    def ntrees(self):
        """Return the total number of trees in the Rashomon set."""
        return self.model.model_set.model_count
        
    def get_tree(self, idx, X_train=None, y_train=None):
        """Get a tree at the given index as a TreeClassifier.
        
        Args:
            idx (int): Index of the tree in the Rashomon set.
            X_train (np.ndarray, optional): Training data to compute actual node counts.
            y_train (np.ndarray, optional): Training labels to compute actual node counts.
            
        Returns:
            TreeClassifier: The tree at the given index with real or synthesized counts.
        """
        tree_json = self.model.model_set.get_tree_at_idx_raw(idx)
        tree = build_tree_classifier_from_json(tree_json, 
                                                classes=tuple(self.classes_),
                                                n_features=self.n_features_,
                                                class_counts=self.class_counts_)
        
        # If training data provided, compute ACTUAL node counts by running data through tree
        if X_train is not None and y_train is not None:
            tree = populate_tree_with_actual_counts(tree, X_train, y_train)
        
        return tree
    
    def get_optimal_tree(self):
        """Get the optimal tree."""
        if "optimal_tree" not in self.special_tree:
            raise ValueError("No optimal tree found. Fit the model first.")
        return self.get_tree(self.special_tree["optimal_tree"])
    
    def get_tree_num_leaves(self, idx):
        """Get the number of leaves in a tree."""
        tree = self.get_tree(idx)
        return tree.get_n_leaves()
    
    def predict(self, X, idx=None):
        """Predict using a tree from the Rashomon set.
        
        Args:
            X (np.ndarray): Feature matrix.
            idx (int, optional): Index of tree to use. If None, uses optimal tree.
            
        Returns:
            np.ndarray: Predicted labels.
        """
        if idx is None:
            tree = self.get_optimal_tree()
        else:
            tree = self.get_tree(idx)
        return tree.predict(X)
    
    def predict_all(self, X):
        """Generate predictions for all trees in the Rashomon set.
        
        Args:
            X (np.ndarray): Feature matrix.
            
        Returns:
            np.ndarray: Array of predictions from all trees, shape (n_trees, n_samples).
        """
        predictions = []
        for i in range(self.ntrees()):
            pred = self.predict(X, idx=i)
            predictions.append(pred)
        return np.array(predictions)
    
    def score(self, X, y, idx=None):
        """Compute accuracy score.
        
        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): True labels.
            idx (int, optional): Index of tree to use. If None, uses optimal tree.
            
        Returns:
            float: Accuracy score.
        """
        y_pred = self.predict(X, idx=idx)
        return accuracy_score(y, y_pred)


class RFWrapper:
    """Wrapper to select diverse trees from a Rashomon set to form an ensemble."""
    
    def __init__(self, rset, n_estimators, rules, rng, X_train, y_train):
        """Initialize RF wrapper with tree selection strategy.
        
        Args:
            rset (RsetWrapper): Fitted Rashomon set wrapper.
            n_estimators (int): Number of trees to select.
            rules (str): Selection strategy - one of:
                - 'random': Random selection
                - 'closest': Trees closest to optimal tree
                - 'farthest': Trees farthest from each other
                - 'increment': Incrementally spaced by distance
                - 'sparsest': Trees with fewest leaves
                - 'densest': Trees with most leaves
            rng: Random number generator.
            X_train (np.ndarray): Training data for evaluation.
            y_train (np.ndarray): Training labels for evaluation.
        """
        self.rset = rset
        self.n_features_ = rset.n_features_
        self.n_features_in_ = rset.n_features_in_
        self.n_classes_ = rset.n_classes_
        self.classes_ = rset.classes_
        
        tree_indices = self._select_trees(n_estimators, rules, rng, X_train, y_train)
        # Get trees with ACTUAL counts computed from training data
        self.estimators_ = [self._get_tree_with_counts(idx, X_train, y_train) for idx in tree_indices]
        self.tree_indices = tree_indices
        
    def _select_trees(self, n_estimators, rules, rng, X_train, y_train):
        """Select trees according to the specified strategy."""
        if rules == "sparsest" or rules == "densest":
            return self._select_by_sparsity(n_estimators, rules)
        elif rules == "random":
            return self._select_random(n_estimators, rng)
        elif rules in ["closest", "farthest", "increment"]:
            return self._select_by_distance(n_estimators, rules, rng, X_train)
        else:
            raise ValueError(f"Unknown selection rule: {rules}")
    
    def _select_by_sparsity(self, n_estimators, rules):
        """Select trees by number of leaves (sparsest or densest)."""
        leaves = [self.rset.get_tree_num_leaves(i) for i in range(self.rset.ntrees())]
        leaves = np.array(leaves)
        
        if rules == "sparsest":
            sorted_indices = np.argsort(leaves)
        else:  # densest
            sorted_indices = np.argsort(-leaves)
            
        if len(sorted_indices) < n_estimators:
            raise ValueError(f"Not enough trees ({len(sorted_indices)}) to select {n_estimators}")
            
        return sorted_indices[:n_estimators].tolist()
    
    def _select_random(self, n_estimators, rng):
        """Select trees randomly."""
        optimal_idx = self.rset.special_tree.get("optimal_tree", 0)
        tree_indices = [optimal_idx]
        
        if n_estimators == 1:
            return tree_indices
            
        candidates = np.arange(self.rset.ntrees())
        candidates = np.delete(candidates, optimal_idx)
        indices = rng.choice(candidates, n_estimators - 1, replace=False)
        tree_indices.extend(indices.tolist())
        return tree_indices
    
    def _get_tree_with_counts(self, idx, X_train, y_train):
        """Get a tree with actual node counts computed from training data."""
        return self.rset.get_tree(idx, X_train=X_train, y_train=y_train)
    
    def _select_by_distance(self, n_estimators, rules, rng, X_train):
        """Select trees based on prediction pattern distance."""
        from src.pred_pattern import BinSequence, pred_distances
        
        optimal_idx = self.rset.special_tree.get("optimal_tree", 0)
        tree_indices = [optimal_idx]
        
        if n_estimators == 1:
            return tree_indices
        
        # Get all predictions and convert to binary sequences
        predictions = self.rset.predict_all(X_train)
        predictions_bin = np.array([BinSequence(0, 0).from_array(pred).x for pred in predictions])
        
        if rules == "closest":
            # Select trees closest to optimal
            distances = [pred_distances(predictions_bin[i], predictions_bin[optimal_idx]) 
                        for i in range(len(predictions_bin))]
            sorted_indices = np.argsort(distances)
            sorted_indices = np.delete(sorted_indices, np.where(sorted_indices == optimal_idx)[0][0])
            tree_indices.extend(sorted_indices[:n_estimators - 1].tolist())
            
        elif rules == "increment":
            # Select trees incrementally spaced by distance
            distances = [pred_distances(predictions_bin[i], predictions_bin[optimal_idx]) 
                        for i in range(len(predictions_bin))]
            sorted_indices = np.argsort(distances)
            sorted_indices = np.delete(sorted_indices, np.where(sorted_indices == optimal_idx)[0][0])
            
            total_trees = len(sorted_indices)
            increment = total_trees // n_estimators
            current_idx = 0
            while len(tree_indices) < n_estimators:
                current_idx += increment
                if current_idx < len(sorted_indices):
                    tree_indices.append(sorted_indices[current_idx])
                else:
                    break
                    
        elif rules == "farthest":
            # Greedily select trees that maximize distance from already selected
            candidates = list(range(self.rset.ntrees()))
            candidates.remove(optimal_idx)
            
            while len(tree_indices) < n_estimators and candidates:
                best_idx = None
                max_total_dist = -1
                
                for idx in candidates:
                    total_dist = sum(pred_distances(predictions_bin[idx], predictions_bin[i]) 
                                   for i in tree_indices)
                    if total_dist > max_total_dist:
                        max_total_dist = total_dist
                        best_idx = idx
                
                if best_idx is not None:
                    tree_indices.append(best_idx)
                    candidates.remove(best_idx)
                else:
                    break
                    
        return tree_indices
    
    def predict(self, X):
        """Predict by majority vote of selected trees.
        
        Args:
            X (np.ndarray): Feature matrix.
            
        Returns:
            np.ndarray: Predicted labels.
        """
        predictions = np.array([tree.predict(X) for tree in self.estimators_])
        # Majority vote
        from scipy.stats import mode
        return mode(predictions, axis=0)[0].flatten()
    
    def score(self, X, y):
        """Compute accuracy score.
        
        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): True labels.
            
        Returns:
            float: Accuracy score.
        """
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)


def build_tree_classifier_from_json(obj, *, classes=(0, 1), n_features=None, class_counts=None):
    """Build a TreeClassifier from TreeFARMS JSON format.
    
    TreeFARMS trees have nodes like:
      {"feature": 9, "relation": "==", "reference": "true", "true": {...}, "false": {...}}
    Leaves look like:
      {"prediction": 0}
    
    This assumes binary features with threshold at 0.5.
    
    Args:
        obj: Tree JSON object (dict, JSON string, or file path).
        classes: Tuple of class labels.
        n_features: Number of input features (inferred if None).
        class_counts: Dict mapping class label to count (for consistent root distribution).
        
    Returns:
        TreeClassifier: Built tree classifier with synthesized sample counts.
    """
    # Load JSON if needed
    if isinstance(obj, (bytes, bytearray)):
        obj = obj.decode("utf-8")
    if isinstance(obj, str):
        if os.path.exists(obj):
            with open(obj, "r", encoding="utf-8") as f:
                root = json.load(f)
        else:
            root = json.loads(obj)
    elif isinstance(obj, dict):
        root = obj
    else:
        raise TypeError(f"Unsupported input type: {type(obj).__name__}")
    
    def _is_leaf(n):
        return "prediction" in n
    
    def _ref_to_bit(v):
        """Convert reference value to binary (0 or 1)."""
        if isinstance(v, bool):
            return 1 if v else 0
        if isinstance(v, (int, np.integer)):
            return 1 if int(v) != 0 else 0
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("true", "1", "yes", "y", "t"):
                return 1
            if s in ("false", "0", "no", "n", "f"):
                return 0
        raise ValueError(f"Unsupported 'reference' value: {v!r}")
    
    # Build arrays in preorder (parent index < child indices)
    ch_left, ch_right, feat, thr = [], [], [], []
    leaf_vecs = []
    C = len(classes)
    
    stack = [(root, -1, False)]  # (node_dict, parent_idx, is_left)
    while stack:
        node, parent, is_left = stack.pop()
        i = len(ch_left)
        
        ch_left.append(-1)
        ch_right.append(-1)
        feat.append(-2)
        thr.append(-2.0)
        leaf_vecs.append(None)
        
        if _is_leaf(node):
            # Leaf node
            y = int(node["prediction"])
            v = np.zeros(C, dtype=float)
            v[y if 0 <= y < C else 0] = 1.0
            leaf_vecs[i] = v
        else:
            # Internal node
            rel = node.get("relation", "==")
            if rel != "==":
                raise NotImplementedError(f"Only '==' relation supported, got {rel!r}")
            
            ref_bit = _ref_to_bit(node.get("reference", True))
            node_feat = int(node["feature"])
            
            # Binary feature with threshold at 0.5
            feat[i] = node_feat
            thr[i] = 0.5
            
            # Map children: 0 -> left, 1 -> right
            # 'true' branch taken when X[feature] == ref_bit
            if ref_bit == 1:
                left_child, right_child = node["false"], node["true"]
            else:
                left_child, right_child = node["true"], node["false"]
            
            # Push right then left (so left is processed first, keeping preorder)
            stack.append((right_child, i, False))
            stack.append((left_child, i, True))
        
        # Update parent's child pointer
        if parent != -1:
            if is_left:
                ch_left[parent] = i
            else:
                ch_right[parent] = i
    
    n = len(ch_left)
    ch_left = np.asarray(ch_left, dtype=np.int32)
    ch_right = np.asarray(ch_right, dtype=np.int32)
    feat = np.asarray(feat, dtype=np.int32)
    thr = np.asarray(thr, dtype=float)
    
    # Build value array with synthesized counts
    # Use actual class distribution from training data to ensure all trees have consistent root
    value = np.zeros((n, 1, C), dtype=float)
    
    # Count leaves by prediction class
    leaf_indices = []
    leaf_predictions = []
    for i in range(n):
        if ch_left[i] == -1:
            leaf_indices.append(i)
            pred_class = np.argmax(leaf_vecs[i])
            leaf_predictions.append(pred_class)
    
    n_leaves = len(leaf_indices)
    
    if class_counts is not None and n_leaves > 0:
        # Synthesize counts using EXACT training class distribution
        # This ensures ALL trees have identical root cardinality for DRAFT compatibility
        
        # Group leaves by predicted class
        leaves_by_class = {}
        for leaf_idx, pred_class in zip(leaf_indices, leaf_predictions):
            if pred_class not in leaves_by_class:
                leaves_by_class[pred_class] = []
            leaves_by_class[pred_class].append(leaf_idx)
        
        # Distribute training class counts across leaves of each class
        for class_label in classes:
            if class_label not in class_counts:
                continue
            total_count_for_class = class_counts[class_label]
            class_leaves = leaves_by_class.get(class_label, [])
            
            if len(class_leaves) > 0:
                # Distribute evenly with remainder
                base_count = total_count_for_class // len(class_leaves)
                remainder = total_count_for_class % len(class_leaves)
                
                for idx, leaf_idx in enumerate(class_leaves):
                    leaf_count = base_count + (1 if idx < remainder else 0)
                    value[leaf_idx, 0, class_label] = float(leaf_count)
    else:
        # Fallback: unit counts (original behavior)
        for i in range(n):
            if ch_left[i] == -1:
                value[i, 0, :] = leaf_vecs[i]
    
    # Propagate counts up the tree
    for i in range(n - 1, -1, -1):
        if ch_left[i] != -1:
            value[i, 0, :] = value[ch_left[i], 0, :] + value[ch_right[i], 0, :]
    
    # Infer n_features if not provided
    if n_features is None:
        if np.any(feat >= 0):
            n_features = int(feat[feat >= 0].max() + 1)
        else:
            n_features = 0
    
    return TreeClassifier(
        children_left=ch_left,
        children_right=ch_right,
        feature=feat,
        threshold=thr,
        value=value,
        classes=classes,
        n_features_in=n_features,
    )


def populate_tree_with_actual_counts(tree, X_train, y_train):
    """Populate a tree's value array with actual sample counts from training data.
    
    This runs the training data through the tree and counts which samples
    (and their classes) reach each node. This gives DRAFT the real sample
    distribution it needs for accurate reconstruction.
    
    Args:
        tree (TreeClassifier): Tree with structure but possibly synthetic counts.
        X_train (np.ndarray): Training data, shape (n_samples, n_features).
        y_train (np.ndarray): Training labels, shape (n_samples,).
        
    Returns:
        TreeClassifier: Same tree with updated value array containing actual counts.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    n_samples = X_train.shape[0]
    n_nodes = tree.node_count
    n_classes = tree.n_classes_
    
    # Initialize count arrays
    node_counts = np.zeros((n_nodes, n_classes), dtype=float)
    
    # Run each sample through the tree and record which node it lands in
    for i in range(n_samples):
        sample = X_train[i]
        label = y_train[i]
        
        # Traverse from root to leaf
        node_id = 0
        while True:
            # Increment count for this class at this node
            node_counts[node_id, int(label)] += 1.0
            
            # Check if leaf
            if tree.children_left[node_id] == -1:
                break
            
            # Navigate to child based on feature value
            feature_idx = tree.feature[node_id]
            threshold = tree.threshold[node_id]
            
            if sample[feature_idx] <= threshold:
                node_id = tree.children_left[node_id]
            else:
                node_id = tree.children_right[node_id]
    
    # Update tree's value array with actual counts
    tree.value = node_counts.reshape(n_nodes, 1, n_classes)
    
    # Rebuild tree_ namespace to reflect new values
    tree._build_tree_namespace()
    
    return tree
