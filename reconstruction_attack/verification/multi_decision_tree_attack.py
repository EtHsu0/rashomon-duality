import json
import logging 
from collections import defaultdict
from copy import deepcopy
from itertools import product

import numpy as np
from tqdm import tqdm

from verification.attack import AttackWrapper
from verification.decision_tree_attack import handle_np_types, _extract_bounding_boxes

class MultiDecisionTreeAttackWrapper(AttackWrapper):
    def __init__(self, json_models, n_classes):
        if len(json_models) < 1:
            raise ValueError("No decision trees given")
        self.json_models = json_models

        if n_classes != 2:
            raise ValueError("Currently only binary classification is supported")
        self.n_classes = n_classes

        leaves_arr = []
        for json_model in json_models:
            bounds = defaultdict(lambda: np.array([-np.inf, np.inf]))
            leaves_arr.append(_extract_bounding_boxes(json_model, bounds))
        self.leaves_arr = leaves_arr

    def get_bounding_box(self, X):
        logger = logging.getLogger("MultiDecisionTreeAttackWrapper.get_bounding_box")

        # Sort 'leaves' by predictions
        bounding_boxes_0 = []
        bounding_boxes_1 = []
        for leaves in self.leaves_arr:
            bound_dicts, leaf_values = zip(*leaves)
            predictions = [value > 0 for value in leaf_values]
            tree_bounding_boxes_0 = []
            tree_bounding_boxes_1 = []
            for bound_dict, prediction in zip(bound_dicts, predictions):
                bounding_box = np.tile(np.array([-np.inf, np.inf]), (X.shape[1], 1))
                for i, bound in bound_dict.items():
                    bounding_box[i] = bound
                if prediction == 0:
                    tree_bounding_boxes_0.append(bounding_box)
                else:
                    tree_bounding_boxes_1.append(bounding_box)
            bounding_boxes_0.append(tree_bounding_boxes_0)
            bounding_boxes_1.append(tree_bounding_boxes_1)

        # Take the Cartesian product of the bounding boxes from each tree to get the final bounding boxes
        bounding_boxes_intersect_0 = []
        bounding_boxes_intersect_1 = []
        for combination in product(*bounding_boxes_0):
            bounding_box = np.tile(np.array([-np.inf, np.inf]), (X.shape[1], 1))
            for box in combination:
                bounding_box[:, 0] = np.maximum(bounding_box[:, 0], box[:, 0])
                bounding_box[:, 1] = np.minimum(bounding_box[:, 1], box[:, 1])
            bounding_boxes_intersect_0.append(bounding_box)
        for combination in product(*bounding_boxes_1):
            bounding_box = np.tile(np.array([-np.inf, np.inf]), (X.shape[1], 1))
            for box in combination:
                bounding_box[:, 0] = np.maximum(bounding_box[:, 0], box[:, 0])
                bounding_box[:, 1] = np.minimum(bounding_box[:, 1], box[:, 1])
            bounding_boxes_intersect_1.append(bounding_box)
        
        bounding_boxes = bounding_boxes_intersect_0 + bounding_boxes_intersect_1
        predictions = [0] * len(bounding_boxes_intersect_0) + [1] * len(bounding_boxes_intersect_1)

        print(f"Number of bounding boxes: {len(bounding_boxes)}")
        return np.array(bounding_boxes), predictions

    def assign_bounding_boxes(self, X):
        logger = logging.getLogger("MultiDecisionTreeAttackWrapper.assign_bounding_boxes")
        bounding_boxes, predictions = self.get_bounding_box(X)

        ret = np.full(X.shape[0], -1)
        for i, sample in enumerate(X):
            for box_idx, bounding_box in enumerate(bounding_boxes):
                # check if sample is in this bounding box
                if not (np.any(sample <= bounding_box[:, 0]) or np.any(sample > bounding_box[:, 1])):
                    if ret[i] != -1:
                        logger.error("Sample is in multiple bounding boxes")
                        logger.error("Sample: %s", sample)
                        logger.error("Bounding box: %s", bounding_box)
                        assert False
                    ret[i] = box_idx
        if np.any(ret == -1):
            logger.error("Sample is not in any bounding boxes")
            logger.error("Sample: %s", sample)
            assert False
        return ret

    def adversarial_examples(self, X, y, order, options={}):
        logger = logging.getLogger("MultiDecisionTreeAttackWrapper.adversarial_examples")
        # Turn 'leaves' into bounding boxes and leaf prediction values
        bounding_boxes, predictions = self.get_bounding_box(X)

        if "disable_progress_bar" in options:
            disable = options["disable_progress_bar"]
        else:
            disable = False

        X_adv = []
        epsilon = options.get("epsilon", None)
        shifter = 1e-7 # Fixing the issue where tiebreaks are not handled properly
        count_box_moves = defaultdict(int)
        count_leaves = defaultdict(int)
        count = 0
        for sample, label in tqdm(zip(X, y), total=X.shape[0], disable=disable):
            # Create a minimal adversarial example for each leaf
            # then choose the one with minimal distance
            best_distance = np.inf
            best_adv_example = None
            curr_box = None
            adv_box = None
            for idx, bounding_box in enumerate(bounding_boxes):
                prediction = predictions[idx]
                # check if sample is in this bounding box
                if not (np.any(sample <= bounding_box[:, 0]) or np.any(sample > bounding_box[:, 1])):
                    if curr_box is not None:
                        logger.error("Sample is in multiple bounding boxes")
                        logger.error("Sample: %s", sample)
                        logger.error("Bounding box: %s", bounding_box)
                        logger.error("Bounding curr: %s", curr_box)
                        assert False
                    curr_box = idx

                if prediction != label:
                    adv_example = np.clip(
                        sample, bounding_box[:, 0] + shifter, bounding_box[:, 1] - shifter
                    )
                    distance = np.linalg.norm(adv_example - sample, ord=order)

                    if distance < best_distance:
                        best_distance = distance
                        best_adv_example = adv_example
                        adv_box = idx

            X_adv_sample = None
            if best_distance == np.inf:
                adv_box = None
                X_adv_sample = np.full(len(sample), np.nan) if epsilon is None else sample
            else:
                direction = best_adv_example - sample
                if np.linalg.norm(direction, ord=order) > epsilon and order == 0:
                    differ_idx = np.where(direction != 0)[0]
                    chosen_idx = np.random.choice(differ_idx, size=epsilon, replace=False)
                    direction_l0 = np.zeros_like(direction)
                    direction_l0[chosen_idx] = direction[chosen_idx]
                    direction = direction_l0
                else:
                    count += 1
                X_adv_sample = sample + direction if epsilon is not None else best_adv_example
                
            X_adv.append(X_adv_sample)

            count_leaves[curr_box] += 1
            
            if epsilon is not None and best_distance < epsilon:
                count_box_moves[(curr_box, adv_box)] += 1

        return np.array(X_adv)
