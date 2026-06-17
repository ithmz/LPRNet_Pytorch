"""Shared helpers for LPRNet training and evaluation."""

import numpy as np


def to_label_array(labels):
    """Flatten a batch of label indices into a 1-D integer array.

    Uses an explicit integer dtype because ``np.int`` was removed in
    NumPy >= 1.24.
    """
    return np.asarray(labels).flatten().astype(np.int64)


def compute_accuracy(tp, tn_1, tn_2):
    """Return the greedy-decode accuracy, guarding against an empty set.

    When the evaluation set is smaller than the batch size no plates are
    scored and every counter stays at 0; returning 0.0 avoids a
    ``ZeroDivisionError`` (issues #65, #62, #45).
    """
    total = tp + tn_1 + tn_2
    if total == 0:
        return 0.0
    return tp * 1.0 / total
