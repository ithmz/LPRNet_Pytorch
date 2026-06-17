"""Shared helpers for LPRNet training and evaluation."""

import argparse

import numpy as np


def str2bool(value):
    """Parse a boolean argparse flag.

    ``type=bool`` is unusable with argparse because ``bool("False")`` is
    ``True``, so ``--cuda False`` could never disable CUDA (issue #35).
    """
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in ("true", "t", "yes", "y", "1"):
        return True
    if normalized in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected, got {!r}".format(value))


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
