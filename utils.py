"""Shared helpers for LPRNet training and evaluation."""

import argparse
import os

import cv2
import numpy as np


def imread_unicode(path):
    """Read an image whose path may contain non-ASCII characters.

    ``cv2.imread`` cannot open paths with non-ASCII characters on Windows,
    which breaks the bundled Chinese plate filenames (issues #64, #77).
    Decoding from the raw bytes works regardless of the platform, and a
    missing or undecodable file raises a clear error instead of letting a
    ``None`` propagate into ``image.shape`` (issue #34).
    """
    if not os.path.exists(path):
        raise FileNotFoundError("Image not found: {}".format(path))
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode image (corrupt or unsupported format): {}".format(path))
    return image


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


def encode_label(imgname, chars_dict):
    """Map each character of a plate string to its class index.

    A missing character raises a descriptive error instead of a bare
    ``KeyError``, which is the cryptic failure behind many "Accuracy 0.0"
    reports on custom datasets (issues #91, #76, #75, #74, #50).
    """
    label = []
    for c in imgname:
        if c not in chars_dict:
            raise ValueError(
                "Character {!r} in plate {!r} is not in CHARS. Add it to CHARS "
                "in data/load_data.py or fix the filename.".format(c, imgname))
        label.append(chars_dict[c])
    return label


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
