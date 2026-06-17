import argparse

import numpy as np
import pytest

from utils import compute_accuracy, encode_label, str2bool, to_label_array


def test_to_label_array_returns_integer_array():
    # Labels reach collate_fn as a flat list of class indices.
    result = to_label_array([3, 1, 4, 1, 5])

    assert result.tolist() == [3, 1, 4, 1, 5]
    assert np.issubdtype(result.dtype, np.integer)


def test_to_label_array_works_on_modern_numpy():
    # Regression for `np.int` removal in NumPy >= 1.24: building the label
    # array must not rely on the removed alias.
    result = to_label_array([0, 65, 67])

    assert result.tolist() == [0, 65, 67]


def test_compute_accuracy_normal_case():
    # 8 correct out of 10 evaluated plates.
    assert compute_accuracy(tp=8, tn_1=1, tn_2=1) == 0.8


def test_compute_accuracy_zero_samples_does_not_raise():
    # Regression for issues #65, #62, #45: when the test set is smaller than
    # the batch size, every counter stays at 0 and the accuracy computation
    # must not raise ZeroDivisionError.
    assert compute_accuracy(tp=0, tn_1=0, tn_2=0) == 0.0


@pytest.mark.parametrize("value", ["false", "False", "0", "no", "n", "f"])
def test_str2bool_falsey_strings(value):
    # Regression for issue #35: argparse `type=bool` makes `--cuda False`
    # evaluate to True because bool("False") is truthy.
    assert str2bool(value) is False


@pytest.mark.parametrize("value", ["true", "True", "1", "yes", "y", "t"])
def test_str2bool_truthy_strings(value):
    assert str2bool(value) is True


def test_str2bool_passes_through_bool():
    assert str2bool(True) is True
    assert str2bool(False) is False


def test_str2bool_rejects_garbage():
    with pytest.raises(argparse.ArgumentTypeError):
        str2bool("maybe")


def test_encode_label_maps_characters_to_indices():
    chars_dict = {"A": 0, "B": 1, "C": 2}
    assert encode_label("ABC", chars_dict) == [0, 1, 2]


def test_encode_label_unknown_character_raises_clear_error():
    # Regression for the cryptic KeyError behind many "Accuracy 0.0" reports
    # (issues #91, #76, #75, #74, #50): the message must name the offending
    # character and the plate.
    chars_dict = {"A": 0}
    with pytest.raises(ValueError) as excinfo:
        encode_label("AZ", chars_dict)
    message = str(excinfo.value)
    assert "Z" in message
    assert "AZ" in message
