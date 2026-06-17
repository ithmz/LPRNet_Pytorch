import numpy as np

from utils import compute_accuracy, to_label_array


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
