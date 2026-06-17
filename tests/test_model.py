import pytest

torch = pytest.importorskip("torch")

from model.LPRNet import build_lprnet


def test_build_lprnet_train_phase_enables_training_mode():
    # Regression for issue #80: callers pass a boolean phase flag, but
    # build_lprnet compared it against the string "train", so the network
    # was always built in eval mode — even while training.
    net = build_lprnet(phase=True, class_num=68)
    assert net.training is True


def test_build_lprnet_eval_phase_enables_eval_mode():
    net = build_lprnet(phase=False, class_num=68)
    assert net.training is False


def test_build_lprnet_accepts_train_string():
    net = build_lprnet(phase="train", class_num=68)
    assert net.training is True
