import os

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from model.LPRNet import ChannelPool2d, build_lprnet

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


@pytest.mark.parametrize(
    "channels, stride_hw, channel_stride, maxpool3d_stride",
    [
        (64, 1, 1, (1, 1, 1)),
        (128, (1, 2), 2, (2, 1, 2)),
        (256, (1, 2), 4, (4, 1, 2)),
    ],
)
def test_channel_pool_matches_maxpool3d(channels, stride_hw, channel_stride, maxpool3d_stride):
    # ChannelPool2d must reproduce, bit for bit, the original MaxPool3d that
    # both spatially pools and strides channels, so the pretrained weights
    # stay valid while becoming ONNX/TensorRT friendly (issue #66).
    x = torch.randn(2, channels, 20, 90)
    reference = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=maxpool3d_stride)(x)
    out = ChannelPool2d(stride_hw=stride_hw, channel_stride=channel_stride)(x)

    assert out.shape == reference.shape
    assert torch.equal(out, reference)


def test_pretrained_weights_still_load():
    # The architecture change must not alter state_dict keys.
    from data.load_data import CHARS

    weights = os.path.join(REPO_ROOT, "weights", "Final_LPRNet_model.pth")
    net = build_lprnet(phase=False, class_num=len(CHARS))
    net.load_state_dict(torch.load(weights, map_location="cpu"))
