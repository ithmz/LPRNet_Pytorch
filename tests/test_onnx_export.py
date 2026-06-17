import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from export_onnx import export_model
from model.LPRNet import build_lprnet


def test_onnx_export_runs_and_matches_torch(tmp_path):
    # With MaxPool3d replaced, the network must export to ONNX and produce the
    # same logits under onnxruntime, with a working dynamic batch axis (#66).
    net = build_lprnet(phase=False, class_num=68, dropout_rate=0)
    net.eval()
    onnx_path = str(tmp_path / "lprnet.onnx")
    export_model(net, onnx_path)

    x = torch.randn(3, 3, 24, 94)  # batch > 1 exercises the dynamic axis
    with torch.no_grad():
        torch_out = net(x).numpy()

    session = ort.InferenceSession(onnx_path)
    onnx_out = session.run(["logits"], {"input": x.numpy()})[0]

    assert onnx_out.shape == torch_out.shape
    assert np.allclose(torch_out, onnx_out, atol=1e-4)
