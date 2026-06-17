# Changelog

All notable changes to this maintained fork are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/), and
this project adheres to semantic versioning.

## [1.2.0] - 2026-06-17

### Fixed
- The network was always built in eval mode, even while training, because the
  boolean phase flag was compared against the string `"train"` (#80).
- Evaluation was not reproducible: the dataset shuffled its file list with an
  unseeded RNG and the eval loader shuffled again. The file list is now sorted
  and evaluation no longer shuffles, giving a stable metric across runs (#39).

### Added
- `ChannelPool2d` replaces `nn.MaxPool3d` with an exactly-equivalent
  channel-stride + 2D max-pool, so the model exports to ONNX and runs under
  onnxruntime/TensorRT while keeping the pretrained weights valid (#66, #99).
- `export_onnx.py` to export a checkpoint to ONNX, verified to match the
  PyTorch outputs under onnxruntime.

## [1.1.0] - 2026-06-17

Maintenance release: modernizes the code for current NumPy/PyTorch and fixes
several long-standing crashes reported on the upstream project.

### Fixed
- Training crashed on NumPy >= 1.24 because of the removed `np.int` alias.
- `ZeroDivisionError` during evaluation when the test set was smaller than the
  batch size or empty; small test sets are now evaluated correctly.
  (#65, #62, #45)
- `--cuda` could not be disabled because of an `argparse type=bool` bug,
  preventing CPU-only runs; checkpoints now load on CPU via `map_location`.
  (#35)
- `cv2.imread` returned `None` for non-ASCII (e.g. Chinese) filenames on
  Windows, crashing with "NoneType has no attribute shape". (#64, #77, #34)
- A bare `KeyError` for plate characters missing from `CHARS`, a common cause
  of "Accuracy 0.0" on custom datasets; the error now names the offending
  character. (#91, #76, #75, #74, #50)

### Added
- `utils.py` with shared, unit-tested helpers.
- A pytest suite under `tests/` and a GitHub Actions workflow.
- Dataset-format and troubleshooting documentation in the README.
