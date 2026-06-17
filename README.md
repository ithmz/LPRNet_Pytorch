# LPRNet_Pytorch

[![tests](https://github.com/ithmz/LPRNet_Pytorch/actions/workflows/tests.yml/badge.svg)](https://github.com/ithmz/LPRNet_Pytorch/actions/workflows/tests.yml)

> **Actively maintained fork** of [sirius-ai/LPRNet_Pytorch](https://github.com/sirius-ai/LPRNet_Pytorch),
> which has been unmaintained since 2023. This fork modernizes the code for
> current NumPy/PyTorch and fixes several long-standing crashes. See the
> [CHANGELOG](CHANGELOG.md) for details.

Pytorch Implementation For LPRNet, A High Performance And Lightweight License Plate Recognition Framework.  
完全适用于中国车牌识别（Chinese License Plate Recognition）及国外车牌识别！  
目前仅支持同时识别蓝牌和绿牌即新能源车牌等中国车牌，但可通过扩展训练数据或微调支持其他类型车牌及提高识别准确率！

# dependencies

- pytorch >= 1.0.0
- opencv-python 3.x
- python 3.x
- imutils
- Pillow
- numpy

# pretrained model

* [pretrained_model](https://github.com/sirius-ai/LPRNet_Pytorch/tree/master/weights/)

# training and testing

1. prepare your datasets, image size must be 94x24.
2. base on your datsets path modify the scripts its hyperparameters --train_img_dirs or --test_img_dirs.
3. adjust other hyperparameters if need.
4. run 'python train_LPRNet.py' or 'python test_LPRNet.py'.
5. if want to show testing result, add '--show true' or '--show 1' to run command.

# dataset format

The label of each image is read from its filename: everything before the
first `-` or `_`. For example `皖A4P668.jpg`, `皖A4P668-0.jpg` and
`皖A4P668_anything.jpg` all carry the label `皖A4P668`. Every character in
that label must exist in `CHARS` (defined in `data/load_data.py`).

# troubleshooting

- **`Test Accuracy: 0.0`** usually means one of:
  - your test set is smaller than `--test_batch_size` (it is now evaluated,
    but make sure the batch size is sensible for small sets);
  - the filename label contains characters that are not in `CHARS`;
  - you are running the pretrained Chinese-plate model on a different plate
    format — fine-tune or retrain on your own data.
- **`Character '?' ... is not in CHARS`** means a filename uses a character
  the model does not know. Either fix the filename or extend `CHARS`.
- **Extending `CHARS`** changes `class_num`, so the bundled pretrained model
  will no longer load (size mismatch). Train from scratch or adapt the final
  layer when you change the character set.
- **CPU only**: pass `--cuda false`. A GPU-trained checkpoint loads on CPU
  automatically.

# performance

- personal test datasets.
- include blue/green license plate.
- images are very widely.
- total test images number is 27320.

|  size  | personal test imgs(%) | inference@gtx 1060(ms) |
| ------ | --------------------- | ---------------------- |
|  1.7M  |         96.0+         |          0.5-          |

# exporting to ONNX

The model exports cleanly to ONNX (and on to TensorRT) and matches the
PyTorch outputs under onnxruntime:

```
pip install onnx onnxruntime
python export_onnx.py --pretrained_model ./weights/Final_LPRNet_model.pth --output ./weights/lprnet.onnx
```

The exported graph has a dynamic batch dimension (`input` / `logits`).

# running the tests

```
pip install pytest numpy opencv-python-headless
pytest
```

# References

1. [LPRNet: License Plate Recognition via Deep Neural Networks](https://arxiv.org/abs/1806.10447v1)
2. [PyTorch中文文档](https://pytorch-cn.readthedocs.io/zh/latest/)

# acknowledgements

This is a maintained fork of [sirius-ai/LPRNet_Pytorch](https://github.com/sirius-ai/LPRNet_Pytorch).
All credit for the original implementation goes to the upstream authors; this
fork only adds bug fixes, tests and packaging. Licensed under Apache-2.0.

# postscript

If you found this useful, please give me a star, thanks!
