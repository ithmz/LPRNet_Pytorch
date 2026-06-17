import glob
import os

import pytest

from utils import imread_unicode

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _a_sample_image():
    matches = sorted(glob.glob(os.path.join(REPO_ROOT, "data", "test", "*.jpg")))
    assert matches, "expected sample images under data/test"
    return matches[0]


def test_imread_unicode_reads_non_ascii_path():
    # The bundled plates have Chinese filenames; cv2.imread fails on such
    # paths on Windows (issues #64, #77). imread_unicode must read them.
    image = imread_unicode(_a_sample_image())

    assert image is not None
    assert image.ndim == 3 and image.shape[2] == 3


def test_imread_unicode_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        imread_unicode("does/not/exist_皖A1234.jpg")


def test_imread_unicode_corrupt_file_raises(tmp_path):
    # File exists but is not a decodable image (issue #34): clear error,
    # not a downstream 'NoneType has no attribute shape'.
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not a real image")

    with pytest.raises(ValueError):
        imread_unicode(str(bad))
