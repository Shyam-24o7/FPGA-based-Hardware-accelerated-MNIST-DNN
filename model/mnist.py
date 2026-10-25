"""MNIST loader with no torchvision dependency.

Downloads the four IDX files once into model/data/ and returns uint8 arrays:
images (N, 28, 28) and labels (N,).
"""

import gzip
import os
import urllib.request

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(name):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name)
    if os.path.exists(path):
        return path
    last_err = None
    for base in MIRRORS:
        try:
            urllib.request.urlretrieve(base + name, path + ".part")
            os.replace(path + ".part", path)
            return path
        except OSError as err:
            last_err = err
    raise RuntimeError(f"could not download {name}: {last_err}")


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load(split):
    """split is 'train' or 'test'. Returns (images uint8 [N,28,28], labels uint8 [N])."""
    images = _read_idx(_download(FILES[f"{split}_images"]))
    labels = _read_idx(_download(FILES[f"{split}_labels"]))
    return images, labels
