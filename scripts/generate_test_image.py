"""
generate_test_image.py
Generate one hex test image per digit (0-9) from the MNIST test set.

Output: sim/test_digit_N.hex  (784 lines, one 2-digit hex byte per line)
        sim/expected_digits.txt (digit index -> expected label)

Usage:
    python scripts/generate_test_image.py

Requires either:
    pip install torchvision          (preferred)
  or the raw MNIST binary files downloaded from http://yann.lecun.com/exdb/mnist/
"""

import os
import struct
import urllib.request

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "sim")

# ---------------------------------------------------------------------------
# Attempt 1: torchvision
# ---------------------------------------------------------------------------
def generate_via_torchvision():
    import torchvision
    import torchvision.transforms as transforms

    dataset = torchvision.datasets.MNIST(
        root=os.path.join(os.path.dirname(__file__), "..", ".mnist_cache"),
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )

    found = {}
    for img_tensor, label in dataset:
        if label not in found:
            # Convert back to uint8 pixel values (0-255)
            pixels = (img_tensor.squeeze().numpy() * 255).astype("uint8").flatten()
            found[label] = pixels
        if len(found) == 10:
            break

    return found


# ---------------------------------------------------------------------------
# Attempt 2: raw MNIST binary (no extra deps)
# ---------------------------------------------------------------------------
MNIST_URLS = {
    "images": "http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz",
    "labels": "http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz",
}


def download_raw_mnist(cache_dir):
    import gzip
    os.makedirs(cache_dir, exist_ok=True)
    files = {}
    for key, url in MNIST_URLS.items():
        gz_path = os.path.join(cache_dir, os.path.basename(url))
        raw_path = gz_path.replace(".gz", "")
        if not os.path.exists(raw_path):
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, gz_path)
            with gzip.open(gz_path, "rb") as f_in, open(raw_path, "wb") as f_out:
                f_out.write(f_in.read())
        files[key] = raw_path
    return files


def generate_via_raw_mnist():
    cache_dir = os.path.join(os.path.dirname(__file__), "..", ".mnist_cache", "raw")
    files = download_raw_mnist(cache_dir)

    with open(files["labels"], "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        labels = list(f.read(n))

    with open(files["images"], "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        pixels_all = f.read(n * rows * cols)

    found = {}
    for idx, label in enumerate(labels):
        if label not in found:
            start = idx * rows * cols
            pixels = list(pixels_all[start : start + rows * cols])
            found[label] = pixels
        if len(found) == 10:
            break

    return found


# ---------------------------------------------------------------------------
# Write hex files
# ---------------------------------------------------------------------------
def write_hex_files(digit_map):
    os.makedirs(OUT_DIR, exist_ok=True)
    expected_path = os.path.join(OUT_DIR, "expected_digits.txt")

    with open(expected_path, "w") as ef:
        for digit in sorted(digit_map):
            pixels = digit_map[digit]
            hex_path = os.path.join(OUT_DIR, f"test_digit_{digit}.hex")
            with open(hex_path, "w") as hf:
                for px in pixels:
                    hf.write(f"{int(px):02x}\n")
            ef.write(f"{digit}\n")
            print(f"Written {hex_path}")

    print(f"Written {expected_path}")
    print("Done. Place the sim/ folder in your xsim working directory before simulating.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        import torchvision  # noqa: F401
        print("Using torchvision to fetch MNIST ...")
        digit_map = generate_via_torchvision()
    except ImportError:
        print("torchvision not found, falling back to raw MNIST download ...")
        digit_map = generate_via_raw_mnist()

    write_hex_files(digit_map)
