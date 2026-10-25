"""Train the FP32 DNN and CNN on MNIST.

Inputs are fed exactly as the hardware sees them, (pixel >> 1) / 127.5, so
input quantization adds no error. The CNN flattens in NHWC order so its fc1
weights already match the hardware layout.

Usage: python model/train.py [--epochs 8] [--model dnn|cnn|both]
Writes model/out/{dnn,cnn}_fp32.pt
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mnist

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
INPUT_SCALE = 1.0 / 127.5


class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 1, 28, 28)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.permute(0, 2, 3, 1).flatten(1)  # NHWC flatten, matches hardware
        x = F.relu(self.fc1(x))
        return self.fc2(x)


MODELS = {"dnn": DNN, "cnn": CNN}


def to_input(images):
    """uint8 [N,28,28] -> float tensor of what the hardware computes on."""
    return torch.from_numpy((images.astype(np.int64) >> 1).astype(np.float32) * INPUT_SCALE)


def evaluate(model, x, y, batch=1000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            correct += (model(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
    return correct / len(x)


def train(name, epochs, seed=0):
    torch.manual_seed(seed)
    tr_img, tr_lbl = mnist.load("train")
    te_img, te_lbl = mnist.load("test")
    x_tr, y_tr = to_input(tr_img), torch.from_numpy(tr_lbl.astype(np.int64))
    x_te, y_te = to_input(te_img), torch.from_numpy(te_lbl.astype(np.int64))

    model = MODELS[name]()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(x_tr))
        for i in range(0, len(x_tr), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        acc = evaluate(model, x_te, y_te)
        print(f"[{name}] epoch {epoch + 1}/{epochs} test acc {acc * 100:.2f}% ({time.time() - t0:.0f}s)")

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, f"{name}_fp32.pt"))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--model", choices=["dnn", "cnn", "both"], default="both")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    for name in (["dnn", "cnn"] if args.model == "both" else [args.model]):
        train(name, args.epochs)


if __name__ == "__main__":
    main()
