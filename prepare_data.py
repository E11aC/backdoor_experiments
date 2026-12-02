"""
Step 1 (run once per dataset): convert GTSRB or CIFAR-10 into one small numpy file at 32x32.

Why: decoding ~52k PNGs every epoch is the main reason backdoor runs are slow.
We decode and resize to 32x32 ONCE, then every training run loads a ~150 MB
file straight onto the GPU.

Usage:
    python prepare_data.py --dataset cifar10                       # downloads CIFAR-10 -> data/cifar10.npz
    python prepare_data.py --dataset cifar10 --cifar_root path     # folder that already has cifar-10-batches-py
    python prepare_data.py --kaggle_dir /path/to/gtsrb-german-traffic-sign --out data/gtsrb32.npz
    python prepare_data.py --download --out data/gtsrb32.npz      # uses kagglehub

Output npz keys: x_train (N,32,32,3 uint8), y_train (N,), x_test, y_test
Resize matches BackdoorBench (torchvision Resize((32,32)) on PIL = bilinear, antialiased).
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

SIZE = 32


def find_root(d):
    for root, _, files in os.walk(d):
        if "Train.csv" in files and "Test.csv" in files:
            return root
    raise FileNotFoundError(f"Could not find Train.csv / Test.csv under {d}")


def read_csv(root, name):
    paths, labels = [], []
    with open(os.path.join(root, name)) as f:
        for row in csv.DictReader(f):
            paths.append(os.path.join(root, row["Path"]))
            labels.append(int(row["ClassId"]))
    return paths, np.array(labels, dtype=np.int64)


def load_one(path):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_all(paths, workers):
    with ProcessPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(load_one, paths, chunksize=512)))


def prepare_cifar10(root, out):
    """CIFAR-10 is already 32x32, so this only converts torchvision's copy to the same npz format."""
    from torchvision.datasets import CIFAR10
    tr = CIFAR10(root, train=True, download=True)
    te = CIFAR10(root, train=False, download=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(out, x_train=tr.data, y_train=np.array(tr.targets, dtype=np.int64),
             x_test=te.data, y_test=np.array(te.targets, dtype=np.int64))
    print(f"saved {out}: train {tr.data.shape}, test {te.data.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gtsrb", choices=["gtsrb", "cifar10"])
    ap.add_argument("--cifar_root", default="data/cifar10_raw", help="where CIFAR-10 is (or will be downloaded)")
    ap.add_argument("--kaggle_dir", default=None)
    ap.add_argument("--download", action="store_true", help="download with kagglehub")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    if args.dataset == "cifar10":
        prepare_cifar10(args.cifar_root, args.out or "data/cifar10.npz")
        return
    args.out = args.out or "data/gtsrb32.npz"
    if args.download:
        import kagglehub
        args.kaggle_dir = kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
    assert args.kaggle_dir, "pass --kaggle_dir or --download"
    root = find_root(args.kaggle_dir)
    print("dataset root:", root)

    tr_p, y_tr = read_csv(root, "Train.csv")
    te_p, y_te = read_csv(root, "Test.csv")
    print(f"decoding {len(tr_p)} train + {len(te_p)} test images ...")
    x_tr = load_all(tr_p, args.workers)
    x_te = load_all(te_p, args.workers)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    counts = np.bincount(y_tr, minlength=43)
    print(f"saved {args.out}: train {x_tr.shape}, test {x_te.shape}")
    print(f"largest classes: {np.argsort(-counts)[:5].tolist()} with {np.sort(counts)[::-1][:5].tolist()} images")
    print(f"smallest class size: {counts.min()}  (class {counts.argmin()})")


if __name__ == "__main__":
    main()
