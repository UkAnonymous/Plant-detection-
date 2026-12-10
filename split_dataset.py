"""
Split a raw image folder into train/val/test.

Raw layout (one folder per class):
    raw_data/
        hibiscus_healthy/ img1.jpg ...
        hibiscus_leaf_spot/ ...
        marigold_powdery_mildew/ ...

Usage:
    python split_dataset.py --raw raw_data --out data
"""
import argparse, random, shutil
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw_data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed)
    raw, out = Path(a.raw), Path(a.out)
    for cls_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        files = [f for f in cls_dir.iterdir() if f.suffix.lower() in EXT]
        random.shuffle(files)
        n = len(files)
        n_test, n_val = int(n * a.test), int(n * a.val)
        parts = {
            "test": files[:n_test],
            "val": files[n_test:n_test + n_val],
            "train": files[n_test + n_val:],
        }
        for split, items in parts.items():
            dest = out / split / cls_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy2(f, dest / f.name)
        print(f"{cls_dir.name}: {len(parts['train'])} train, "
              f"{len(parts['val'])} val, {len(parts['test'])} test")

    print("\nNOTE: if several photos come from the same plant, keep them in the "
          "same split manually to avoid inflated accuracy.")

if __name__ == "__main__":
    main()
