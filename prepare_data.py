"""
Build raw_data/<class>/ folders from the downloaded datasets.

    python prepare_data.py --marigold Mairgold.zip --hibiscus hibiscus.zip --out raw_data

Each source may be a .zip or an unzipped folder (absolute or relative path).
Folders are mapped to class names by keywords in the folder name (rules below).
A summary is printed; if a folder says "NO RULE MATCHED", add a rule for it.
"""
import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# (keyword found in the folder path, class name) - first match wins
MARIGOLD_RULES = [
    ("alternaria", "marigold_alternaria_leaf_blight"),
    ("blight",     "marigold_alternaria_leaf_blight"),
    ("pest",       "marigold_pest_damage"),
    ("mite",       "marigold_pest_damage"),
    ("healthy",    "marigold_healthy"),
]
HIBISCUS_RULES = [
    ("edge",      "hibiscus_mild_edge_damage"),
    ("early",     "hibiscus_early_mild_spotting"),
    ("spotting",  "hibiscus_early_mild_spotting"),
    ("citrus",    "hibiscus_citrus_spot"),
    ("slid",      "hibiscus_slidely_disease"),
    ("fungal",    "hibiscus_fungal_infected"),
    ("senescent", "hibiscus_senescent"),
    ("wrinkl",    "hibiscus_wrinkled"),
    ("healthy",   "hibiscus_healthy"),
]


def norm(p):
    return re.sub(r"[^a-z0-9]+", "_", str(p).lower())


def resolve(src):
    src = Path(src).expanduser()
    if src.is_file() and src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="ds_"))
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        return tmp
    if src.is_dir():
        return src
    raise SystemExit(f"ERROR: '{src}' not found. Give the full path to the .zip or folder "
                     f"(current folder: {Path.cwd()}).")


def collect(src, rules, skip_words, out, counts):
    root = resolve(src)
    skipped = []
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in EXT]
        if not imgs:
            continue
        key = norm(d.relative_to(root))
        if any(w in key for w in skip_words):
            skipped.append((str(d.relative_to(root)), "skipped (other plant)"))
            continue
        cls = next((c for kw, c in rules if kw in key), None)
        if cls is None:
            skipped.append((str(d.relative_to(root)), "NO RULE MATCHED"))
            continue
        dest = out / cls
        dest.mkdir(parents=True, exist_ok=True)
        for f in imgs:
            name = f"{norm(d.name)}_{norm(f.stem)}{f.suffix.lower()}"
            shutil.copy2(f, dest / name)
        counts[cls] = counts.get(cls, 0) + len(imgs)
    return skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marigold", help="marigold dataset (.zip or folder)")
    ap.add_argument("--hibiscus", help="hibiscus dataset (.zip or folder)")
    ap.add_argument("--out", default="raw_data")
    a = ap.parse_args()
    if not (a.marigold or a.hibiscus):
        ap.error("give --marigold and/or --hibiscus")
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)          # start clean so old files never mix in
    out.mkdir(parents=True)
    counts, skipped = {}, []
    if a.marigold:
        skipped += collect(a.marigold, MARIGOLD_RULES, ["rose"], out, counts)
    if a.hibiscus:
        skipped += collect(a.hibiscus, HIBISCUS_RULES, [], out, counts)
    print("\nImages per class in", out.resolve())
    for c, n in sorted(counts.items()):
        print(f"  {c:40s} {n}")
    if skipped:
        print("\nFolders not used:")
        for name, why in skipped:
            print(f"  {name}  -> {why}")
    if not counts:
        raise SystemExit("ERROR: no images were collected. Check the paths above.")
    print("\nNext: python train.py --raw", out)


if __name__ == "__main__":
    main()
