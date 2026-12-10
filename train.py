"""
Train the plant disease classifier.

    python train.py --raw raw_data --out model_out

raw_data/ must contain one folder per class (made by prepare_data.py), e.g.
    raw_data/marigold_healthy/*.jpg
    raw_data/hibiscus_fungal_infected/*.png

What it does
  1. Reads every image, makes augmented copies (crops, flips, rotations, colour changes).
  2. Extracts MobileNetV2 features (ImageNet weights, frozen).
  3. Cross-validation: trains on part of the images, tests on photos it has never
     seen (the honest accuracy), and writes a report + confusion matrix.
  4. Trains the final classifier on ALL images and saves it to model_out/.

Works for tiny datasets (a few photos per class) and for large ones.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

import plantnet as pn


def scan(raw):
    raw = Path(raw)
    if not raw.is_dir():
        sys.exit(f"ERROR: folder '{raw}' not found. Run prepare_data.py first "
                 "(or create raw_data/<class_name>/ folders with images).")
    names, paths, labels = [], [], []
    for d in sorted(p for p in raw.iterdir() if p.is_dir()):
        files = sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in pn.EXT)
        if not files:
            continue
        names.append(d.name)
        for f in files:
            paths.append(f)
            labels.append(len(names) - 1)
    return names, paths, np.array(labels)


def build_features(extractor, paths, labels, target_per_class, max_aug, seed):
    """Return clean/mirror features per image and a list of augmented features per image."""
    rng = np.random.default_rng(seed)
    n = len(paths)
    counts = np.bincount(labels)
    n_aug = [min(max_aug, max(0, math.ceil(target_per_class / counts[l]) - 1)) for l in labels]
    clean = np.zeros((n, 1280), "float32")
    mirror = np.zeros((n, 1280), "float32")
    aug = [None] * n
    buf, tags = [], []   # pending arrays and (image index, kind)

    def flush():
        if not buf:
            return
        f = pn.extract(extractor, buf)
        tmp = {}
        for feat, (i, kind) in zip(f, tags):
            if kind == 0:
                clean[i] = feat
            elif kind == 1:
                mirror[i] = feat
            else:
                tmp.setdefault(i, []).append(feat)
        for i, lst in tmp.items():
            aug[i] = (aug[i] or []) + lst
        buf.clear(); tags.clear()

    t0 = time.time()
    for i, p in enumerate(paths):
        try:
            img = pn.load_image(p)
        except Exception as e:  # unreadable / corrupt file
            sys.exit(f"ERROR: cannot read image {p}: {e}")
        buf.append(pn.to_array(img)); tags.append((i, 0))
        buf.append(pn.to_array(ImageOps.mirror(img))); tags.append((i, 1))
        for _ in range(n_aug[i]):
            buf.append(pn.to_array(pn.augment(img, rng))); tags.append((i, 2))
        if len(buf) >= 128:
            flush()
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(f"  features: {i + 1}/{n} images  ({time.time() - t0:.0f}s)", flush=True)
    flush()
    aug = [np.array(a, "float32") if a else np.zeros((0, 1280), "float32") for a in aug]
    return clean, mirror, aug


def training_set(idx, clean, mirror, aug, labels):
    X = [clean[idx], mirror[idx]] + [aug[i] for i in idx]
    y = [labels[idx], labels[idx]] + [np.full(len(aug[i]), labels[i]) for i in idx]
    return np.concatenate(X), np.concatenate(y)


def fit(X, y, C):
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(X, y)
    return clf


def probs_of(clf, n_classes, f_clean, f_mirror):
    p = (clf.predict_proba(f_clean) + clf.predict_proba(f_mirror)) / 2
    full = np.zeros((len(f_clean), n_classes))
    full[:, clf.classes_] = p
    return full


def export_head(clf, n_classes):
    W = np.zeros((1280, n_classes), "float32")
    b = np.zeros(n_classes, "float32")
    if len(clf.classes_) == 2 and clf.coef_.shape[0] == 1:   # binary case: 1 weight vector
        W[:, clf.classes_[1]] = clf.coef_[0]
        b[clf.classes_[1]] = clf.intercept_[0]
    else:
        W[:, clf.classes_] = clf.coef_.T
        b[clf.classes_] = clf.intercept_
    return W, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw_data")
    ap.add_argument("--out", default="model_out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-aug", type=int, default=40, help="max augmented copies per image")
    ap.add_argument("--target-per-class", type=int, default=300,
                    help="aim for about this many training samples per class")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    names, paths, labels = scan(a.raw)
    counts = np.bincount(labels, minlength=len(names)) if len(names) else []
    if len(names) < 2:
        sys.exit("ERROR: need at least 2 class folders with images in " + a.raw)
    print("Classes and image counts:")
    for nme, c in zip(names, counts):
        print(f"  {nme:40s} {c}")
    if counts.min() < 2:
        sys.exit("ERROR: every class needs at least 2 images (more is much better).")

    print("\nLoading MobileNetV2 ...")
    extractor = pn.get_extractor()
    print("Extracting features (with augmentation) ...")
    clean, mirror, aug = build_features(extractor, paths, labels,
                                        a.target_per_class, a.max_aug, a.seed)

    # ---- cross-validation on unseen photos (honest accuracy) ----
    k = max(2, min(a.folds, int(counts.min())))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=a.seed)
    folds = list(skf.split(np.zeros(len(labels)), labels))
    results = {}
    for C in (0.1, 1.0, 10.0):
        oof = np.zeros((len(labels), len(names)))
        for tr, te in folds:
            X, y = training_set(tr, clean, mirror, aug, labels)
            clf = fit(X, y, C)
            oof[te] = probs_of(clf, len(names), clean[te], mirror[te])
        acc = float((oof.argmax(1) == labels).mean())
        results[C] = (acc, oof)
        print(f"  {k}-fold cross-validation, C={C:<5}: accuracy {acc:.3f}")
    best_C = max(results, key=lambda c: results[c][0])
    cv_acc, oof = results[best_C]
    pred = oof.argmax(1)
    conf = oof.max(1)

    report = classification_report(labels, pred, labels=list(range(len(names))),
                                   target_names=names, digits=3, zero_division=0)
    print(f"\nCross-validated accuracy (unseen photos): {cv_acc:.3f}  (C={best_C})\n")
    print(report)

    # confidence threshold: below it the app says "not confident" instead of guessing
    threshold = 0.5
    print("Confidence on unseen photos (cross-validation):")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        m = conf >= t
        acc_t = float((pred[m] == labels[m]).mean()) if m.any() else float("nan")
        print(f"  confidence >= {t:.1f}: {m.mean():5.1%} of photos accepted, {acc_t:5.1%} of them correct")
    m = conf >= threshold
    acc_at_thr = float((pred[m] == labels[m]).mean()) if m.any() else 0.0
    print(f"Confidence threshold stored for the app: {threshold}")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "cv_report.txt").write_text(
        f"{k}-fold cross-validated accuracy: {cv_acc:.3f}\n\n{report}", encoding="utf-8")
    cm = confusion_matrix(labels, pred, labels=list(range(len(names))))
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.9), max(5, len(names) * 0.8)))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right"); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix ({k}-fold CV, accuracy {cv_acc:.1%})")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---- final model on all images ----
    print("\nTraining the final classifier on all images ...")
    X, y = training_set(np.arange(len(labels)), clean, mirror, aug, labels)
    clf = fit(X, y, best_C)
    W, b = export_head(clf, len(names))
    train_acc = float((probs_of(clf, len(names), clean, mirror).argmax(1) == labels).mean())
    np.savez(out / "head.npz", W=W, b=b)
    (out / "class_names.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
    import tensorflow as tf
    (out / "metrics.json").write_text(json.dumps({
        "cv_accuracy": round(cv_acc, 4), "cv_folds": k, "C": best_C,
        "train_accuracy_on_seen_images": round(train_acc, 4),
        "images_per_class": {n: int(c) for n, c in zip(names, counts)},
        "total_images": int(len(labels)), "threshold": threshold,
        "accepted_at_threshold": round(float(m.mean()), 4),
        "accuracy_when_accepted": round(acc_at_thr, 4),
        "tensorflow": tf.__version__,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved model + reports to: {out.resolve()}")
    print(f"HONEST accuracy to report (cross-validation): {cv_acc:.1%}")


if __name__ == "__main__":
    main()
