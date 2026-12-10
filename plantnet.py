"""
Shared helpers used by train.py, predict.py and app.py.

Model design (transfer learning):
    image -> resize 224x224 -> MobileNetV2 (ImageNet weights, frozen, 1280 features)
          -> softmax classifier ("head") trained on the plant photos.
The trained head is stored as plain numpy arrays (model_out/head.npz), so it
loads on any TensorFlow / Keras version.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

IMG = 224
ROOT = Path(__file__).resolve().parent
LOCAL_WEIGHTS = ROOT / "weights" / "mobilenet_v2_no_top_224.h5"
MODEL_DIR = ROOT / "model_out"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------- images
def load_image(src, max_side=768):
    """Open a path or file-like object as an RGB PIL image (handles RGBA, EXIF rotation)."""
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    return img


def to_array(img):
    """PIL image -> float32 array (224, 224, 3) with raw 0-255 values."""
    return np.asarray(img.resize((IMG, IMG), Image.BILINEAR), dtype="float32")


def augment(img, rng):
    """Random crop, flips, rotation and colour changes (used only for training)."""
    w, h = img.size
    cw = int(w * rng.uniform(0.7, 1.0))
    ch = int(h * rng.uniform(0.7, 1.0))
    x0 = int(rng.integers(0, w - cw + 1))
    y0 = int(rng.integers(0, h - ch + 1))
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if rng.random() < 0.5:
        img = ImageOps.flip(img)
    img = img.rotate(float(rng.uniform(-30, 30)), resample=Image.BILINEAR,
                     fillcolor=(128, 128, 128))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.2))
    return img


# ------------------------------------------------------- feature extractor
def get_extractor():
    """MobileNetV2 without its top layer; outputs a 1280-number vector per image."""
    import tensorflow as tf  # imported here so that other helpers work without TF
    weights = str(LOCAL_WEIGHTS) if LOCAL_WEIGHTS.is_file() else "imagenet"
    return tf.keras.applications.MobileNetV2(
        input_shape=(IMG, IMG, 3), include_top=False, weights=weights, pooling="avg")


def extract(model, arrays, batch_size=32):
    """List of (224,224,3) 0-255 arrays -> (N, 1280) features."""
    out = []
    for i in range(0, len(arrays), batch_size):
        x = np.stack(arrays[i:i + batch_size]).astype("float32") / 127.5 - 1.0
        out.append(model.predict(x, verbose=0))
    return np.concatenate(out) if out else np.zeros((0, 1280), "float32")


# --------------------------------------------------------------- the head
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def load_head(model_dir=MODEL_DIR):
    model_dir = Path(model_dir)
    head = np.load(model_dir / "head.npz")
    names = json.loads((model_dir / "class_names.json").read_text(encoding="utf-8"))
    meta_path = model_dir / "metrics.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return head["W"], head["b"], names, meta


def predict_probs(extractor, W, b, img):
    """Class probabilities for one PIL image (average of the image and its mirror)."""
    feats = extract(extractor, [to_array(img), to_array(ImageOps.mirror(img))])
    return softmax(feats @ W + b).mean(axis=0)
