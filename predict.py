"""
Command-line prediction.

    python predict.py path/to/leaf.jpg
"""
import json
import sys
from pathlib import Path

import plantnet as pn


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py path/to/leaf.jpg")
    if not (pn.MODEL_DIR / "head.npz").is_file():
        sys.exit("Trained model not found in model_out/. Run: python train.py")
    W, b, names, meta = pn.load_head()
    solutions = json.loads((pn.ROOT / "solutions.json").read_text(encoding="utf-8"))
    threshold = meta.get("threshold", 0.5)

    img = pn.load_image(sys.argv[1])
    probs = pn.predict_probs(pn.get_extractor(), W, b, img)
    order = probs.argsort()[::-1]
    idx, conf = int(order[0]), float(probs[order[0]])

    if conf < threshold:
        print(f"Not confident ({conf:.0%}). Upload a clearer, well-lit close-up of a single leaf.")
    else:
        label = names[idx]
        info = solutions.get(label, {})
        print(f"Prediction: {info.get('disease', label)}  ({conf:.0%} confidence)")
        for key in ("symptoms", "organic_control", "chemical_control", "prevention"):
            print(f"  {key.replace('_', ' ').title()}: {info.get(key, '-')}")
    print("\nTop 3:")
    for i in order[:3]:
        print(f"  {names[int(i)]}: {probs[i]:.1%}")


if __name__ == "__main__":
    main()
