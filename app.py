"""
Upload-a-photo web app.   Run:  streamlit run app.py
"""
import json

import streamlit as st

import plantnet as pn

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿")


@st.cache_resource(show_spinner="Loading model ...")
def load():
    W, b, names, meta = pn.load_head()
    solutions = json.loads((pn.ROOT / "solutions.json").read_text(encoding="utf-8"))
    return pn.get_extractor(), W, b, names, meta, solutions


st.title("🌿 Plant Disease Detection")
st.caption("Hibiscus & Marigold  |  Upload a clear, close-up photo of a single leaf")

if not (pn.MODEL_DIR / "head.npz").is_file():
    st.error("Trained model not found in model_out/. Run:  python train.py")
    st.stop()

extractor, W, b, class_names, meta, solutions = load()
threshold = float(meta.get("threshold", 0.5))

file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png"])

if file is not None:
    try:
        img = pn.load_image(file)
    except Exception:
        st.error("Could not read this image. Please upload a JPG or PNG photo.")
        st.stop()
    st.image(img, caption="Uploaded image")

    with st.spinner("Analysing ..."):
        probs = pn.predict_probs(extractor, W, b, img)
    order = probs.argsort()[::-1]
    idx, conf = int(order[0]), float(probs[order[0]])

    if conf < threshold:
        st.warning(f"Not confident ({conf:.0%}). Please upload a clearer, well-lit "
                   "close-up of a single hibiscus or marigold leaf.")
    else:
        label = class_names[idx]
        info = solutions.get(label, {})
        st.success(f"{info.get('disease', label)}   ({conf:.0%} confidence)")
        st.markdown(f"**Symptoms:** {info.get('symptoms', '-')}")
        st.markdown(f"**Organic / cultural control:** {info.get('organic_control', '-')}")
        st.markdown(f"**Chemical control:** {info.get('chemical_control', '-')}")
        st.markdown(f"**Prevention:** {info.get('prevention', '-')}")
        st.info("Always follow the product label and consult your local KVK / "
                "agriculture officer before applying any pesticide.")

    with st.expander("Top predictions"):
        for i in order[:3]:
            st.write(f"{class_names[int(i)]}: {probs[i]:.1%}")

with st.sidebar:
    st.subheader("About this model")
    st.write("MobileNetV2 (ImageNet) features + a trained classifier.")
    if meta:
        st.write(f"Trained on {meta.get('total_images', '?')} photos, "
                 f"{len(class_names)} classes.")
        st.write(f"Cross-validated accuracy: **{meta.get('cv_accuracy', 0):.0%}**")
    st.caption("Only the classes below are recognised:")
    for n in class_names:
        st.caption("• " + n)
