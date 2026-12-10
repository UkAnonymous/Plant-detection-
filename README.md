# Hibiscus & Marigold Plant Disease Detection

Upload a leaf photo -> the app names the disease and shows symptoms, organic control, chemical control and prevention.

**A trained model is already included** (`model_out/`), so you can run the app right away.

## 1. Run the app (Windows / Mac / Linux)
Use Python 3.9 - 3.12 (TensorFlow does not support newer versions yet).
```
python -m pip install -r requirements.txt
streamlit run app.py
```
Try the photos in `sample_images/`. Command line version: `python predict.py sample_images/marigold_pest_damage.jpg`

## 2. Retrain on the full datasets (recommended before your final demo)
The included model was trained on only 40 photos (5 per class). For a stronger model use the complete datasets:
- Marigold: "Rose and Marigold Leaf Disease Image Dataset", https://data.mendeley.com/datasets/p3g46cwz7r/1
- Hibiscus: "Hibiscus Leaf Diseases Classification Dataset", https://data.mendeley.com/datasets/k8pp8cbp8k/3

**In Google Colab (easiest):** open `train_in_colab.ipynb`, run the cells top to bottom, upload the three zips
(this project, marigold, hibiscus; no renaming needed), download `model_out.zip`, and replace the `model_out/` folder here.

**On your own PC:**
```
python prepare_data.py --marigold C:\path\to\marigold.zip --hibiscus C:\path\to\hibiscus.zip --out raw_data
python train.py --raw raw_data --out model_out
streamlit run app.py
```
Always give the **full path** to the zip files. `prepare_data.py` prints how many images each class got and which folders it skipped.

## 3. How it works (for your report)
1. Every photo is resized to 224x224 and augmented (random crop, flips, rotation, brightness/contrast/colour).
2. MobileNetV2 pre-trained on ImageNet (frozen) turns each image into 1280 features (transfer learning).
3. A softmax (logistic regression) classifier is trained on those features.
4. Accuracy is measured by k-fold cross-validation: the model is tested on photos it was not trained on.
   Results: `model_out/cv_report.txt`, `model_out/confusion_matrix.png`, `model_out/metrics.json`.
5. Predictions below the confidence threshold are shown as "not confident".

## 4. Limitations to state honestly
- The included model: 8 classes, 40 photos, 90% cross-validated accuracy. Neighbouring photos of the same leaf can make this number optimistic. Retrain on the full datasets and report that number.
- Only these classes are recognised: marigold healthy / Alternaria leaf blight / pest damage, and hibiscus healthy / mild edge damage / citrus spot / early mild spotting / fungal infected. Anything else (other plants, other diseases, powdery mildew, mealybugs) will be forced into one of them. The confidence threshold does not reliably catch such photos.
- Some hibiscus classes were photographed with different cameras/backgrounds, so the model may partly learn the photo style. More varied photos per class fix this.
- Dataset class names such as "Citruspot" are the dataset authors' labels; confirm their meaning with a plant pathologist.
- `solutions.json` gives general treatment advice and no pesticide doses. Add doses from a KVK / ICAR source if your project needs them.
- Check each dataset's licence and cite the authors.
"# Plant-detection-" 
