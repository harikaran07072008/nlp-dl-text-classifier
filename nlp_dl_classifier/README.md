# Deep Learning NLP Text Classifier (PyTorch)

PyTorch SMS Spam vs. Ham neural network text classifier built on the UCI SMS Spam Collection (`5,574` messages).

## Architecture & Pipeline
1. **Leak-Free Vectorization:** Stratified 70/15/15 Train/Val/Test split followed by `TfidfVectorizer(max_features=3000, ngram_range=(1, 2))` fit strictly on the training split.
2. **Neural Network (`SpamMLP`):** `Linear(3000 → 256)` + `BatchNorm1d` + `ReLU` + `Dropout(0.35)` → `Linear(256 → 64)` + `BatchNorm1d` + `ReLU` + `Dropout(0.25)` → `Linear(64 → 1)`.
3. **Training & Early Stopping:** `AdamW`, `BCEWithLogitsLoss`, and `EarlyStopping(patience=4)` restoring the best validation-loss weights.
4. **Evaluation & Inference:** Plots loss/accuracy convergence curves and tests unseen SMS messages with calibrated probabilities & confidences.

## Files
- `nlp_text_classifier.ipynb` — Executed Jupyter Notebook with convergence plots, test evaluation, and unseen inference outputs.
- `train_nlp_classifier.py` — Standalone PyTorch training, evaluation, and inference script.
- `sms_spam.csv` — UCI SMS Spam Collection (`5,574` rows).
- `spam_mlp.pt` & `tfidf_vectorizer.joblib` — Saved model weights and fitted TF-IDF vectorizer.
- `sample_inference_outputs.csv` — Inference results on unseen sample messages.
- `outputs/` — Saved `training_curves.png` and `test_confusion_matrix.png`.

## How to Run
```bash
pip install torch pandas numpy scikit-learn matplotlib joblib jupyter
python train_nlp_classifier.py
```
Or open the notebook:
```bash
jupyter notebook nlp_text_classifier.ipynb
```
