# Deep Learning NLP Text Classifier (PyTorch)

PyTorch SMS Spam vs. Ham neural network text classifier built on the UCI SMS Spam Collection (`5,574` messages).

## Architecture & Pipeline
1. **Leak-Free Vectorization:** Stratified 70/15/15 Train/Val/Test split (`3,901` / `836` / `837`) followed by `TfidfVectorizer(max_features=3000, ngram_range=(1, 2))` fit strictly on the training split.
2. **Neural Network (`SpamMLP`):** `Linear(3000 → 256)` + `BatchNorm1d` + `ReLU` + `Dropout(0.35)` → `Linear(256 → 64)` + `BatchNorm1d` + `ReLU` + `Dropout(0.25)` → `Linear(64 → 1)`.
3. **Training & Early Stopping:** `AdamW`, `BCEWithLogitsLoss`, and `EarlyStopping(patience=4)` restoring best Epoch `9` (`val_loss = 0.0627`, `val_acc = 0.9821`).
4. **Test Results (`837` messages):** `Accuracy = 0.9869`, `Precision = 0.9720`, `Recall = 0.9286`, `F1 = 0.9498`, `ROC-AUC = 0.9840`.

## Deliverables (`nlp_dl_classifier/`)
- [`nlp_text_classifier.ipynb`](nlp_dl_classifier/nlp_text_classifier.ipynb) — Executed Jupyter Notebook with convergence curves, test evaluation, and unseen inference outputs.
- [`train_nlp_classifier.py`](nlp_dl_classifier/train_nlp_classifier.py) — Standalone PyTorch training and inference script.
- [`spam_mlp.pt`](nlp_dl_classifier/spam_mlp.pt) & [`tfidf_vectorizer.joblib`](nlp_dl_classifier/tfidf_vectorizer.joblib) — Saved model weights and TF-IDF vectorizer.
- [`sample_inference_outputs.csv`](nlp_dl_classifier/sample_inference_outputs.csv) — Inference outputs and confidences on unseen messages.

## Visualizations
![Training & Validation Curves](nlp_dl_classifier/outputs/training_curves.png)
![Test Confusion Matrix](nlp_dl_classifier/outputs/test_confusion_matrix.png)

## How to Run
```bash
cd nlp_dl_classifier
pip install torch pandas numpy scikit-learn matplotlib joblib jupyter
python train_nlp_classifier.py
```
