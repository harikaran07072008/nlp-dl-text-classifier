"""PyTorch NLP Spam Text Classifier with TF-IDF, BatchNorm, Dropout, and Early Stopping."""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sms_spam.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


class EarlyStopping:
    """Stop training when validation loss stops improving and restore best weights."""

    def __init__(self, patience: int = 4, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None
        self.best_epoch = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.counter += 1
        return self.counter >= self.patience


class SpamMLP(nn.Module):
    """Multi-layer neural network with BatchNorm and Dropout for TF-IDF text classification."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_texts(texts: list[str], vectorizer: TfidfVectorizer, model: nn.Module) -> pd.DataFrame:
    """Run inference on unseen raw text strings and return label + confidence."""
    model.eval()
    X_vec = vectorizer.transform(texts).toarray().astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(X_vec))
        probs = torch.sigmoid(logits).numpy()

    rows = []
    for text, p_spam in zip(texts, probs):
        label = "SPAM" if p_spam >= 0.5 else "HAM"
        confidence = p_spam if label == "SPAM" else (1.0 - p_spam)
        rows.append(
            {
                "Text": text,
                "Predicted": label,
                "Spam_Prob": round(float(p_spam), 4),
                "Confidence": f"{confidence * 100:.2f}%",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    set_seed(42)
    plt.style.use("ggplot")
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH).dropna(subset=["label", "text"])
    y = (df["label"] == "spam").astype(int).to_numpy()
    texts = df["text"].astype(str).tolist()

    # Split 70% train / 15% val / 15% test before TF-IDF fitting
    X_train_txt, X_temp_txt, y_train, y_temp = train_test_split(
        texts, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val_txt, X_test_txt, y_val, y_test = train_test_split(
        X_temp_txt, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    print(f"Splits -> Train: {len(X_train_txt)} | Val: {len(X_val_txt)} | Test: {len(X_test_txt)}")

    # TF-IDF Tokenization & Vectorization fit on training split only
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
    X_train = vectorizer.fit_transform(X_train_txt).toarray().astype(np.float32)
    X_val = vectorizer.transform(X_val_txt).toarray().astype(np.float32)
    X_test = vectorizer.transform(X_test_txt).toarray().astype(np.float32)
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=64,
        shuffle=True,
        drop_last=True,
    )
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val.astype(np.float32))
    X_test_t = torch.from_numpy(X_test)

    model = SpamMLP(input_dim=X_train.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    early_stopper = EarlyStopping(patience=4, min_delta=1e-4)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, 26):
        model.train()
        batch_losses, batch_correct, batch_total = [], 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())
            preds = (torch.sigmoid(logits) >= 0.5).float()
            batch_correct += (preds == yb).sum().item()
            batch_total += len(yb)

        train_loss = float(np.mean(batch_losses))
        train_acc = batch_correct / batch_total

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            val_acc = (val_preds == y_val_t).float().mean().item()

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"| train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
        )

        if early_stopper.step(val_loss, model, epoch):
            print(f"Early stopping triggered at epoch {epoch}; restoring epoch {early_stopper.best_epoch}.")
            break

    if early_stopper.best_state is not None:
        model.load_state_dict(early_stopper.best_state)

    # Plot training & validation convergence curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(history["epoch"], history["val_loss"], marker="s", label="Val Loss")
    axes[0].axvline(early_stopper.best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({early_stopper.best_epoch})")
    axes[0].set_title("Loss Convergence")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_acc"], marker="o", label="Train Accuracy")
    axes[1].plot(history["epoch"], history["val_acc"], marker="s", label="Val Accuracy")
    axes[1].axvline(early_stopper.best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({early_stopper.best_epoch})")
    axes[1].set_title("Accuracy Convergence")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    # Evaluate on held-out Test split
    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(X_test_t)).numpy()
    test_preds = (test_probs >= 0.5).astype(int)

    print("\n=== Test Set Evaluation ===")
    print(
        f"Accuracy={accuracy_score(y_test, test_preds):.4f} | "
        f"Precision={precision_score(y_test, test_preds):.4f} | "
        f"Recall={recall_score(y_test, test_preds):.4f} | "
        f"F1={f1_score(y_test, test_preds):.4f} | "
        f"ROC-AUC={roc_auc_score(y_test, test_probs):.4f}"
    )
    print(classification_report(y_test, test_preds, target_names=["ham (0)", "spam (1)"]))

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_test, test_preds), display_labels=["ham", "spam"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Test Set Confusion Matrix (PyTorch SpamMLP)")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Save vectorizer & model weights
    joblib.dump(vectorizer, BASE_DIR / "tfidf_vectorizer.joblib")
    torch.save(model.state_dict(), BASE_DIR / "spam_mlp.pt")

    # Unseen sample inference
    unseen_samples = [
        "URGENT! You have won a FREE Rs. 50,000 cash prize! Click here now to claim your reward!",
        "Hey, are we still meeting at the library at 5 pm for the ML study session?",
        "Congratulations! Your mobile number was selected for a 100% free iPhone giveaway. Reply WIN.",
        "Can you send me the notes from today's lecture when you get home?",
        "Limited time offer: Zero-fee personal loan pre-approved today! Call 1800-XXX-XXXX immediately.",
        "Dinner is ready, pick up some milk on your way back please.",
    ]
    preds_df = predict_texts(unseen_samples, vectorizer, model)
    preds_df.to_csv(BASE_DIR / "sample_inference_outputs.csv", index=False)
    print("\n=== Unseen Sample Inference ===")
    print(preds_df.to_string(index=False))


if __name__ == "__main__":
    main()
