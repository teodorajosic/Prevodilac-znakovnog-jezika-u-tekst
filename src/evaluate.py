import argparse
import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow import keras

from config import LABELS_PATH, MODEL_PATH, letter_for
from dataset import load_dataset
from keypoints import normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    X, y, labels = load_dataset()
    assert labels == meta["labels"], "Slova u bazi se ne poklapaju sa modelom"
    if meta.get("normalized", True):
        X = normalize(X)
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = keras.models.load_model(MODEL_PATH)
    pred = model.predict(X_te, verbose=0).argmax(1)
    names = [letter_for(l) for l in labels]
    print(classification_report(y_te, pred, target_names=names, digits=3))

    cm = confusion_matrix(y_te, pred)
    np.fill_diagonal(cm, 0)
    print("Najcesce zamene (pravo -> predvidjeno):")
    for i, j in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:8], cm.shape)):
        if cm[i, j]:
            print(f"  {names[i]} -> {names[j]}: {cm[i, j]}")

    if args.plot:
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=names,
                                                xticks_rotation=90, colorbar=False)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
