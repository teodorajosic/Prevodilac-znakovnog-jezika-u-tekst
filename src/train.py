import argparse
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from tensorflow import keras

from config import FEATURES, LABELS_PATH, MODEL_PATH, MODELS_DIR, SEQUENCE_LENGTH
from dataset import load_dataset
from keypoints import normalize
from model import build_model


def fit(X_train, y_train, X_val, y_val, num_classes, epochs):
    model = build_model(SEQUENCE_LENGTH, FEATURES, num_classes)
    early = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10,
                                          restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=epochs, batch_size=32, callbacks=[early], verbose=2)
    return model, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--kfold", type=int, default=0, help="broj foldova (0 = bez unakrsne validacije)")
    ap.add_argument("--no-normalize", action="store_true")
    args = ap.parse_args()

    X, y, labels = load_dataset()
    normalized = not args.no_normalize
    if normalized:
        X = normalize(X)
    print(f"Ucitano {len(X)} snimaka, {len(labels)} slova, normalizacija: {normalized}")

    if args.kfold:
        skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=42)
        scores = []
        for i, (tr, te) in enumerate(skf.split(X, y), 1):
            model, _ = fit(X[tr], y[tr], X[te], y[te], len(labels), args.epochs)
            acc = model.evaluate(X[te], y[te], verbose=0)[1]
            print(f"Fold {i}: tacnost {acc:.4f}")
            scores.append(acc)
        print(f"Prosecna tacnost: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")
        return

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model, _ = fit(X_tr, y_tr, X_te, y_te, len(labels), args.epochs)
    acc = model.evaluate(X_te, y_te, verbose=0)[1]
    print(f"Tacnost na test skupu: {acc:.4f}")

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    LABELS_PATH.write_text(json.dumps({"labels": labels, "normalized": normalized},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Sacuvano: {MODEL_PATH}, {LABELS_PATH}")


if __name__ == "__main__":
    main()
