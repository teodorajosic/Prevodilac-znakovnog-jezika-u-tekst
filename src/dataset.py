import numpy as np

from config import DATA_DIR, FEATURES, SEQUENCE_LENGTH


def load_dataset(data_dir=DATA_DIR):
    if not data_dir.exists():
        raise FileNotFoundError(f"Baza nije pronadjena: {data_dir}  (vidi README.md)")
    labels = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    X, y = [], []
    for idx, label in enumerate(labels):
        for f in sorted((data_dir / label).glob("*.npy")):
            data = np.load(f)
            if data.size != SEQUENCE_LENGTH * FEATURES:
                print(f"Preskacem {f.name}: ocekivano {SEQUENCE_LENGTH * FEATURES} brojeva, ima {data.size}")
                continue
            X.append(data.reshape(SEQUENCE_LENGTH, FEATURES))
            y.append(idx)
    return np.array(X, dtype=np.float32), np.array(y), labels


if __name__ == "__main__":
    X, y, labels = load_dataset()
    print("X:", X.shape, " y:", y.shape)
    for i, label in enumerate(labels):
        print(f"{label:>3}: {(y == i).sum()} snimaka")
