import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from config import DATA_DIR, FEATURES, HAND_SIZE, POSE_SIZE, SEQUENCE_LENGTH, letter_for


def split_frame(frame):
    pose = frame[:POSE_SIZE].reshape(33, 4)[:, :2]
    left = frame[POSE_SIZE:POSE_SIZE + HAND_SIZE].reshape(21, 3)[:, :2]
    right = frame[POSE_SIZE + HAND_SIZE:].reshape(21, 3)[:, :2]
    return pose, left, right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--letter")
    args = ap.parse_args()

    if args.file:
        path = Path(args.file)
    else:
        folder = DATA_DIR / (args.letter or random.choice([p.name for p in DATA_DIR.iterdir()]))
        path = random.choice(list(folder.glob("*.npy")))
    seq = np.load(path).reshape(SEQUENCE_LENGTH, FEATURES)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    sp = ax.scatter([], [], c="red", s=10, label="Telo")
    sl = ax.scatter([], [], c="blue", s=10, label="Leva ruka")
    sr = ax.scatter([], [], c="green", s=10, label="Desna ruka")
    ax.legend(loc="lower right")

    def update(i):
        pose, left, right = split_frame(seq[i])
        for scat, pts in ((sp, pose), (sl, left), (sr, right)):
            pts = pts[np.abs(pts).sum(1) > 0]
            scat.set_offsets(pts if len(pts) else np.empty((0, 2)))
        ax.set_title(f"{letter_for(path.parent.name)}  -  {path.name}  -  frejm {i + 1}/{SEQUENCE_LENGTH}")
        return sp, sl, sr

    _anim = FuncAnimation(fig, update, frames=SEQUENCE_LENGTH, interval=60, repeat=True)
    plt.show()


if __name__ == "__main__":
    main()
