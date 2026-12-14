import argparse
import json
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensorflow import keras

from config import LABELS_PATH, MODEL_PATH, SEQUENCE_LENGTH, letter_for
from keypoints import extract_keypoints, normalize

PREDICT_EVERY = 3
STABLE_PREDICTIONS = 4
NO_HAND_FOR_SPACE = 30
WINDOW = "Prevodilac znakovnog jezika"


def load_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_text(img, lines, font):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    y = 10
    for text, color in lines:
        d.text((12, y + 2), text, font=font, fill=(0, 0, 0))
        d.text((10, y), text, font=font, fill=color)
        y += font.size + 10
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.8, help="minimalna sigurnost modela")
    ap.add_argument("--model", default=str(MODEL_PATH))
    args = ap.parse_args()

    model = keras.models.load_model(args.model)
    meta = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    letters = [letter_for(l) for l in meta["labels"]]
    use_norm = meta.get("normalized", True)

    holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5,
                                              min_tracking_confidence=0.5)
    draw = mp.solutions.drawing_utils
    font = load_font(32)

    window = deque(maxlen=SEQUENCE_LENGTH)
    recent = deque(maxlen=STABLE_PREDICTIONS)
    text = ""
    no_hand = 0
    frame_i = 0
    current = ("", 0.0)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.camera} nije dostupna.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_i += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = holistic.process(rgb)

        draw.draw_landmarks(frame, res.pose_landmarks, mp.solutions.holistic.POSE_CONNECTIONS)
        draw.draw_landmarks(frame, res.left_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)
        draw.draw_landmarks(frame, res.right_hand_landmarks, mp.solutions.holistic.HAND_CONNECTIONS)

        hand_visible = res.left_hand_landmarks or res.right_hand_landmarks
        if hand_visible:
            no_hand = 0
            window.append(extract_keypoints(res))
        else:
            no_hand += 1
            if no_hand == 5:
                window.clear()
                recent.clear()
            if no_hand == NO_HAND_FOR_SPACE and text and not text.endswith(" "):
                text += " "

        if len(window) == SEQUENCE_LENGTH and frame_i % PREDICT_EVERY == 0:
            seq = np.array(window, dtype=np.float32)
            if use_norm:
                seq = normalize(seq)
            probs = model.predict(seq[None], verbose=0)[0]
            idx = int(np.argmax(probs))
            current = (letters[idx], float(probs[idx]))
            recent.append(idx if probs[idx] >= args.threshold else None)
            if len(recent) == STABLE_PREDICTIONS and len(set(recent)) == 1 and recent[0] is not None:
                text += letters[idx]
                window.clear()
                recent.clear()

        shown = cv2.flip(frame, 1)
        status = f"{current[0]} ({current[1]:.0%})" if current[0] else "..."
        if not hand_visible:
            status = "ruka nije u kadru"
        elif len(window) < SEQUENCE_LENGTH:
            status = f"snimam {len(window)}/{SEQUENCE_LENGTH}"
        shown = draw_text(shown, [(f"Tekst: {text}", (255, 255, 255)),
                                  (status, (255, 220, 0))], font)
        cv2.imshow(WINDOW, shown)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("c"):
            text = ""
        elif key == 8:
            text = text[:-1]
        elif key == ord(" "):
            text += " "

    cap.release()
    cv2.destroyAllWindows()
    holistic.close()
    print("Konacan tekst:", text)


if __name__ == "__main__":
    main()
