from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "serbian-sign-language"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.keras"
LABELS_PATH = MODELS_DIR / "labels.json"

SEQUENCE_LENGTH = 40
POSE_SIZE = 33 * 4
HAND_SIZE = 21 * 3
FEATURES = POSE_SIZE + 2 * HAND_SIZE


FOLDER_TO_LETTER = {
    "CC": "Č", "CH": "Ć", "DJ": "Đ", "DZ": "DŽ", "LJ": "LJ",
    "NJ": "NJ", "SH": "Š", "ZH": "Ž",
}


def letter_for(folder_name: str) -> str:
    return FOLDER_TO_LETTER.get(folder_name, folder_name)
