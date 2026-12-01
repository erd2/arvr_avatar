"""Общие пути и настройки прототипа."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

ANNOTATIONS_CSV = DATA_DIR / "annotations.csv"
LANDMARKS_JSON = DATA_DIR / "slovo_mediapipe.json"
SIGNS_JSON = DATA_DIR / "signs.json"
CLASSES_TXT = DATA_DIR / "classes.txt"
VOSK_MODEL_DIR = MODELS_DIR / "vosk-model-small-ru-0.22"

SAMPLE_RATE = 16_000
MIC_BLOCK = 4_000  # 0.25 с при 16 кГц

# Разговорные формы и синонимы, которых нет в списке классов Slovo.
# Слева — лемма произнесённого слова, справа — лемма класса из датасета.
WORD_ALIASES = {
    "мама": "мать",
    "мамочка": "мать",
    "папа": "отец",
    "папочка": "отец",
    "кушать": "есть",
    "покушать": "есть",
    "съем": "есть",
    "поесть": "есть",
    "приветик": "привет",
    # pymorphy3 иногда даёт неожиданную начальную форму
    "деньга": "деньги",
    "больший": "большой",
    "утром": "утро",
    "поспать": "спать",
    "попить": "пить",
    "выпить": "пить",
}
