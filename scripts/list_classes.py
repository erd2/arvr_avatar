"""Печатает все классы Slovo из annotations.csv и слова прототипа.

Запуск:  python scripts/list_classes.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from avatar.config import ANNOTATIONS_CSV, CLASSES_TXT, PROTOTYPE_WORDS  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Список классов Slovo")
    parser.add_argument("--write", action="store_true",
                        help=f"сохранить список в {CLASSES_TXT}")
    args = parser.parse_args()

    with ANNOTATIONS_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    counts = Counter(row["text"] for row in rows)
    classes = [word for word in sorted(counts) if word != "no_event"]

    if args.write:
        CLASSES_TXT.write_text("\n".join(classes) + "\n", encoding="utf-8")
        print(f"Записано {len(classes)} слов в {CLASSES_TXT}")

    print(f"Всего классов: {len(classes)} (+ no_event: {counts.get('no_event', 0)} строк)")
    for index, word in enumerate(classes, 1):
        print(f"{index:4}. {word}  ({counts[word]})")

    print("\nСлова прототипа:")
    for key, label in PROTOTYPE_WORDS.items():
        print(f"  {key:10} -> {label!r}  ({counts[label]} примеров)")


if __name__ == "__main__":
    main()
