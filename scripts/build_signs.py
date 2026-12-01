"""Собирает подмножество жестов Slovo из большого JSON в data/signs.json.

Читает annotations.csv, берёт по одному примеру на слово из PROTOTYPE_WORDS,
потоково вытаскивает точки рук из slovo_mediapipe.json (файл целиком в память
не загружается), центрирует и масштабирует координаты.

Запуск:  python scripts/build_signs.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from avatar.config import (
    ANNOTATIONS_CSV,
    LANDMARKS_JSON,
    PROTOTYPE_WORDS,
    SIGNS_JSON,
)  # noqa: E402

HANDS = ("hand 1", "hand 2")
VIDEO_FPS = 30.0


def normalize_label(label: str) -> str:
    return re.sub(r"[^\wё\- ]", "", label.lower().replace("ё", "е")).strip()


def pick_examples() -> dict[str, dict[str, str]]:
    """По одному ролику на класс: предпочитаем train=True."""
    wanted = {normalize_label(label): (key, label) for key, label in PROTOTYPE_WORDS.items()}
    chosen: dict[str, dict[str, str]] = {}
    with ANNOTATIONS_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            label = row["text"]
            norm = normalize_label(label)
            if norm not in wanted:
                continue
            current = chosen.get(norm)
            if current is None or (row["train"] == "True" and current["train"] != "True"):
                chosen[norm] = row
    missing = set(wanted) - set(chosen)
    if missing:
        raise SystemExit(f"В annotations.csv нет классов: {sorted(missing)}")
    return chosen


def iter_entries(path: Path):
    """Потоково перебирает пары (ключ, значение) верхнего уровня JSON-объекта."""
    decoder = json.JSONDecoder()
    pos = 0
    buf = ""

    with path.open(encoding="utf-8") as f:
        def grow(min_extra: int = 1 << 20) -> bool:
            nonlocal buf
            chunk = f.read(max(min_extra, 1 << 20))
            if not chunk:
                return False
            buf += chunk
            return True

        # до первого '{'
        while True:
            buf += f.read(1 << 20)
            start = buf.find("{")
            if start != -1:
                pos = start + 1
                break
            if not buf:
                return

        def decode_here():
            nonlocal pos
            while True:
                try:
                    value, end = decoder.raw_decode(buf, pos)
                    pos = end
                    return value
                except json.JSONDecodeError:
                    if not grow():
                        raise

        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if pos >= len(buf):
                if not grow():
                    return
                continue
            if buf[pos] == "}":
                return
            key = decode_here()
            while pos < len(buf) and buf[pos] in " \t\r\n":
                pos += 1
            if pos >= len(buf):
                if not grow():
                    raise RuntimeError("неожиданный конец файла")
                continue
            if buf[pos] != ":":
                raise RuntimeError(f"ожидался ':' на позиции {pos}")
            pos += 1
            while pos < len(buf) and buf[pos] in " \t\r\n":
                pos += 1
            value = decode_here()
            yield key, value
            if pos > 4 * 1024 * 1024:
                buf = buf[pos:]
                pos = 0


def normalize_frames(raw_frames: list[dict], width: float, height: float) -> list[dict]:
    """Центрирует каждый кадр и масштабирует жест целиком.

    x в MediaPipe нормирован по ширине, y — по высоте, поэтому сначала
    приводим x к квадратным пикселям через width / height.
    """
    frames: list[dict[str, np.ndarray | None]] = []
    for frame in raw_frames:
        hands: dict[str, np.ndarray | None] = {}
        for hand in HANDS:
            pts = frame.get(hand)
            if not pts or len(pts) != 21:
                hands[hand] = None
                continue
            hands[hand] = np.array(
                [[p["x"] * width / height, p["y"]] for p in pts], dtype=float
            )
        frames.append(hands)

    radii: list[float] = []
    centered: list[dict[str, np.ndarray | None]] = []
    for hands in frames:
        visible = [p for p in hands.values() if p is not None]
        if not visible:
            centered.append({hand: None for hand in HANDS})
            continue
        center = np.concatenate(visible).mean(axis=0)
        out: dict[str, np.ndarray | None] = {}
        for hand, pts in hands.items():
            if pts is None:
                out[hand] = None
                continue
            shifted = pts - center
            out[hand] = shifted
            radii.append(float(np.sqrt((shifted**2).sum(axis=1).mean())))
        centered.append(out)

    scale = float(np.median(radii)) if radii else 1.0
    scale = max(scale, 1e-6)

    result = []
    for hands in centered:
        result.append({
            hand: (
                np.round(pts / scale, 4).tolist() if pts is not None else None
            )
            for hand, pts in hands.items()
        })
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not LANDMARKS_JSON.exists():
        raise SystemExit(
            f"Нет {LANDMARKS_JSON}. Скачайте: python scripts/download_landmarks.py"
        )

    examples = pick_examples()
    by_id = {row["attachment_id"]: (norm, row) for norm, row in examples.items()}
    print(f"Нужно записей: {len(by_id)}; в JSON есть все? перебираем {LANDMARKS_JSON.name}…")

    found: dict[str, dict] = {}
    for index, (attachment_id, raw_frames) in enumerate(iter_entries(LANDMARKS_JSON), 1):
        if index % 2000 == 0:
            print(f"  обработано записей: {index}, найдено: {len(found)}")
        if attachment_id not in by_id:
            continue
        norm, row = by_id[attachment_id]
        frames = normalize_frames(raw_frames, float(row["width"]), float(row["height"]))
        # length в CSV — это число кадров, а не секунды. Проверено на реальном
        # обрезанном ролике из slovo.zip: 63 кадра, 30 fps.
        fps = VIDEO_FPS
        found[attachment_id] = {
            "key": norm,
            "label": row["text"],
            "attachment_id": attachment_id,
            "fps": round(fps, 2),
            "frames": frames,
        }
        print(f"  + {row['text']}: {len(frames)} кадров, {fps:.1f} fps")
        if len(found) == len(by_id):
            break

    missing = set(by_id) - set(found)
    if missing:
        print(f"ВНИМАНИЕ: не найдены записи {sorted(missing)}")

    SIGNS_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "Slovo (SaluteDevices), slovo_mediapipe.json",
        "normalization": "центрирование по кадру, масштаб по медианному RMS-радиусу",
        "signs": [found[key] for key in sorted(found, key=lambda k: found[k]["label"])],
    }
    SIGNS_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(f"Готово: {SIGNS_JSON} ({SIGNS_JSON.stat().st_size / 1e6:.2f} МБ)")


if __name__ == "__main__":
    main()
