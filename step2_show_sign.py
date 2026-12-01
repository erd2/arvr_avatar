"""Шаг 2: показать один жест из Slovo скелетом двух рук в окне OpenCV.

Запуск:
    python step2_show_sign.py --list
    python step2_show_sign.py --word привет
    python step2_show_sign.py --word "Привет!" --no-loop

q / Esc — выход.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from avatar.config import SIGNS_JSON
from avatar.morph import build_lookup, lookup_key, normalize_text
from avatar.render import compose
from avatar.signs import Sign, load_signs


def find_sign(signs: dict[str, Sign], lookup: dict[str, str], query: str) -> Sign | None:
    key = lookup_key(query, lookup)
    if key:
        return signs[key]
    norm = normalize_text(query)
    for sign in signs.values():
        if normalize_text(sign.label) == norm:
            return sign
    return None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Показ одного жеста РЖЯ")
    parser.add_argument("--word", help="слово, например: привет")
    parser.add_argument("--list", action="store_true", help="показать доступные слова")
    parser.add_argument("--no-loop", action="store_true", help="проиграть один раз")
    args = parser.parse_args()

    try:
        signs = load_signs()
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}")
        print(f"Ожидается файл: {SIGNS_JSON}")
        return

    if args.list or not args.word:
        print("Доступные слова:", ", ".join(sorted(s.label for s in signs.values())))
        if not args.word:
            print("\nУкажите слово: python step2_show_sign.py --word привет")
            return
        return

    sign = find_sign(signs, build_lookup(signs), args.word)
    if sign is None:
        print(f"Слово «{args.word}» не найдено в подмножестве.")
        print("Доступные слова:", ", ".join(sorted(s.label for s in signs.values())))
        return

    print(f"Жест: {sign.label} ({sign.attachment_id}), "
          f"{len(sign.frames)} кадров, {sign.fps:.1f} fps. q — выход.")

    started = time.perf_counter()
    while True:
        elapsed = time.perf_counter() - started
        hold = 0.35
        if elapsed < hold:
            t = 0.0
        else:
            t = elapsed - hold
            if t > sign.duration:
                if args.no_loop:
                    frame = compose(sign.hands_at(sign.duration), sign.label)
                    cv2.imshow("RZYA avatar", frame)
                    cv2.waitKey(0)
                    break
                started = time.perf_counter()
                t = 0.0
        hands = sign.hands_at(t)
        frame = compose(hands, sign.label,
                        transcript=f"Источник: Slovo / {sign.attachment_id}")
        cv2.imshow("RZYA avatar", frame)
        if cv2.waitKey(33) & 0xFF in (27, ord("q")):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
