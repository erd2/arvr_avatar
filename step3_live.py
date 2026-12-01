"""Шаг 3: речь с микрофона -> леммы -> жесты РЖЯ в окне OpenCV.

Запуск:  python step3_live.py
Whisper: python step3_live.py --whisper   (нужен pip install faster-whisper)

q / Esc — выход.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import deque

import cv2

from avatar.morph import build_lookup, lookup_key, normalize_text, tokenize
from avatar.render import compose
from avatar.signs import Sign, load_signs
from avatar.speech import SpeechError, VoskRecognizer, WhisperRecognizer

NOT_FOUND_SECONDS = 1.8
PAUSE_AFTER_SIGN = 0.2


def vosk_producer(out: queue.Queue[str], device: str | None = None) -> None:
    try:
        recognizer = VoskRecognizer(device=device)
        for kind, text in recognizer.events():
            if kind == "final":
                out.put(text)
    except SpeechError as exc:
        out.put(f"__error__{exc}")
    except Exception as exc:  # noqa: BLE001
        out.put(f"__error__{exc}")


def whisper_producer(out: queue.Queue[str], device: str | None = None) -> None:
    try:
        recognizer = WhisperRecognizer(device=device)
    except SpeechError as exc:
        out.put(f"__error__{exc}")
        return
    print("Whisper готов. Говорите фразу, затем пауза.")
    while True:
        audio = recognizer.record_phrase()
        text = recognizer.transcribe(audio)
        if text:
            out.put(text)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Живой прототип РЖЯ-аватара")
    parser.add_argument("--whisper", action="store_true", help="использовать Whisper")
    parser.add_argument("--device", help="индекс или часть имени устройства записи")
    args = parser.parse_args()

    try:
        signs = load_signs()
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}")
        return

    lookup = build_lookup(signs)
    print(f"Жестов в словаре: {len(signs)}. Список: python step2_show_sign.py --list")

    phrases: queue.Queue[str] = queue.Queue()
    target = whisper_producer if args.whisper else vosk_producer
    threading.Thread(target=target, args=(phrases, args.device), daemon=True).start()

    pending: deque[str] = deque()
    current: Sign | None = None
    current_word = ""
    not_found_until = 0.0
    t0 = 0.0
    transcript = ""
    status = "Говорите в микрофон…"

    def start_next_word() -> bool:
        nonlocal current, current_word, t0, not_found_until, status
        while pending:
            word = pending.popleft()
            key = word if word in signs else lookup_key(word, lookup)
            if key is None:
                current, current_word = None, word
                not_found_until = time.perf_counter() + NOT_FOUND_SECONDS
                status = f"слово не найдено: «{word}»"
                print(f"[нет] {word}")
                return True
            current = signs[key]
            current_word = word
            t0 = time.perf_counter()
            status = f"жест: {current.label}"
            print(f"[жест] {word} -> {current.label}")
            return True
        return False

    while True:
        now = time.perf_counter()

        while True:
            try:
                phrase = phrases.get_nowait()
            except queue.Empty:
                break
            if phrase.startswith("__error__"):
                print(f"\nОшибка распознавания: {phrase.removeprefix('__error__')}")
                print("Проверьте микрофон и модель Vosk (README, шаг 1).")
                cv2.destroyAllWindows()
                return
            transcript = phrase
            # Сначала пробуем фразу целиком: в Slovo есть классы из двух слов.
            norm = normalize_text(phrase)
            if norm in lookup:
                pending.append(lookup[norm])
            else:
                pending.extend(tokenize(phrase))

        playing = current is not None and (now - t0) < current.duration + PAUSE_AFTER_SIGN
        waiting_not_found = current is None and now < not_found_until

        if not playing and not waiting_not_found:
            current = None
            if not start_next_word():
                status = "Говорите в микрофон…"

        if current is not None:
            t = min(max(now - t0, 0.0), current.duration)
            hands = current.hands_at(t)
            frame = compose(hands, current.label, status, transcript)
        else:
            frame = compose(None, "РЖЯ-аватар", status, transcript)

        cv2.imshow("RZYA avatar", frame)
        if cv2.waitKey(30) & 0xFF in (27, ord("q")):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
