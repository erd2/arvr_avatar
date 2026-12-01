"""Шаг 1: микрофон -> русский текст в консоли.

Запуск:  python step1_mic.py
Телефон/виртуальный микрофон:  python step1_mic.py --device "WO Mic"
Список устройств:  python step1_mic.py --list
Остановка: Ctrl+C.
"""

from __future__ import annotations

import argparse
import sys

from avatar.speech import (
    SpeechError,
    VoskRecognizer,
    describe_input_devices,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Микрофон -> текст (Vosk)")
    parser.add_argument("--device", help="индекс или часть имени устройства записи")
    parser.add_argument("--list", action="store_true", help="показать устройства записи")
    args = parser.parse_args()

    if args.list:
        print(describe_input_devices())
        return

    print("Загружаю модель Vosk…")
    try:
        recognizer = VoskRecognizer(device=args.device)
    except SpeechError as exc:
        print(f"Ошибка: {exc}")
        return

    print("Говорите в микрофон (Ctrl+C — выход).\n")
    try:
        for kind, text in recognizer.events():
            if kind == "partial":
                print(f"\r… {text:<80}", end="", flush=True)
            else:
                print("\r" + " " * 84 + "\r", end="")
                print(f"РАСПОЗНАНО: {text}")
    except SpeechError as exc:
        print(f"\nОшибка: {exc}")
        print("Доступные устройства записи: python step1_mic.py --list")
        print("Проверьте, что микрофон подключён и разрешён в параметрах Windows.")
    except KeyboardInterrupt:
        print("\nВыход.")


if __name__ == "__main__":
    main()
