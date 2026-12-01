"""Скачивает slovo_mediapipe.json (1.2 ГБ) параллельными Range-запросами.

Одним потоком сервер отдаёт ~0.3 МБ/с, поэтому файл качается кусками.
Загрузка возобновляемая: готовые куски сохраняются в data/chunks/,
недокачанный кусок продолжается с места обрыва.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/slovo/slovo_mediapipe.json"
OUT = Path("data/slovo_mediapipe.json")
CHUNK_DIR = Path("data/chunks")
WORKERS = 32
CHUNK_SIZE = 16 * 1024 * 1024


def download_chunk(index: int, start: int, end: int) -> None:
    path = CHUNK_DIR / f"{index:04d}.part"
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return
    for attempt in range(1, 8):
        have = path.stat().st_size if path.exists() else 0
        if have > expected:
            path.unlink()
            have = 0
        if have == expected:
            return
        headers = {"Range": f"bytes={start + have}-{end}"}
        try:
            with requests.get(URL, headers=headers, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with open(path, "ab") as f:
                    for block in r.iter_content(1024 * 1024):
                        f.write(block)
        except (requests.RequestException, OSError) as exc:
            print(f"\nкусок {index}: попытка {attempt} оборвалась ({exc.__class__.__name__})",
                  file=sys.stderr)
            time.sleep(min(2 * attempt, 10))
    if not path.exists() or path.stat().st_size != expected:
        raise RuntimeError(f"кусок {index}: не удалось скачать {expected} байт")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    head = requests.head(URL, timeout=60)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    ranges = [
        (i, s, min(s + CHUNK_SIZE, total) - 1)
        for i, s in enumerate(range(0, total, CHUNK_SIZE))
    ]
    print(f"Размер: {total / 1e9:.2f} ГБ, кусков: {len(ranges)}, потоков: {WORKERS}")

    def part_size(r: tuple[int, int, int]) -> int:
        path = CHUNK_DIR / f"{r[0]:04d}.part"
        return path.stat().st_size if path.exists() else 0

    pending = list(ranges)
    while pending:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(lambda r: download_chunk(*r), pending))
        pending = [r for r in ranges if part_size(r) != r[2] - r[1] + 1]
        done = len(ranges) - len(pending)
        print(f"\nготово кусков: {done}/{len(ranges)}")

    tmp_out = OUT.with_suffix(".tmp")
    with open(tmp_out, "wb") as out:
        for index, _, _ in ranges:
            with open(CHUNK_DIR / f"{index:04d}.part", "rb") as part:
                while block := part.read(8 * 1024 * 1024):
                    out.write(block)
    if tmp_out.stat().st_size != total:
        sys.exit(f"Итоговый размер не совпал: {tmp_out.stat().st_size} != {total}")
    tmp_out.replace(OUT)
    print(f"Готово: {OUT} ({OUT.stat().st_size / 1e9:.2f} ГБ)")


if __name__ == "__main__":
    main()
