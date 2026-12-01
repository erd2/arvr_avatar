"""Читает оглавление удалённого ZIP по HTTP Range и печатает список файлов.

Нужен только для того, чтобы достать annotations.csv из slovo.zip (16 ГБ),
не скачивая видео. Требует пакет requests (уже в зависимостях).
"""

from __future__ import annotations

import argparse
import io
import struct
import zipfile

import requests

URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/slovo/slovo.zip"


class HTTPRangeFile(io.RawIOBase):
    """Read-only файл через HTTP Range-запросы."""

    def __init__(self, url: str):
        self.url = url
        self.session = requests.Session()
        r = self.session.head(url, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self._pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self.size + offset
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        if n == 0 or self._pos >= self.size:
            return b""
        end = min(self._pos + n, self.size) - 1
        r = self.session.get(
            self.url, headers={"Range": f"bytes={self._pos}-{end}"}, timeout=120
        )
        r.raise_for_status()
        data = r.content
        self._pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=URL)
    parser.add_argument("--download", help="имя файла внутри zip, который нужно сохранить")
    parser.add_argument("--out", default="data/annotations.csv")
    args = parser.parse_args()

    with HTTPRangeFile(args.url) as f:
        with zipfile.ZipFile(f) as zf:
            infos = zf.infolist()
            print(f"Файлов в архиве: {len(infos)}")
            for info in infos[:40]:
                print(f"{info.file_size:>12}  {info.filename}")
            if len(infos) > 40:
                print(f"... ещё {len(infos) - 40}")
            names = [i.filename for i in infos]
            print("\nCSV-файлы в архиве:")
            for name in names:
                if name.lower().endswith(".csv"):
                    print(" ", name)

            if args.download:
                with zf.open(args.download) as src, open(args.out, "wb") as dst:
                    dst.write(src.read())
                print(f"\nСохранено: {args.out}")


if __name__ == "__main__":
    main()
