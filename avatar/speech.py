"""Распознавание русской речи: Vosk (офлайн, по умолчанию) или Whisper (опция)."""

from __future__ import annotations

import json
import queue
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import sounddevice as sd

from avatar.config import SAMPLE_RATE, VOSK_MODEL_DIR


class SpeechError(RuntimeError):
    pass


def input_devices() -> list[tuple[int, str, str]]:
    """Устройства записи: (индекс, имя, host API)."""
    hostapis = sd.query_hostapis()
    return [
        (index, device["name"], hostapis[device["hostapi"]]["name"])
        for index, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0
    ]


def describe_input_devices() -> str:
    devices = input_devices()
    if not devices:
        return "Устройств записи не найдено. Подключите микрофон и проверьте Windows."
    return "\n".join(
        f"{index:3}  {name}  [{hostapi}]" for index, name, hostapi in devices
    )


def resolve_device(spec: str | int | None) -> int | None:
    """Принимает индекс или часть имени устройства ('WO Mic', 'микрофон')."""
    if spec is None or spec == "":
        return None
    devices = input_devices()
    if isinstance(spec, int) or str(spec).strip().isdigit():
        index = int(spec)
        if any(item[0] == index for item in devices):
            return index
        raise SpeechError(
            f"Нет устройства записи с индексом {index}.\n{describe_input_devices()}"
        )

    query = str(spec).lower()
    matches = [item for item in devices if query in item[1].lower()]
    if not matches:
        raise SpeechError(
            f"Не найдено устройство записи по запросу «{spec}».\n"
            f"{describe_input_devices()}"
        )
    for item in matches:  # WASAPI обычно надёжнее MME/DirectSound
        if "WASAPI" in item[2]:
            return item[0]
    return matches[0][0]


class _LinearResampler:
    """Потоковый пересчёт частоты (например, 48 кГц -> 16 кГц) для Vosk."""

    def __init__(self, source_rate: int, target_rate: int = SAMPLE_RATE):
        self.ratio = source_rate / target_rate
        self.pos = 0.0
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, block: np.ndarray) -> np.ndarray:
        self.buf = np.concatenate([self.buf, block.astype(np.float32)])
        if len(self.buf) < 2:
            return np.zeros(0, dtype=np.int16)
        count = int(np.floor((len(self.buf) - 1 - self.pos) / self.ratio)) + 1
        if count <= 0:
            return np.zeros(0, dtype=np.int16)
        positions = self.pos + np.arange(count) * self.ratio
        out = np.interp(positions, np.arange(len(self.buf)), self.buf)
        self.pos += count * self.ratio
        keep = max(int(np.floor(self.pos)) - 1, 0)
        self.buf = self.buf[keep:]
        self.pos -= keep
        return np.clip(out, -32768, 32767).astype(np.int16)


class VoskRecognizer:
    """Потоковое распознавание с микрофона. Отдаёт события partial/final."""

    def __init__(
        self,
        model_dir: Path = VOSK_MODEL_DIR,
        device: str | int | None = None,
    ):
        if not model_dir.exists():
            raise SpeechError(
                f"Нет модели Vosk: {model_dir}\n"
                "Скачайте vosk-model-small-ru-0.22 и распакуйте в models/ "
                "(см. README, раздел «Данные»)."
            )
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        self._model = Model(str(model_dir))
        self._rec = KaldiRecognizer(self._model, SAMPLE_RATE)
        self._queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self._stream: sd.RawInputStream | None = None
        self._device = resolve_device(device)
        self._rate = SAMPLE_RATE
        self._resampler: _LinearResampler | None = None

        if self._device is not None:
            try:
                sd.check_input_settings(
                    device=self._device,
                    channels=1,
                    dtype="int16",
                    samplerate=SAMPLE_RATE,
                )
            except Exception:
                try:
                    info = sd.query_devices(self._device, "input")
                    self._rate = int(info["default_samplerate"])
                except Exception:
                    self._rate = SAMPLE_RATE
                if self._rate != SAMPLE_RATE:
                    self._resampler = _LinearResampler(self._rate)

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            print(f"[микрофон] {status}", file=sys.stderr)
        if self._resampler is None:
            data = bytes(indata)
        else:
            samples = np.frombuffer(bytes(indata), dtype=np.int16)
            data = self._resampler.process(samples).tobytes()
        if self._rec.AcceptWaveform(data):
            text = json.loads(self._rec.Result()).get("text", "").strip()
            if text:
                self._queue.put(("final", text))
        else:
            partial = json.loads(self._rec.PartialResult()).get("partial", "").strip()
            if partial:
                self._queue.put(("partial", partial))

    def events(self) -> Iterator[tuple[str, str]]:
        """Бесконечный генератор событий ("partial" | "final", текст)."""
        try:
            self._stream = sd.RawInputStream(
                samplerate=self._rate,
                blocksize=int(0.25 * self._rate),
                dtype="int16",
                channels=1,
                device=self._device,
                callback=self._callback,
            )
        except Exception as exc:  # PortAudioError и подобное
            raise SpeechError(f"Не удалось открыть микрофон: {exc}") from exc
        self._stream.start()
        try:
            while True:
                yield self._queue.get()
        finally:
            self.stop()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class WhisperRecognizer:
    """Офлайн-Whisper по фразам: пишет звук до паузы и транскрибирует.

    Требует отдельной установки: pip install faster-whisper
    """

    def __init__(self, model_size: str = "small", device: str | int | None = None):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SpeechError(
                "Whisper не установлен. Выполните: pip install faster-whisper"
            ) from exc
        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self._device = resolve_device(device)
        self._rate = SAMPLE_RATE
        if self._device is not None:
            try:
                sd.check_input_settings(
                    device=self._device, channels=1, dtype="float32",
                    samplerate=SAMPLE_RATE,
                )
            except Exception:
                try:
                    info = sd.query_devices(self._device, "input")
                    self._rate = int(info["default_samplerate"])
                except Exception:
                    self._rate = SAMPLE_RATE

    def record_phrase(self, max_seconds: float = 12.0, silence: float = 0.8) -> np.ndarray:
        """Пишет с микрофона, пока не наступит пауза. Возвращает float32 16 кГц."""
        block = int(0.1 * self._rate)
        threshold = 0.012
        buf: list[np.ndarray] = []
        silent_blocks = 0
        started = False
        limit = int(max_seconds * self._rate / block)
        with sd.InputStream(
            samplerate=self._rate,
            blocksize=block,
            dtype="float32",
            channels=1,
            device=self._device,
        ) as stream:
            for _ in range(limit):
                data, _ = stream.read(block)
                mono = data[:, 0]
                loud = float(np.sqrt(np.mean(mono**2)))
                if loud > threshold:
                    started = True
                    silent_blocks = 0
                elif started:
                    silent_blocks += 1
                if started:
                    buf.append(mono.copy())
                if started and silent_blocks >= int(silence * self._rate / block):
                    break
        if not buf:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(buf).astype(np.float32)
        if self._rate != SAMPLE_RATE:
            count = int(audio.size * SAMPLE_RATE / self._rate)
            audio = np.interp(
                np.linspace(0, audio.size - 1, count),
                np.arange(audio.size),
                audio,
            ).astype(np.float32)
        return audio

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        segments, _ = self._model.transcribe(audio, language="ru", vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments).strip()


def run_in_thread(target, *args, **kwargs) -> threading.Thread:
    thread = threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True)
    thread.start()
    return thread
