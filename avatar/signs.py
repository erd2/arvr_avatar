"""Загрузка жестов из data/signs.json и покадровая интерполяция."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avatar.config import SIGNS_JSON

Hand = np.ndarray | None  # (21, 2) в нормализованных координатах


@dataclass
class Sign:
    label: str
    key: str
    attachment_id: str
    frames: list[dict[str, Hand]]
    fps: float = 25.0

    @property
    def duration(self) -> float:
        return max(len(self.frames) / self.fps, 0.4)

    def hands_at(self, t: float) -> dict[str, Hand]:
        """Линейная интерполяция точек обеих рук на момент t (секунды)."""
        if not self.frames:
            return {}
        pos = min(max(t, 0.0), self.duration) * self.fps
        i0 = min(int(pos), len(self.frames) - 1)
        i1 = min(i0 + 1, len(self.frames) - 1)
        alpha = pos - i0
        result: dict[str, Hand] = {}
        for hand in ("hand 1", "hand 2"):
            a = self.frames[i0].get(hand)
            b = self.frames[i1].get(hand)
            if a is None and b is None:
                continue
            if a is None:
                result[hand] = b
            elif b is None:
                result[hand] = a
            else:
                result[hand] = (1 - alpha) * a + alpha * b
        return result


def load_signs(path: Path = SIGNS_JSON) -> dict[str, Sign]:
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Сначала соберите подмножество: "
            "python scripts/build_signs.py"
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    signs: dict[str, Sign] = {}
    for item in raw["signs"]:
        frames = []
        for frame in item["frames"]:
            parsed: dict[str, Hand] = {}
            for hand, points in frame.items():
                parsed[hand] = (
                    np.asarray(points, dtype=np.float32) if points is not None else None
                )
            frames.append(parsed)
        signs[item["key"]] = Sign(
            label=item["label"],
            key=item["key"],
            attachment_id=item["attachment_id"],
            frames=frames,
            fps=float(item.get("fps", 25.0)),
        )
    return signs
