"""Отрисовка скелета двух рук и русского текста в окне OpenCV."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from avatar.signs import Hand

WIDTH, HEIGHT = 960, 640
ORIGIN = (WIDTH // 2, 290)
PIXELS_PER_UNIT = 185
BACKGROUND = (24, 26, 32)

COLORS = {1: (96, 205, 255), 2: (255, 160, 90)}  # BGR: голубой, оранжевый

# MediaPipe Hand Landmarks: 0 — запястье, далее большой, указательный,
# средний, безымянный и мизинец.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

_FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]


@lru_cache(maxsize=8)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _to_pixels(points: np.ndarray) -> np.ndarray:
    px = ORIGIN[0] + points[:, 0] * PIXELS_PER_UNIT
    py = ORIGIN[1] + points[:, 1] * PIXELS_PER_UNIT
    return np.stack([px, py], axis=1).astype(np.int32)


def draw_hand(canvas: np.ndarray, points: Hand, color: tuple[int, int, int]) -> None:
    if points is None:
        return
    pts = _to_pixels(points)
    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), color, 3, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(canvas, (int(x), int(y)), 5, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(x), int(y)), 7, color, 1, cv2.LINE_AA)


def _wrap(text: str, limit: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > limit:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines[-3:]


def draw_text(canvas: np.ndarray, word: str, status: str, transcript: str) -> np.ndarray:
    """Русский текст рисуем через Pillow: cv2.putText не умеет кириллицу."""
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)

    title = word if word else "РЖЯ-аватар"
    title_font = _font(34)
    bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((WIDTH - (bbox[2] - bbox[0])) / 2, 22), title, font=title_font,
              fill=(240, 240, 240))

    if status:
        status_font = _font(20)
        box = draw.textbbox((0, 0), status, font=status_font)
        draw.text(((WIDTH - (box[2] - box[0])) / 2, 68), status, font=status_font,
                  fill=(255, 190, 120))

    small = _font(17)
    lines = _wrap(transcript, 92) if transcript else []
    y = HEIGHT - 12 - len(lines) * 22
    for line in lines:
        draw.text((16, y), line, font=small, fill=(170, 176, 188))
        y += 22

    draw.text(
        (16, 20),
        "микрофон: говорите по-русски   •   q — выход",
        font=_font(14),
        fill=(100, 106, 120),
    )
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def compose(
    hands: dict[str, Hand] | None,
    word: str = "",
    status: str = "",
    transcript: str = "",
) -> np.ndarray:
    canvas = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
    cv2.circle(canvas, ORIGIN, 215, (38, 42, 50), 1, cv2.LINE_AA)
    if hands:
        for hand, points in hands.items():
            slot = 1 if hand == "hand 1" else 2
            draw_hand(canvas, points, COLORS[slot])
    return draw_text(canvas, word, status, transcript)
