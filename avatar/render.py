"""Отрисовка скелета двух рук на фоне силуэта тела + русский текст (OpenCV)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from avatar.signs import Hand

WIDTH, HEIGHT = 960, 640
HEADER_H = 88
STAGE_CENTER = (WIDTH // 2, 350)
STAGE_RADIUS = 238
PIXELS_PER_UNIT = 150
BACKGROUND = (24, 26, 32)
FRAME_LINE = (44, 48, 58)
COLORS = {1: (96, 205, 255), 2: (255, 160, 90)}  # BGR: голубой, оранжевый
INK = (16, 18, 23)  # тёмная обводка костей: разделяет наложившиеся пальцы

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

# Толщина сегмента в пикселях: (у основания, у кончика) — фаланги сужаются,
# но остаются тонкими: между линиями пальцев должен читаться просвет.
BONE_WIDTH = {
    (0, 1): (11, 9), (1, 2): (9, 8), (2, 3): (8, 6), (3, 4): (6, 4),
    (0, 5): (12, 10), (5, 6): (9, 8), (6, 7): (8, 7), (7, 8): (7, 5),
    (5, 9): (12, 10), (9, 10): (9, 8), (10, 11): (8, 7), (11, 12): (7, 5),
    (9, 13): (12, 10), (13, 14): (8, 7), (14, 15): (7, 6), (15, 16): (6, 4),
    (13, 17): (11, 9), (17, 18): (7, 6), (18, 19): (6, 5), (19, 20): (5, 4),
    (0, 17): (11, 10),
}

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


def _mix(a: Sequence[float], b: Sequence[float], t: float) -> tuple[int, int, int]:
    """Смешивает два цвета BGR: t=0 -> a, t=1 -> b."""
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def _to_pixels(points: np.ndarray) -> np.ndarray:
    px = STAGE_CENTER[0] + points[:, 0] * PIXELS_PER_UNIT
    py = STAGE_CENTER[1] + points[:, 1] * PIXELS_PER_UNIT
    return np.stack([px, py], axis=1).astype(np.float32)


def _depths(points: np.ndarray) -> np.ndarray | None:
    """Нормированная глубина 0 (ближе к камере) … 1 (дальше), если есть z."""
    if points.ndim != 2 or points.shape[1] < 3:
        return None
    z = points[:, 2].astype(np.float32)
    span = float(z.max() - z.min())
    if span < 1e-6:
        return None
    return (z - z.min()) / span


def _capsule(canvas: np.ndarray, a: np.ndarray, b: np.ndarray,
             w0: float, w1: float, color: tuple[int, int, int]) -> None:
    """Сегмент с круглыми концами: сужается от w0 к w1."""
    d = b - a
    length = float(np.hypot(d[0], d[1]))
    if length < 0.5:
        cv2.circle(canvas, (int(round(a[0])), int(round(a[1]))),
                   max(1, int(round(max(w0, w1) / 2))), color, -1, cv2.LINE_AA)
        return
    n = np.array([-d[1], d[0]], dtype=np.float32) / length
    quad = np.array([
        a + n * w0 / 2, b + n * w1 / 2,
        b - n * w1 / 2, a - n * w0 / 2,
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [quad], color, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(a[0])), int(round(a[1]))),
               max(1, int(round(w0 / 2))), color, -1, cv2.LINE_AA)
    cv2.circle(canvas, (int(round(b[0])), int(round(b[1]))),
               max(1, int(round(w1 / 2))), color, -1, cv2.LINE_AA)


def draw_hand(canvas: np.ndarray, points: Hand,
              color: tuple[int, int, int]) -> None:
    """Кисть: тонкие сужающиеся фаланги и мелкие точки суставов."""
    if points is None:
        return

    pts = _to_pixels(points)
    depth = _depths(points)

    def local_depth(indices: Sequence[int]) -> float:
        if depth is None:
            return 0.0
        return float(depth[list(indices)].mean())

    # Дальние от камеры сегменты рисуем первыми, ближние — поверх.
    order = sorted(
        HAND_CONNECTIONS,
        key=lambda bone: local_depth(bone),
        reverse=True,
    )
    for bone in order:
        a, b = int(bone[0]), int(bone[1])
        w0, w1 = BONE_WIDTH[bone]
        k = 1.0 - 0.22 * local_depth(bone)  # глубина: дальше -> чуть тоньше/темнее
        shade = _mix(BACKGROUND, color, 1.0 - 0.3 * local_depth(bone))
        _capsule(canvas, pts[a], pts[b], w0 + 2 * k, w1 + 2 * k, INK)
        _capsule(canvas, pts[a], pts[b], w0 * k, w1 * k, shade)

    joint_color = _mix(color, (235, 240, 245), 0.45)
    for index, (x, y) in enumerate(pts):
        d = float(depth[index]) if depth is not None else 0.0
        radius = max(2, int(round(2.6 * (1.0 - 0.2 * d))))
        cv2.circle(canvas, (int(round(x)), int(round(y))), radius,
                   joint_color, -1, cv2.LINE_AA)


def draw_body(canvas: np.ndarray) -> None:
    """Едва заметный контур головы и плеч — ориентир для жестов, без заливки."""
    cx, cy = STAGE_CENTER
    b = 132.0  # масштаб силуэта, чтобы бюст помещался в круг
    line = (50, 54, 64)

    cv2.ellipse(canvas, (int(cx), int(cy - 1.45 * b)),
                (int(0.30 * b), int(0.38 * b)), 0, 0, 360, line, 1, cv2.LINE_AA)

    shoulder = int(cy - 0.92 * b)
    neck_y = int(cy - 1.07 * b)
    neck = int(0.13 * b)
    sl = (int(cx - 0.70 * b), shoulder)
    sr = (int(cx + 0.70 * b), shoulder)
    cv2.line(canvas, (int(cx - neck), neck_y), sl, line, 1, cv2.LINE_AA)
    cv2.line(canvas, (int(cx + neck), neck_y), sr, line, 1, cv2.LINE_AA)

    for side in (-1, 1):
        cv2.polylines(canvas, [np.array([
            (int(cx + side * 0.70 * b), shoulder),
            (int(cx + side * 0.88 * b), int(cy + 0.15 * b)),
            (int(cx + side * 1.00 * b), int(cy + 1.45 * b)),
        ], dtype=np.int32)], False, line, 1, cv2.LINE_AA)

    cv2.line(canvas, (int(cx - 1.00 * b), int(cy + 1.45 * b)),
             (int(cx + 1.00 * b), int(cy + 1.45 * b)), line, 1, cv2.LINE_AA)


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
    """Русский текст рисуем через Pillow: cv2.putText не умеет кириллицу.

    Заголовок и подпись живут в шапке над зоной рук, поэтому не наезжают на
    суставы ни при каком жесте.
    """
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)

    title = word if word else "РЖЯ-аватар"
    title_font = _font(32)
    bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((WIDTH - (bbox[2] - bbox[0])) / 2, 14), title, font=title_font,
              fill=(240, 240, 240))

    if status:
        status_font = _font(19)
        box = draw.textbbox((0, 0), status, font=status_font)
        draw.text(((WIDTH - (box[2] - box[0])) / 2, 54), status, font=status_font,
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
    cv2.rectangle(canvas, (0, 0), (WIDTH, HEADER_H), (18, 20, 25), -1)
    cv2.line(canvas, (0, HEADER_H), (WIDTH, HEADER_H), FRAME_LINE, 1, cv2.LINE_AA)

    draw_body(canvas)
    cv2.circle(canvas, STAGE_CENTER, STAGE_RADIUS, FRAME_LINE, 1, cv2.LINE_AA)

    if hands:
        for hand, points in hands.items():
            draw_hand(canvas, points, COLORS[1 if hand == "hand 1" else 2])
    return draw_text(canvas, word, status, transcript)
