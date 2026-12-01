"""Приведение русского текста к начальной форме и поиск слова в словаре жестов."""

from __future__ import annotations

import re

import pymorphy3

from avatar.config import WORD_ALIASES

_morph = pymorphy3.MorphAnalyzer()
_TOKEN_RE = re.compile(r"[а-яё\-]+", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Нижний регистр, ё -> е, без знаков препинания."""
    return text.lower().replace("ё", "е").strip()


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize_text(text))


def lemma(word: str) -> str:
    return normalize_text(_morph.parse(word)[0].normal_form)


def lemmas(text: str) -> list[str]:
    """Начальные формы слов в порядке произнесения."""
    return [lemma(w) for w in tokenize(text)]


def lookup_key(word: str, dictionary: dict[str, object]) -> str | None:
    """Ищет слово в словаре жестов: лемма -> алиас -> точная форма."""
    base = lemma(word)
    candidates = [base, WORD_ALIASES.get(base, base), normalize_text(word)]
    for candidate in candidates:
        if candidate in dictionary:
            return candidate
    return None
