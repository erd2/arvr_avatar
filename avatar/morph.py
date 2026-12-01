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


def lemma_phrase(text: str) -> str:
    """Начальные формы всех слов, через пробел (для классов из двух слов)."""
    return " ".join(lemma(w) for w in tokenize(text))


def build_lookup(signs: dict[str, object]) -> dict[str, str]:
    """Индекс «вариант написания -> ключ жеста» для всего словаря.

    Для каждого класса индексируются само название, его лемма (или леммы всех
    слов для многословных классов), а также алиасы из config.WORD_ALIASES.
    """
    index: dict[str, str] = {}
    for key, sign in signs.items():
        label = getattr(sign, "label", key)
        norm = normalize_text(label)
        variants = {norm, normalize_text(key)}
        variants.add(lemma_phrase(norm) if " " in norm else lemma(norm))
        for variant in variants:
            if variant:
                index.setdefault(variant, key)

    for alias, target in WORD_ALIASES.items():
        for candidate in (normalize_text(target), lemma(target)):
            if candidate in index:
                index.setdefault(alias, index[candidate])
                break
    return index


def lookup_key(word: str, lookup: dict[str, str]) -> str | None:
    """Ищет слово в индексе: лемма -> алиас -> точная форма."""
    base = lemma(word)
    for candidate in (base, WORD_ALIASES.get(base, base), normalize_text(word)):
        if candidate in lookup:
            return lookup[candidate]
    return None
