"""Нормалізація, токенізація та лематизація українського тексту."""
from __future__ import annotations

import re
from functools import lru_cache

import pymorphy3

_APOSTROPHES = re.compile(r"[’`ʼ‘´]")
_TOKEN = re.compile(r"[а-щьюяєіїґa-z]+(?:'[а-щьюяєіїґ]+)*|\d+", re.IGNORECASE)
_RU_TO_UK = str.maketrans({"ы": "и", "э": "е", "ё": "е", "ъ": "'"})

# Службові слова, які не несуть інформації про намір. Питальні слова («коли», «де», «хто»)
# навмисно не вилучаються: вони допомагають розрізняти наміри.
STOP_WORDS = frozenset(
    "і й та а але чи або що це цей ця ці той та те у в на з із зі до від для по про за "
    "ж же б би то ну от ось як є бути мені мене я ми нам нас ви вам вас ти тобі".split()
)


@lru_cache(maxsize=1)
def _morph() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer(lang="uk")


def normalize(text: str) -> str:
    text = _APOSTROPHES.sub("'", text.lower()).translate(_RU_TO_UK)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


@lru_cache(maxsize=20_000)
def lemma(token: str) -> str:
    if token.isdigit() or token.isascii():
        return token
    return _morph().parse(token)[0].normal_form


def lemmatize(text: str) -> list[str]:
    return [lemma(t) for t in tokenize(text)]


def content_lemmas(text: str) -> list[str]:
    """Леми без стоп-слів; якщо після фільтрації нічого не лишилося, повертає всі леми."""
    tokens = tokenize(text)
    kept = [lemma(t) for t in tokens if t not in STOP_WORDS]
    return kept or [lemma(t) for t in tokens]
