"""Вилучення сутностей: день, навчальна група, викладач."""
from __future__ import annotations

import re
from datetime import date, timedelta

from rapidfuzz import fuzz

from .text import lemma, normalize, tokenize

WEEKDAYS = ["понеділок", "вівторок", "середа", "четвер", "п'ятниця", "субота", "неділя"]
_SHORT_DAYS = {"пн": 0, "вт": 1, "ср": 2, "чт": 3, "пт": 4, "сб": 5, "нд": 6}
_RELATIVE = {"сьогодні": 0, "завтра": 1, "післязавтра": 2}
_DATE = re.compile(r"\b(\d{1,2})[./](\d{1,2})(?:[./](\d{4}))?\b")
_GROUP = re.compile(r"(?<![а-яєіїґ])([а-щьюяєіїґ]{2,4})[\s-]?(\d{2})[\s-](\d)(?!\d)")


def extract_day(text: str, today: date) -> date | None:
    """Повертає конкретну дату; назва дня тижня означає найближчий такий день."""
    text = normalize(text)
    if match := _DATE.search(text):
        day, month, year = int(match[1]), int(match[2]), int(match[3] or today.year)
        try:
            return date(year, month, day)
        except ValueError:
            return None
    for token in tokenize(text):
        if token in _RELATIVE:
            return today + timedelta(days=_RELATIVE[token])
        index = _SHORT_DAYS.get(token)
        if index is None and len(token) > 3:
            index = next((i for i, d in enumerate(WEEKDAYS) if fuzz.ratio(lemma(token), d) >= 86), None)
        if index is not None:
            return today + timedelta(days=(index - today.weekday()) % 7)
    return None


def extract_week(text: str) -> bool:
    return any(lemma(t) in {"тиждень", "тижневий"} for t in tokenize(text))


def extract_group(text: str, known: list[str]) -> str | None:
    match = _GROUP.search(normalize(text))
    if not match:
        return None
    code = f"{match[1]}-{match[2]}-{match[3]}"
    return next((g for g in known if normalize(g) == code), code.upper())


def _surname_similarity(token: str, surname: str) -> float:
    """Схожість зі словом у будь-якому відмінку: порівнюються і форма, і спільна основа."""
    surname = normalize(surname)
    stem = surname[: max(4, len(surname) - 2)]
    if len(token) >= 4 and token.startswith(stem):
        return 100.0
    return fuzz.ratio(token, surname)


def extract_teachers(text: str, teachers: list[dict], cutoff: float = 80.0) -> list[dict]:
    """Нечіткий пошук викладача за прізвищем; ім'я уточнює вибір серед однофамільців."""
    tokens = [t for t in tokenize(text) if len(t) >= 4]
    scored = []
    for teacher in teachers:
        surname, first, *_ = teacher["name"].split()
        best = max((_surname_similarity(t, surname) for t in tokens), default=0.0)
        if best >= cutoff:
            has_first = any(fuzz.ratio(t, normalize(first)) >= 75 for t in tokens)
            scored.append((best, has_first, teacher))
    if not scored:
        return []
    top = max(s for s, _, _ in scored)
    candidates = [(f, t) for s, f, t in scored if s >= top - 3]
    if any(f for f, _ in candidates):
        candidates = [(f, t) for f, t in candidates if f]
    return [t for _, t in candidates]
