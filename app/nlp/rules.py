"""Класифікатор намірів на ключових словах (rule-based підхід)."""
from __future__ import annotations

import re

from .text import normalize

# Основа слова -> вага. Основи шукаються від початку слова в нормалізованому тексті.
KEYWORDS: dict[str, dict[str, float]] = {
    "schedule": {"розклад": 3, "пар": 2, "занят": 2, "лекці": 1.5, "аудитор": 1, "дзвінк": 2, "практичн": 1},
    "news": {"новин": 3, "поді": 2, "анонс": 3, "оголошен": 2, "вебінар": 2, "захід": 1.5, "заход": 1.5},
    "contacts": {"контакт": 3, "телефон": 3, "пошт": 2.5, "email": 3, "адрес": 2, "кабінет": 2, "завідувач": 2,
                 "викладач": 1, "деканат": 1.5},
    "documents": {"документ": 3, "положенн": 3, "зразок": 3, "зразк": 3, "довідк": 2.5, "заяв": 2.5, "бланк": 3,
                  "методичк": 3, "шаблон": 3, "правил": 1.5, "оформ": 1.5},
    "consultation": {"консультаці": 4, "запис": 2, "зустріч": 1.5, "зустріт": 1.5},
    "session": {"сесі": 3, "екзамен": 3, "іспит": 3, "залік": 3, "канікул": 3, "перескла": 2.5, "заборгован": 2.5},
    "admission": {"вступ": 3, "абітурієнт": 3, "магістратур": 2, "спеціальн": 2, "аспірантур": 2.5, "приймальн": 3,
                  "бакалавр": 1.5},
    "greeting": {"привіт": 3, "вітаю": 3, "добрий": 2, "доброго": 2, "добридень": 3, "хай": 1, "start": 3},
    "thanks": {"дякую": 3, "спасибі": 3, "бувай": 3, "до побачення": 3, "вдячн": 2.5},
    "help": {"допомо": 2.5, "вмієш": 3, "можеш": 1, "команд": 2, "функці": 2, "help": 3, "інструкці": 1.5},
}


class RuleClassifier:
    """Нормує суму ваг знайдених основ; без збігів повертає нульові оцінки."""

    name = "rules"

    def __init__(self) -> None:
        self.classes = sorted(KEYWORDS)
        self._patterns = {
            intent: [(re.compile(rf"(?<![\w']){re.escape(stem)}"), weight) for stem, weight in stems.items()]
            for intent, stems in KEYWORDS.items()
        }

    def scores(self, text: str) -> dict[str, float]:
        text = normalize(text)
        raw = {i: sum(w for p, w in ps if p.search(text)) for i, ps in self._patterns.items()}
        total = sum(raw.values())
        return {i: (v / total if total else 0.0) for i, v in raw.items()}
