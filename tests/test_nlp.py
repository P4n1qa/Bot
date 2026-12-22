from datetime import date

import pytest

from app.nlp.entities import extract_day, extract_group, extract_teachers
from app.nlp.hybrid import UNKNOWN, decide
from app.nlp.text import content_lemmas, normalize

TODAY = date(2026, 12, 22)  # вівторок


def test_normalize_unifies_apostrophes_and_case():
    assert normalize("  П’ЯТНИЦЯ \n") == "п'ятниця"


def test_content_lemmas_keep_text_made_of_stop_words():
    assert content_lemmas("що це") != []


@pytest.mark.parametrize("text, expected", [
    ("пари сьогодні", date(2026, 12, 22)),
    ("а завтра?", date(2026, 12, 23)),
    ("у п'ятницю", date(2026, 12, 25)),
    ("в понеділок", date(2026, 12, 28)),
    ("на 24.12", date(2026, 12, 24)),
    ("на 31.02", None),
    ("розклад", None),
])
def test_extract_day(text, expected):
    assert extract_day(text, TODAY) == expected


@pytest.mark.parametrize("text", ["Кнм-26-1", "кнм 26-1", "розклад КНМ 26 1"])
def test_extract_group_spelling(text):
    assert extract_group(text, ["Кнм-26-1"]) == "Кнм-26-1"


def test_extract_group_unknown_and_absent():
    assert extract_group("група ІПЗ-22-3", ["Кнм-26-1"]) == "ІПЗ-22-3"
    assert extract_group("24.12", ["Кнм-26-1"]) is None


@pytest.mark.parametrize("text, ids", [
    ("пошта Сугоняк", {"79"}),
    ("пошта Левківського", {"65"}),
    ("марчук", {"63", "416"}),
    ("Марчук Галина", {"63"}),
    ("петросян арсен", {"419"}),
    ("яка погода", set()),
])
def test_extract_teachers(catalog, text, ids):
    assert {t["id"] for t in extract_teachers(text, catalog.teachers)} == ids


def test_decide_rejects_low_confidence_and_outside_class():
    assert decide({"a": 0.3, "b": 0.2}, 0.36).intent == UNKNOWN
    assert decide({"a": 0.4, "b": 0.1, UNKNOWN: 0.5}, 0.36).intent == UNKNOWN


def test_decide_marks_close_scores_as_ambiguous():
    assert decide({"a": 0.45, "b": 0.42}, 0.36, 0.08).status == "ambiguous"
    assert decide({"a": 0.6, "b": 0.2}, 0.36, 0.08).status == "accepted"
