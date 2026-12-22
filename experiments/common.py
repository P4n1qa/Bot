"""Спільні функції експериментів: набори даних, порівнювані моделі, метрики."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import SVC

from app.config import ROOT
from app.data import load_intents, load_lines
from app.nlp.hybrid import UNKNOWN, HybridClassifier
from app.nlp.model import LinearClassifier, NearestExampleClassifier, build_vectorizer
from app.nlp.rules import RuleClassifier

DATA = ROOT / "data"
RESULTS = ROOT / "experiments" / "results"
SEED = 42
FOLDS = 5


class Rules(RuleClassifier):
    def fit(self, texts, labels):
        return self


class _SklearnIntentModel(LinearClassifier):
    """Замінює логістичну регресію іншою моделлю scikit-learn за тих самих ознак."""

    def __init__(self, model, features="char"):
        self.vectorizer, self.model = build_vectorizer(features), model


class NaiveBayes(_SklearnIntentModel):
    def __init__(self):
        super().__init__(ComplementNB(alpha=0.3))


class LinearSvm(_SklearnIntentModel):
    """SVM; відступи one-vs-rest перетворюються на частки функцією softmax."""

    def __init__(self):
        super().__init__(SVC(kernel="linear", C=1.0, class_weight="balanced", decision_function_shape="ovr"))

    def scores(self, text):
        margins = self.model.decision_function(self.vectorizer.transform([text]))[0]
        exp = np.exp(margins - margins.max())
        return dict(zip(self.classes, map(float, exp / exp.sum())))


MODELS = {
    "Правила": Rules,
    "Найближчий приклад": NearestExampleClassifier,
    "Naive Bayes": NaiveBayes,
    "SVM": LinearSvm,
    "Логістична регресія": LinearClassifier,
    "Гібрид": HybridClassifier,
}


def train_data():
    return load_intents(DATA / "intents_train.txt")


def oos_validation() -> list[str]:
    return load_lines(DATA / "oos_validation.txt")


def oos_train() -> list[str]:
    return load_lines(DATA / "oos_train.txt")


def test_rows() -> list[dict]:
    with (DATA / "queries_test.tsv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE))


def score_matrix(model, texts, classes) -> np.ndarray:
    return np.array([[s.get(c, 0.0) for c in classes] for s in map(model.scores, texts)])


def cross_validated_scores(factory, texts, labels, extra, outside_train=()):
    """Оцінки навчальних реплік поза їхнім блоком та оцінки валідаційних OOS-реплік кожної з моделей.

    outside_train додається до навчальної частини кожного блоку як клас unknown.
    """
    classes = sorted(set(labels) | ({UNKNOWN} if outside_train else set()))
    texts, labels = np.array(texts, dtype=object), np.array(labels)
    inside = np.zeros((len(texts), len(classes)))
    outside = []
    for fit, held in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(texts, labels):
        model = factory().fit([*texts[fit], *outside_train], [*labels[fit], *[UNKNOWN] * len(outside_train)])
        inside[held] = score_matrix(model, texts[held], classes)
        outside.append(score_matrix(model, extra, classes))
    return classes, inside, outside


def predict(scores: np.ndarray, classes: list[str], threshold: float) -> np.ndarray:
    best = np.array(classes, dtype=object)[scores.argmax(axis=1)]
    best[scores.max(axis=1) < threshold] = UNKNOWN
    return best


def quality(truth, predicted) -> dict[str, float]:
    truth, predicted = np.array(truth, dtype=object), np.array(predicted, dtype=object)
    inside = truth != UNKNOWN
    known, rejected = float((truth == predicted)[inside].mean()), float((predicted == UNKNOWN)[~inside].mean())
    return {
        "accuracy": float((truth == predicted).mean()),
        "in_scope_accuracy": known,
        "oos_recall": rejected,
        "balanced": (known + rejected) / 2,
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
    }


def tune_threshold(classes, inside, labels, outside) -> tuple[float, dict]:
    """Поріг, що максимізує середнє точності відомих намірів і повноти відмов."""
    truth = [*labels, *[UNKNOWN] * len(outside[0])]
    labels = np.array(labels, dtype=object)
    best_value, best_threshold = -1.0, 0.0
    for threshold in np.round(np.arange(0.02, 0.96, 0.01), 2):
        known = (predict(inside, classes, threshold) == labels).mean()
        rejected = np.mean([(predict(o, classes, threshold) == UNKNOWN).mean() for o in outside])
        if (known + rejected) / 2 > best_value + 1e-9:
            best_value, best_threshold = (known + rejected) / 2, float(threshold)
    inside_predicted = predict(inside, classes, best_threshold)
    folds = [quality(truth, [*inside_predicted, *predict(o, classes, best_threshold)]) for o in outside]
    return best_threshold, {k: float(np.mean([f[k] for f in folds])) for k in folds[0]}


def ensure_results() -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS
