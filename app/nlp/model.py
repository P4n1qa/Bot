"""Статистичні класифікатори намірів: лінійна модель і пошук найближчого прикладу."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .text import content_lemmas, normalize, tokenize


def build_vectorizer(features: str = "char") -> FeatureUnion:
    """Створює TF-IDF подання. Доступні частини: word, lemma, char (через «+»)."""
    parts = {
        "word": lambda: TfidfVectorizer(analyzer=tokenize, sublinear_tf=True),
        "lemma": lambda: TfidfVectorizer(
            tokenizer=content_lemmas, preprocessor=normalize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True
        ),
        "char": lambda: TfidfVectorizer(
            analyzer="char_wb", preprocessor=normalize, ngram_range=(2, 5), sublinear_tf=True
        ),
    }
    return FeatureUnion([(name, parts[name]()) for name in features.split("+")])


class LinearClassifier:
    """TF-IDF + багатокласова логістична регресія."""

    name = "tfidf_lr"

    def __init__(self, features: str = "char", alpha: float = 0.01) -> None:
        self.vectorizer = build_vectorizer(features)
        self.model = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000)

    def fit(self, texts: list[str], labels: list[str]) -> "LinearClassifier":
        self.model.fit(self.vectorizer.fit_transform(texts), labels)
        self.classes = list(self.model.classes_)
        return self

    def scores(self, text: str) -> dict[str, float]:
        probabilities = self.model.predict_proba(self.vectorizer.transform([text]))[0]
        return dict(zip(self.classes, map(float, probabilities)))


class NearestExampleClassifier:
    """Retrieval-based підхід: оцінка наміру — косинус до його найближчого прикладу."""

    name = "nearest"

    def __init__(self, features: str = "char") -> None:
        self.vectorizer = build_vectorizer(features)

    def fit(self, texts: list[str], labels: list[str]) -> "NearestExampleClassifier":
        self.matrix = self.vectorizer.fit_transform(texts)
        self.labels = np.array(labels)
        self.classes = sorted(set(labels))
        self._norms = np.sqrt(np.asarray(self.matrix.multiply(self.matrix).sum(axis=1)).ravel())
        return self

    def scores(self, text: str) -> dict[str, float]:
        query = self.vectorizer.transform([text])
        norm = np.sqrt(query.multiply(query).sum()) or 1.0
        cosine = (self.matrix @ query.T).toarray().ravel() / (self._norms * norm)
        return {c: float(cosine[self.labels == c].max()) for c in self.classes}
