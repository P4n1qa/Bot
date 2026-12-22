"""Пошук у базі знань: BM25, TF-IDF та їх об'єднання."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .nlp.text import content_lemmas, normalize


def article_text(article: dict) -> str:
    """Заголовок і ключові слова повторюються, щоб мати більшу вагу за тіло статті."""
    head = f"{article['title']} {' '.join(article.get('keywords', []))}"
    return f"{head} {head} {article['text']}"


class Bm25Index:
    def __init__(self, articles: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(content_lemmas(article_text(a))) for a in articles]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.average = self.lengths.mean()
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.docs))
        for term in set(content_lemmas(query)):
            if term in self.idf:
                tf = np.array([d[term] for d in self.docs], dtype=float)
                norm = self.k1 * (1 - self.b + self.b * self.lengths / self.average)
                result += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return result


class CharTfidfIndex:
    """Косинусна подібність за символьними n-грамами; стійка до друкарських помилок."""

    def __init__(self, articles: list[dict]) -> None:
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, preprocessor=normalize
        )
        self.matrix = self.vectorizer.fit_transform(article_text(a) for a in articles)

    def score(self, query: str) -> np.ndarray:
        return (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()


class KnowledgeIndex:
    """Гібридний пошук: зважена сума оцінок, нормованих на максимум."""

    def __init__(self, articles: list[dict], bm25_weight: float = 0.5) -> None:
        self.articles = articles
        self.bm25_weight = bm25_weight
        self.bm25 = Bm25Index(articles)
        self.char = CharTfidfIndex(articles)

    @staticmethod
    def _scaled(values: np.ndarray) -> np.ndarray:
        peak = values.max()
        return values / peak if peak > 0 else values

    def scores(self, query: str, method: str = "hybrid") -> np.ndarray:
        if method == "bm25":
            return self.bm25.score(query)
        if method == "tfidf":
            return self.char.score(query)
        w = self.bm25_weight
        return w * self._scaled(self.bm25.score(query)) + (1 - w) * self._scaled(self.char.score(query))

    def search(
        self, query: str, k: int = 3, category: str | None = None, method: str = "hybrid", min_similarity: float = 0.05
    ) -> list[dict]:
        """Повертає до k статей. min_similarity відсікає запити без спільної лексики з базою."""
        scores = self.scores(query, method)
        similarity = self.char.score(query)
        found = [
            i
            for i in np.argsort(-scores, kind="stable")
            if scores[i] > 0
            and similarity[i] >= min_similarity
            and (category is None or self.articles[i]["category"] == category)
        ]
        return [self.articles[i] for i in found[:k]]
