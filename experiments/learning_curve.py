"""Залежність якості гібридного класифікатора від обсягу навчальних даних (перехресна перевірка)."""
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split

from app.nlp.hybrid import HybridClassifier
from experiments.common import (FOLDS, RESULTS, SEED, UNKNOWN, oos_train, oos_validation, predict, score_matrix,
                                train_data)

FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]


def one_fold(texts, labels, fit, held, fraction, threshold, repeat):
    if fraction < 1:
        fit, _ = train_test_split(fit, train_size=fraction, stratify=labels[fit], random_state=SEED + repeat)
    outside = oos_train()
    model = HybridClassifier().fit([*texts[fit], *outside], [*labels[fit], *[UNKNOWN] * len(outside)])
    known = predict(score_matrix(model, texts[held], model.classes), model.classes, threshold) == labels[held]
    rejected = predict(score_matrix(model, oos_validation(), model.classes), model.classes, threshold) == UNKNOWN
    return len(fit), known.mean(), rejected.mean()


def main():
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    texts, labels = (np.array(x, dtype=object) for x in train_data())
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(texts, labels.astype(str)))
    threshold = selection["selected"]["threshold"]
    jobs = [(f, i) for f in FRACTIONS for i in range(FOLDS)]
    rows = Parallel(n_jobs=-1)(delayed(one_fold)(texts, labels, *folds[i], f, threshold, i) for f, i in jobs)
    curve = []
    for fraction in FRACTIONS:
        part = np.array([r for (f, _), r in zip(jobs, rows) if f == fraction], dtype=float)
        curve.append({"fraction": fraction, "examples": round(part[:, 0].mean()),
                      "in_scope_accuracy": part[:, 1].mean(), "std": part[:, 1].std(ddof=1),
                      "oos_recall": part[:, 2].mean()})
        print({k: round(float(v), 3) for k, v in curve[-1].items()})
    (RESULTS / "learning_curve.json").write_text(json.dumps(curve, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
