"""Етап 1. Вибір ознак, моделі та параметрів лише на навчальних і валідаційних даних."""
import json
import time
from functools import partial

import numpy as np
from joblib import Parallel, delayed

from app.nlp.hybrid import HybridClassifier
from app.nlp.model import LinearClassifier
from experiments.common import (MODELS, UNKNOWN, Rules, cross_validated_scores, ensure_results, oos_train,
                                oos_validation, train_data, tune_threshold)

FEATURES = ["word", "lemma", "char", "word+char", "lemma+char"]
ALPHAS = [0.3, 0.1, 0.03, 0.01]
WEIGHTS = [round(0.1 * i, 1) for i in range(11)]


def summarize(cv, labels) -> dict:
    classes, inside, outside = cv
    threshold, metrics = tune_threshold(classes, inside, labels, outside)
    plain = float((np.array(classes)[inside.argmax(axis=1)] == np.array(labels)).mean())
    return {"threshold": threshold, "accuracy_without_rejection": plain, **metrics}


def blend(linear_cv, rules_cv, weight):
    """Оцінки гібрида з уже обчислених оцінок складових (блоки перевірки однакові)."""
    classes, inside, outside = linear_cv
    _, rules_inside, rules_outside = rules_cv
    mix = lambda a, b: (1 - weight) * a + weight * b
    return classes, mix(inside, rules_inside), [mix(a, b) for a, b in zip(outside, rules_outside)]


def main():
    texts, labels = train_data()
    extra, outside = oos_validation(), oos_train()
    cv = lambda factory, train_outside=outside: cross_validated_scores(factory, texts, labels, extra, train_outside)

    keys = [(f, a) for f in FEATURES for a in ALPHAS]
    others = [name for name in MODELS if name not in ("Правила", "Логістична регресія", "Гібрид")]
    factories = [partial(LinearClassifier, f, a) for f, a in keys] + [MODELS[n] for n in others]
    scores = Parallel(n_jobs=-1)(delayed(cross_validated_scores)(f, texts, labels, extra, outside) for f in factories)
    linear = dict(zip(keys, scores))
    rules = cv(Rules)

    grid = [
        {"features": f, "alpha": a, "rule_weight": w, **summarize(blend(linear[f, a], rules, w), labels)}
        for f, a in keys for w in WEIGHTS[:-1]
    ]
    # За однакової якості перевага меншій вазі правил і сильнішій регуляризації.
    best = max(grid, key=lambda r: (round(r["balanced"], 4), -r["rule_weight"], r["alpha"]))
    f, a, w = best["features"], best["alpha"], best["rule_weight"]
    best_linear = max((r for r in grid if r["rule_weight"] == 0), key=lambda r: (round(r["balanced"], 4), r["alpha"]))

    result = {
        "selected": best,
        "grid": grid,
        "features": {r["features"]: r for r in grid if r["rule_weight"] == 0 and r["alpha"] == a},
        "rule_weight": {str(x): summarize(blend(linear[f, a], rules, x), labels) for x in WEIGHTS},
        "models": {"Правила": summarize(rules, labels)},
    }
    for name, value in zip(others, scores[len(keys):]):
        result["models"][name] = summarize(value, labels)
    result["models"]["Логістична регресія"] = best_linear
    result["models"]["Гібрид"] = best

    hybrid = partial(HybridClassifier, w, f, a)
    result["rejection"] = {
        "лише поріг": summarize(cv(hybrid, ()), labels),
        "клас unknown і поріг": best,
    }
    result["threshold_curve"] = threshold_curve(blend(linear[f, a], rules, w), labels)

    final = {**MODELS, "Логістична регресія": partial(LinearClassifier, best_linear["features"], best_linear["alpha"]),
             "Гібрид": hybrid}
    for name, factory in final.items():
        started = time.perf_counter()
        model = factory().fit(texts + outside, labels + [UNKNOWN] * len(outside))
        result["models"][name] = {**result["models"][name], "fit_ms": (time.perf_counter() - started) * 1000}
        laps = []
        for text in texts:
            started = time.perf_counter()
            model.scores(text)
            laps.append((time.perf_counter() - started) * 1000)
        result["models"][name]["predict_ms"] = float(np.median(laps))

    path = ensure_results() / "selection.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for section in ("features", "rule_weight", "models", "rejection"):
        print(f"\n{section}")
        for name, row in result[section].items():
            print(f"  {name:22}", {k: round(v, 3) for k, v in row.items() if isinstance(v, float)})
    print("\nselected", best)


def threshold_curve(cv, labels) -> list[dict]:
    from experiments.common import predict, quality

    classes, inside, outside = cv
    rows = []
    for t in np.round(np.arange(0.0, 0.91, 0.02), 2):
        truth = [*labels, *[UNKNOWN] * len(outside[0])]
        folds = [quality(truth, [*predict(inside, classes, t), *predict(o, classes, t)]) for o in outside]
        rows.append({"threshold": float(t), **{k: float(np.mean([x[k] for x in folds]))
                                              for k in ("in_scope_accuracy", "oos_recall", "balanced")}})
    return rows


if __name__ == "__main__":
    main()
