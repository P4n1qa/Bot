"""Етап 2. Одноразове оцінювання обраних моделей і всієї системи на тестових даних."""
import json
import math
import time
from datetime import datetime
from functools import partial

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.config import Settings
from app.data import Catalog
from app.dialog import DialogManager
from app.nlp.hybrid import HybridClassifier
from app.nlp.model import LinearClassifier
from app.retrieval import KnowledgeIndex
from app.storage import Storage
from experiments.common import (DATA, MODELS, RESULTS, SEED, UNKNOWN, oos_train, predict, quality, score_matrix,
                                test_rows, train_data)

NOW = datetime(2026, 12, 22, 9, 0)
USER = "test:user"


def fitted_models(selection):
    texts, labels = train_data()
    outside = oos_train()
    chosen, linear = selection["selected"], selection["models"]["Логістична регресія"]
    factories = {
        **MODELS,
        "Логістична регресія": partial(LinearClassifier, linear["features"], linear["alpha"]),
        "Гібрид": partial(HybridClassifier, chosen["rule_weight"], chosen["features"], chosen["alpha"]),
    }
    return {n: f().fit(texts + outside, labels + [UNKNOWN] * len(outside)) for n, f in factories.items()}


def mcnemar(first, second) -> dict:
    """Точний двобічний критерій Мак-Немара для парних результатів."""
    only_first, only_second = int((first & ~second).sum()), int((~first & second).sum())
    n, k = only_first + only_second, min(only_first, only_second)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"only_first": only_first, "only_second": only_second, "p_value": p}


def bootstrap(correct, rounds=10_000):
    rng = np.random.default_rng(SEED)
    means = correct[rng.integers(0, len(correct), (rounds, len(correct)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def evaluate_intents(models, selection, rows):
    texts, truth = [r["text"] for r in rows], np.array([r["intent"] for r in rows], dtype=object)
    kinds = np.array([r["type"] for r in rows])
    classes = [*sorted(set(truth) - {UNKNOWN}), UNKNOWN]
    result, correct, errors = {}, {}, []
    for name, model in models.items():
        predicted = predict(score_matrix(model, texts, classes), classes, selection["models"][name]["threshold"])
        correct[name] = predicted == truth
        result[name] = {
            **quality(truth, predicted),
            "ci95": bootstrap(correct[name]),
            "by_type": {k: float(correct[name][kinds == k].mean()) for k in ("typical", "paraphrase", "noisy", "oos")},
        }
        if name == "Гібрид":
            p, r, f, n = precision_recall_fscore_support(truth, predicted, labels=classes, average=None, zero_division=0)
            per_class = {c: {"precision": p[i], "recall": r[i], "f1": f[i], "n": int(n[i])} for i, c in enumerate(classes)}
            matrix = confusion_matrix(truth, predicted, labels=classes).tolist()
            errors = [{**row, "predicted": x} for row, x in zip(rows, predicted) if x != row["intent"]]
    tests = {n: mcnemar(correct["Гібрид"], correct[n]) for n in models if n != "Гібрид"}
    return {"models": result, "per_class": per_class, "classes": classes, "confusion": matrix, "mcnemar": tests,
            "errors": errors}


def evaluate_retrieval(catalog, rows):
    index = KnowledgeIndex(catalog.knowledge)
    queries = [r for r in rows if r["intent"] in ("documents", "session", "admission")]
    result = {}
    for method in ("bm25", "tfidf", "hybrid"):
        for filtered in (False, True):
            ranks, laps = [], []
            for row in queries:
                started = time.perf_counter()
                found = index.search(row["text"], k=len(catalog.knowledge), method=method, min_similarity=0.0,
                                     category=row["intent"] if filtered else None)
                laps.append((time.perf_counter() - started) * 1000)
                ids = [a["id"] for a in found]
                ranks.append(ids.index(row["expect"]) + 1 if row["expect"] in ids else math.inf)
            ranks = np.array(ranks)
            result[f"{method}{'+category' if filtered else ''}"] = {
                "p_at_1": float((ranks <= 1).mean()), "recall_at_3": float((ranks <= 3).mean()),
                "mrr": float((1 / ranks).mean()), "ndcg_at_3": float(np.where(ranks <= 3, 1 / np.log2(ranks + 1), 0).mean()),
                "latency_ms": float(np.median(laps)), "n": len(queries),
            }
    return result


class Tuned:
    """Поєднує модель з її власним порогом у налаштуваннях менеджера."""

    def __init__(self, catalog, model, threshold, use_context=True, margin=None):
        base = Settings()
        settings = Settings(threshold=threshold, margin=base.margin if margin is None else margin)
        self.storage = Storage(":memory:")
        self.storage.upsert_news(catalog.news_seed)
        self.manager = DialogManager(catalog, model, self.storage, settings, lambda: NOW, use_context)

    def reset(self, group=None):
        with self.storage.db:
            self.storage.db.execute("DELETE FROM user_state")
            self.storage.db.execute("DELETE FROM bookings")
        if group:
            self.storage.save_state(USER, {"group": group})


def outcome(reply, row) -> str:
    """correct — потрібне джерело; clarify — уточнення містить правильний намір; інакше wrong або refused."""
    if row["intent"] == UNKNOWN:
        return "correct" if reply.intent == UNKNOWN else "wrong"
    if reply.intent == UNKNOWN:
        return "refused"
    if f"clarify:{row['intent']}" in reply.sources:
        return "clarify"
    return "correct" if row["expect"] in reply.sources else "wrong"


def evaluate_answers(catalog, models, selection, rows):
    result = {}
    for name in ("Правила", "Логістична регресія", "Гібрид"):
        bot = Tuned(catalog, models[name], selection["models"][name]["threshold"])
        outcomes, laps, details = [], [], []
        for row in rows:
            bot.reset("Кнм-26-1")
            started = time.perf_counter()
            reply = bot.manager.handle_text(USER, row["text"])
            laps.append((time.perf_counter() - started) * 1000)
            outcomes.append(outcome(reply, row))
            details.append({**row, "outcome": outcomes[-1], "answered": reply.intent, "sources": reply.sources})
        inside = [o for o, r in zip(outcomes, rows) if r["intent"] != UNKNOWN]
        result[name] = {
            "in_scope": {o: inside.count(o) / len(inside) for o in ("correct", "clarify", "refused", "wrong")},
            "oos_refused": float(np.mean([o == "correct" for o, r in zip(outcomes, rows) if r["intent"] == UNKNOWN])),
            "by_type": {k: float(np.mean([o == "correct" for o, r in zip(outcomes, rows) if r["type"] == k]))
                        for k in ("typical", "paraphrase", "noisy", "oos")},
            "latency_ms": {"median": float(np.median(laps)), "p95": float(np.percentile(laps, 95)), "max": max(laps)},
        }
        if name == "Гібрид":
            result["failures"] = [d for d in details if d["outcome"] != "correct"]
    return result


def run_dialog(bot, dialog) -> list[dict]:
    bot.reset(dialog.get("group"))
    steps, buttons = [], []
    for message, expected in dialog["turns"]:
        if message == "@first":
            reply = bot.manager.handle_action(USER, buttons[0][1]) if buttons else None
        elif message.startswith("@"):
            reply = bot.manager.handle_action(USER, message[1:])
        else:
            reply = bot.manager.handle_text(USER, message)
        sources = reply.sources if reply else []
        buttons = reply.buttons if reply else []
        if expected == "":
            passed = reply is not None and reply.intent == UNKNOWN
        elif expected.endswith(":"):
            passed = any(s.startswith(expected) for s in sources)
        else:
            passed = expected in sources
        steps.append({"message": message, "expected": expected, "got": sources, "passed": passed})
    return steps


def evaluate_dialogs(catalog, models, selection):
    dialogs = json.loads((DATA / "dialogs_test.json").read_text(encoding="utf-8"))
    result = {}
    for label, context in (("з контекстом", True), ("без контексту", False)):
        bot = Tuned(catalog, models["Гібрид"], selection["selected"]["threshold"], context)
        runs = [run_dialog(bot, d) for d in dialogs]
        result[label] = {
            "dialogs": len(runs), "success": sum(all(s["passed"] for s in r) for r in runs),
            "turns": sum(map(len, runs)), "turns_passed": sum(s["passed"] for r in runs for s in r),
            "failed": [{"name": d["name"], "steps": [s for s in r if not s["passed"]]}
                       for d, r in zip(dialogs, runs) if not all(s["passed"] for s in r)],
        }
    return result


def main():
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    catalog, rows = Catalog.load(DATA), test_rows()
    models = fitted_models(selection)
    result = {
        "intents": evaluate_intents(models, selection, rows),
        "retrieval": evaluate_retrieval(catalog, rows),
        "answers": evaluate_answers(catalog, models, selection, rows),
        "dialogs": evaluate_dialogs(catalog, models, selection),
    }
    (RESULTS / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, row in result["intents"]["models"].items():
        print(f"{name:22}", {k: np.round(v, 3).tolist() if not isinstance(v, dict) else
                             {a: round(b, 2) for a, b in v.items()} for k, v in row.items()})
    print(json.dumps({k: result["intents"][k] for k in ("mcnemar",)}, ensure_ascii=False))
    for name, row in result["retrieval"].items():
        print(f"{name:18}", {k: round(v, 3) for k, v in row.items()})
    for name, row in result["answers"].items():
        if name != "failures":
            print(name, json.dumps(row, ensure_ascii=False))
    for name, row in result["dialogs"].items():
        print(name, {k: v for k, v in row.items() if k != "failed"}, [f["name"] for f in row["failed"]])


if __name__ == "__main__":
    main()
