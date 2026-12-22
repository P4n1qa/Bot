"""Завантаження довідкових даних і навчальних прикладів."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


def load_intents(path: Path) -> tuple[list[str], list[str]]:
    """Читає файл із блоками «[намір]»; повертає репліки та їхні мітки."""
    texts, labels, current = [], [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
        elif current is None:
            raise ValueError(f"{path.name}: репліка до першого блоку наміру: {line}")
        else:
            texts.append(line)
            labels.append(current)
    return texts, labels


def load_lines(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def load_training_set(directory: Path) -> tuple[list[str], list[str]]:
    """Приклади намірів разом зі сторонніми запитами, які утворюють клас unknown."""
    texts, labels = load_intents(directory / "intents_train.txt")
    outside = load_lines(directory / "oos_train.txt")
    return texts + outside, labels + ["unknown"] * len(outside)


@dataclass(frozen=True)
class Catalog:
    department: dict
    schedule: dict
    consultations: dict
    knowledge: list[dict]
    news_seed: list[dict]

    @classmethod
    def load(cls, directory: Path) -> "Catalog":
        def read(name: str):
            return json.loads((directory / name).read_text(encoding="utf-8"))

        return cls(
            read("department.json"),
            read("schedule.json"),
            read("consultations.json"),
            read("knowledge.json"),
            read("news_seed.json"),
        )

    @property
    def teachers(self) -> list[dict]:
        return self.department["teachers"]

    def teacher(self, teacher_id: str) -> dict:
        return next(t for t in self.teachers if t["id"] == teacher_id)

    @property
    def groups(self) -> list[str]:
        return list(self.schedule["groups"])
