"""Складання застосунку з компонентів."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from .config import Settings
from .data import Catalog, load_training_set
from .dialog import DialogManager
from .nlp.hybrid import HybridClassifier
from .storage import Storage


def build_manager(settings: Settings, storage: Storage | None = None, clock=None) -> DialogManager:
    catalog = Catalog.load(settings.data_dir)
    storage = storage or Storage(settings.db_path)
    storage.upsert_news(catalog.news_seed)
    classifier = HybridClassifier(settings.rule_weight).fit(*load_training_set(settings.data_dir))
    zone = ZoneInfo(settings.timezone)
    return DialogManager(catalog, classifier, storage, settings, clock or (lambda: datetime.now(zone)))
