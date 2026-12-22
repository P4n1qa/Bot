from datetime import datetime

import pytest

from app.config import Settings
from app.data import Catalog, load_training_set
from app.dialog import DialogManager
from app.nlp.hybrid import HybridClassifier
from app.storage import Storage

NOW = datetime(2026, 12, 22, 9, 0)  # вівторок


@pytest.fixture(scope="session")
def catalog():
    return Catalog.load(Settings().data_dir)


@pytest.fixture(scope="session")
def classifier():
    return HybridClassifier().fit(*load_training_set(Settings().data_dir))


@pytest.fixture
def storage(catalog):
    storage = Storage(":memory:")
    storage.upsert_news(catalog.news_seed)
    yield storage
    storage.close()


@pytest.fixture
def manager(catalog, classifier, storage):
    return DialogManager(catalog, classifier, storage, Settings(), lambda: NOW)
