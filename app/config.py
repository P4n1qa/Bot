"""Параметри застосунку. Усі значення можна перевизначити змінними середовища."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """Зчитує пари KEY=VALUE з .env; наявні змінні середовища мають пріоритет."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_env_file(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    bot_token: str = field(default_factory=lambda: os.getenv("BOT_TOKEN", ""), repr=False)
    admin_chat_id: str = field(default_factory=lambda: os.getenv("ADMIN_CHAT_ID", ""))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", str(ROOT / "data"))))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("DB_PATH", str(ROOT / "bot.sqlite3"))))
    news_feed_url: str = field(
        default_factory=lambda: os.getenv("NEWS_FEED_URL", "https://fikt-news.ztu.edu.ua/feed/")
    )
    news_refresh_minutes: int = field(default_factory=lambda: int(os.getenv("NEWS_REFRESH_MINUTES", "60")))
    timezone: str = field(default_factory=lambda: os.getenv("BOT_TIMEZONE", "Europe/Kyiv"))
    rule_weight: float = field(default_factory=lambda: float(os.getenv("RULE_WEIGHT", "0.3")))
    threshold: float = field(default_factory=lambda: float(os.getenv("INTENT_THRESHOLD", "0.36")))
    margin: float = field(default_factory=lambda: float(os.getenv("INTENT_MARGIN", "0.08")))
