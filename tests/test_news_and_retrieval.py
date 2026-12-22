import pytest

from app.news import parse_feed
from app.retrieval import KnowledgeIndex

FEED = """<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Вебінар &#171;DNS&#187;</title><link>https://fikt-news.ztu.edu.ua/1/</link>
<pubDate>Mon, 07 Dec 2026 09:52:05 +0000</pubDate>
<description><![CDATA[<p>Опис &amp; деталі</p><p>The post X appeared first</p>]]></description></item>
<item><title>Без посилання</title><link>javascript:alert(1)</link></item>
</channel></rss>""".encode()


def test_parse_feed_cleans_html_and_skips_bad_links():
    assert parse_feed(FEED) == [{
        "link": "https://fikt-news.ztu.edu.ua/1/", "title": "Вебінар «DNS»", "published": "2026-12-07",
        "summary": "Опис & деталі"}]


def test_parse_feed_rejects_dtd():
    with pytest.raises(ValueError):
        parse_feed(b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>')


def test_news_update_does_not_duplicate(storage):
    before = len(storage.news())
    storage.upsert_news(storage.news())
    assert len(storage.news()) == before


def test_search_finds_article_and_respects_category(catalog):
    index = KnowledgeIndex(catalog.knowledge)
    assert index.search("вимоги до оформлення курсової")[0]["id"] == "D13"
    assert all(a["category"] == "session" for a in index.search("документи", category="session"))


def test_search_returns_nothing_for_foreign_text(catalog):
    assert KnowledgeIndex(catalog.knowledge).search("xyz qwerty") == []
