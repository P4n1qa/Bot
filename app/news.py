"""Завантаження новин факультету з RSS-стрічки."""
from __future__ import annotations

import html
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import timezone
from email.utils import parsedate_to_datetime

MAX_FEED_BYTES = 2_000_000


def parse_feed(xml: bytes) -> list[dict]:
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        raise ValueError("RSS із DTD не підтримується")
    items = []
    for node in ET.fromstring(xml).iter("item"):
        title, link = node.findtext("title", "").strip(), node.findtext("link", "").strip()
        if not title or not link.startswith("https://"):
            continue
        published = parsedate_to_datetime(node.findtext("pubDate", "")).astimezone(timezone.utc)
        body = html.unescape(re.sub(r"<[^>]+>", " ", node.findtext("description", "")))
        body = re.sub(r"\s+", " ", body).split("The post ")[0].strip()
        items.append(
            {
                "link": link,
                "title": re.sub(r"\s+", " ", html.unescape(title)),
                "published": published.date().isoformat(),
                "summary": body if len(body) <= 200 else body[:200].rsplit(" ", 1)[0] + "…",
            }
        )
    return items


def fetch_feed(url: str, timeout: float = 10.0) -> list[dict]:
    request = urllib.request.Request(url, headers={"User-Agent": "department-bot/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return parse_feed(response.read(MAX_FEED_BYTES))
