from __future__ import annotations

import argparse
import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.request import Request, urlopen
from uuid import uuid4
from xml.etree import ElementTree as ET

DB_PATH = Path("C:/Users/mikec/Documents/storylens/backend/storylens.db")
DEFAULT_INTERVAL_SECONDS = 30 * 60
USER_AGENT = "StoryLensScheduler/0.1"


@dataclass
class FeedSource:
    id: str
    name: str
    topic: str
    url: str
    is_enabled: bool


@dataclass
class FeedItem:
    title: str
    url: str
    published_at: datetime
    source: str
    topic: str


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def tokenize(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    tokens = {token for token in cleaned.split() if len(token) > 2}
    stopwords = {
        "the", "and", "for", "with", "from", "that", "this", "into", "after",
        "amid", "more", "their", "about", "against", "news", "live", "says",
        "over", "under", "than", "will", "would", "could", "should",
    }
    return {token for token in tokens if token not in stopwords}


def title_similarity(a: str, b: str) -> float:
    ta = tokenize(a)
    tb = tokenize(b)
    if not ta or not tb:
        return 0.0
    overlap = len(ta & tb)
    return overlap / max(len(ta | tb), 1)


def frame_summary_for_topic(topic: str) -> dict[str, int]:
    topic_lower = topic.lower()
    if "economy" in topic_lower:
        return {
            "security": 12,
            "economy": 86,
            "morality": 18,
            "diplomacy": 35,
            "identity": 8,
            "humanImpact": 31,
        }
    if "civil" in topic_lower or "rights" in topic_lower:
        return {
            "security": 44,
            "economy": 10,
            "morality": 73,
            "diplomacy": 20,
            "identity": 41,
            "humanImpact": 63,
        }
    return {
        "security": 72,
        "economy": 26,
        "morality": 25,
        "diplomacy": 71,
        "identity": 20,
        "humanImpact": 28,
    }


def infer_frame(topic: str) -> str:
    topic_lower = topic.lower()
    if "economy" in topic_lower or "business" in topic_lower:
        return "Economy"
    if "civil" in topic_lower or "rights" in topic_lower:
        return "Civil liberties"
    return "Diplomacy"


def fetch_url_text(url: str) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8", errors="ignore")


def parse_rss_items(xml_text: str, source_name: str, topic: str) -> list[FeedItem]:
    from email.utils import parsedate_to_datetime

    root = ET.fromstring(xml_text)
    items: list[FeedItem] = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "Untitled").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = item.findtext("pubDate")
        published_at = utc_now()
        if pub_date:
            try:
                published_at = parsedate_to_datetime(pub_date).astimezone(timezone.utc)
            except Exception:
                published_at = utc_now()
        if title and link:
            items.append(
                FeedItem(
                    title=title,
                    url=link,
                    published_at=published_at,
                    source=source_name,
                    topic=topic,
                )
            )
    return items


def read_enabled_sources() -> list[FeedSource]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, name, topic, url, is_enabled FROM rss_sources WHERE is_enabled = 1 ORDER BY name"
        ).fetchall()
    return [
        FeedSource(
            id=row["id"],
            name=row["name"],
            topic=row["topic"],
            url=row["url"],
            is_enabled=bool(row["is_enabled"]),
        )
        for row in rows
    ]


def store_feed_items(items: Iterable[FeedItem]) -> int:
    inserted = 0
    with get_db() as conn:
        for item in items:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO raw_feed (id, title, source, url, published_at, topic) VALUES (?, ?, ?, ?, ?, ?)",
                (str(uuid4()), item.title, item.source, item.url, to_iso(item.published_at), item.topic),
            )
            inserted += cursor.rowcount
    return inserted


def select_best_story(conn: sqlite3.Connection, item: FeedItem):
    story_rows = conn.execute(
        "SELECT id, title, topic FROM stories WHERE topic = ? ORDER BY updated_at DESC",
        (item.topic,),
    ).fetchall()
    best = None
    best_score = 0.0
    for row in story_rows:
        score = title_similarity(item.title, row["title"])
        if score > best_score:
            best = row
            best_score = score
    return best if best_score >= 0.18 else None


def ensure_story_for_item(conn: sqlite3.Connection, item: FeedItem) -> str:
    best_story = select_best_story(conn, item)
    if best_story:
        return best_story["id"]

    story_id = str(uuid4())
    conn.execute(
        """
        INSERT INTO stories (
            id, title, topic, updated_at, countries_json, sources_analysed,
            divergence, confidence, timeline_json, agreed_facts_json,
            neutral_summary, framing_summary_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            story_id,
            item.title,
            item.topic,
            to_iso(utc_now()),
            json.dumps(["Unknown"]),
            0,
            30,
            45,
            json.dumps([f"Cluster created from {item.source}"]),
            json.dumps(["Initial cluster formed from incoming RSS items."]),
            f"Early cluster created for {item.topic} coverage. Summary will improve as more sources arrive.",
            json.dumps(frame_summary_for_topic(item.topic)),
        ),
    )
    return story_id


def upsert_source_article(conn: sqlite3.Connection, story_id: str, item: FeedItem) -> bool:
    already = conn.execute("SELECT 1 FROM source_articles WHERE url = ?", (item.url,)).fetchone()
    if already:
        return False

    analysis = {
        "tone": min(100, 28 + len(item.title.split()) % 30),
        "emotion": min(100, 16 + len(tokenize(item.title)) * 2),
        "certainty": 54,
        "evidence": 38,
        "attribution": 34,
        "frame": infer_frame(item.topic),
        "blame": "Unclear",
        "sympathy": "General public",
        "omissions": "Automated scheduler stub. Full article parsing and evidence extraction still pending.",
        "quote": item.title[:140],
    }
    conn.execute(
        """
        INSERT INTO source_articles (
            id, story_id, outlet, country, leaning, ownership, url,
            headline, summary, analysis_json, published_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid4()),
            story_id,
            item.source,
            "Unknown",
            "Unknown",
            "Unknown",
            item.url,
            item.title,
            "Auto-ingested from RSS feed. Article-body extraction and richer analysis are still on the to-do pile.",
            json.dumps(analysis),
            to_iso(item.published_at),
        ),
    )
    return True


def refresh_story_metadata(conn: sqlite3.Connection, story_id: str) -> None:
    rows = conn.execute(
        "SELECT headline, outlet, published_at FROM source_articles WHERE story_id = ? ORDER BY published_at DESC",
        (story_id,),
    ).fetchall()
    if not rows:
        return

    source_count = len(rows)
    latest_headline = rows[0]["headline"]
    timeline = [f"{row['outlet']} added: {row['headline'][:72]}" for row in rows[:5]]
    agreed_facts = [
        "Cluster built from multiple reports with overlapping titles, topics, and timing.",
        "Shared-facts extraction is still provisional until full text parsing is added.",
    ]
    divergence = min(90, 22 + source_count * 9)
    confidence = min(88, 42 + source_count * 6)

    conn.execute(
        """
        UPDATE stories
        SET updated_at = ?,
            sources_analysed = ?,
            timeline_json = ?,
            agreed_facts_json = ?,
            neutral_summary = ?,
            divergence = ?,
            confidence = ?
        WHERE id = ?
        """,
        (
            to_iso(utc_now()),
            source_count,
            json.dumps(timeline),
            json.dumps(agreed_facts),
            f"This cluster currently groups {source_count} source reports around a shared event. Latest headline: {latest_headline}",
            divergence,
            confidence,
            story_id,
        ),
    )


def cluster_raw_feed() -> int:
    attached = 0
    with get_db() as conn:
        rows = conn.execute("SELECT title, url, published_at, source, topic FROM raw_feed ORDER BY published_at DESC LIMIT 100").fetchall()
        for row in rows:
            item = FeedItem(
                title=row["title"],
                url=row["url"],
                published_at=datetime.fromisoformat(row["published_at"]),
                source=row["source"],
                topic=row["topic"],
            )
            story_id = ensure_story_for_item(conn, item)
            inserted = upsert_source_article(conn, story_id, item)
            if inserted:
                refresh_story_metadata(conn, story_id)
                attached += 1
    return attached


def pull_once(verbose: bool = True) -> dict[str, int]:
    sources = read_enabled_sources()
    inserted_feed = 0
    for source in sources:
        try:
            xml_text = fetch_url_text(source.url)
            items = parse_rss_items(xml_text, source.name, source.topic)
            inserted_feed += store_feed_items(items[:20])
        except Exception as exc:
            if verbose:
                print(f"[warn] failed source {source.name}: {exc}")

    attached = cluster_raw_feed()
    result = {
        "sources": len(sources),
        "feed_inserted": inserted_feed,
        "articles_attached": attached,
    }
    if verbose:
        print(
            f"[info] pull complete | sources={result['sources']} | feed_inserted={result['feed_inserted']} | articles_attached={result['articles_attached']}"
        )
    return result


def run_loop(interval_seconds: int) -> None:
    print(f"[info] StoryLens scheduler running every {interval_seconds} seconds")
    while True:
        started = time.time()
        pull_once(verbose=True)
        elapsed = time.time() - started
        sleep_for = max(5, interval_seconds - int(elapsed))
        print(f"[info] sleeping {sleep_for} seconds before next pull")
        time.sleep(sleep_for)


def main() -> None:
    parser = argparse.ArgumentParser(description="StoryLens RSS scheduler and clustering worker")
    parser.add_argument("--once", action="store_true", help="Run one RSS pull and clustering cycle")
    parser.add_argument("--interval", type=int, default=DEFAULT_INTERVAL_SECONDS, help="Polling interval in seconds")
    args = parser.parse_args()

    if args.once:
        pull_once(verbose=True)
        return

    run_loop(args.interval)


if __name__ == "__main__":
    main()