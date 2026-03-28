from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from uuid import uuid4
from datetime import datetime
from contextlib import contextmanager
from collections import Counter
import sqlite3
import re
import feedparser

app = FastAPI(title="StoryLens API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "storylens.db"

RSS_FEEDS = [
    {"name": "BBC", "url": "http://feeds.bbci.co.uk/news/rss.xml"},
    {"name": "Reuters", "url": "https://www.reuters.com/rssFeed/topNews"},
    {"name": "CNN", "url": "http://rss.cnn.com/rss/edition.rss"},
    {"name": "Fox News", "url": "http://feeds.foxnews.com/foxnews/latest"},
    {"name": "Al Jazeera", "url": "https://www.aljazeera.com/xml/rss/all.xml"},
    {"name": "RT", "url": "https://www.rt.com/rss/news/"},
    {"name": "DW", "url": "https://rss.dw.com/rdf/rss-en-all"},
    {"name": "France24", "url": "https://www.france24.com/en/rss"},
]

SOURCE_COUNTRY = {
    "BBC": "GB",
    "Reuters": "GB",
    "CNN": "US",
    "Fox News": "US",
    "Al Jazeera": "QA",
    "RT": "RU",
    "DW": "DE",
    "France24": "FR",
}

STOPWORDS = {
    "about", "after", "again", "against", "among", "because", "before", "being",
    "below", "between", "could", "first", "from", "their", "there", "these",
    "those", "under", "where", "which", "while", "would", "world", "breaking",
    "latest", "says", "say", "amid", "over", "into", "than", "with", "without",
    "this", "that", "have", "will", "were", "been", "they", "them", "then",
    "onto", "across", "news", "report", "reports", "reporting", "update", "just",
    "also", "more", "most", "some", "many", "very", "said", "according", "still",
    "such", "make", "made", "making", "like", "what", "when", "whose", "afterwards",
    "around", "near", "nearly", "years", "year", "month", "months", "week", "weeks",
    "case", "drew"
}


class ArticleIn(BaseModel):
    title: str
    source: str
    url: str
    content: str


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                url TEXT NOT NULL UNIQUE,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        db.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                article_id TEXT NOT NULL UNIQUE,
                tone REAL NOT NULL,
                emotion REAL NOT NULL,
                framing TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (article_id) REFERENCES articles(id)
            )
            """
        )


init_db()


def now_iso():
    return datetime.utcnow().isoformat()


def tokenize(text: str):
    words = re.findall(r"\b[a-zA-Z][a-zA-Z\-]{3,}\b", text.lower())
    return [w for w in words if w not in STOPWORDS]


def classify_framing(text: str):
    text_lower = text.lower()

    legal_words = ["court", "legal", "law", "rights", "judge", "appeal", "ruling", "justice"]
    emotional_words = ["tragic", "heartbreaking", "shocking", "devastating", "horrific", "outrage"]
    conflict_words = ["war", "attack", "strike", "missile", "battle", "troops", "military", "conflict"]
    political_words = ["government", "minister", "president", "parliament", "party", "election", "policy"]
    human_words = ["children", "families", "civilians", "victims", "dead", "injured", "survivors"]

    scores = {
        "Legal framing": sum(word in text_lower for word in legal_words),
        "Emotional framing": sum(word in text_lower for word in emotional_words),
        "Conflict framing": sum(word in text_lower for word in conflict_words),
        "Political framing": sum(word in text_lower for word in political_words),
        "Human impact framing": sum(word in text_lower for word in human_words),
    }

    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General framing"


def analyse_text(text: str):
    text_lower = text.lower()

    negative_words = [
        "crisis", "attack", "collapse", "chaos", "slam", "outrage", "killed",
        "dead", "war", "conflict", "disaster", "accused", "strike", "blasts",
        "furious", "condemned", "violence"
    ]
    positive_words = [
        "success", "growth", "improve", "benefit", "progress", "deal", "peace"
    ]
    emotional_words = [
        "shocking", "furious", "devastating", "outrage", "angry", "tragic",
        "horrific", "dramatic", "heartbreaking"
    ]

    tone = 0.35
    if any(word in text_lower for word in negative_words):
        tone += 0.25
    if any(word in text_lower for word in positive_words):
        tone -= 0.10

    emotion = 0.20
    if any(word in text_lower for word in emotional_words):
        emotion += 0.35
    emotion += min(len(text.split()) / 400, 0.25)

    tone = max(0.0, min(1.0, tone))
    emotion = max(0.0, min(1.0, emotion))

    return {
        "tone": round(tone, 2),
        "emotion": round(emotion, 2),
        "framing": classify_framing(text),
    }


def save_analysis(db, article_id: str, tone: float, emotion: float, framing: str):
    db.execute(
        """
        INSERT OR REPLACE INTO analyses (id, article_id, tone, emotion, framing, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (str(uuid4()), article_id, tone, emotion, framing, now_iso()),
    )


def get_topic_key(title: str):
    keywords = tokenize(title)
    if not keywords:
        return "general"
    return " ".join(sorted(keywords[:3]))


@app.get("/")
def root():
    return {
        "name": "StoryLens API",
        "version": "2.0.0",
        "docs": "/docs",
        "message": "StoryLens backend is running."
    }


@app.get("/articles")
def get_articles():
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM articles ORDER BY created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]


@app.post("/articles")
def create_article(article: ArticleIn):
    with get_db() as db:
        existing = db.execute(
            "SELECT id FROM articles WHERE url = ?",
            (article.url,),
        ).fetchone()

        if existing:
            return {"message": "Article already exists", "id": existing["id"]}

        article_id = str(uuid4())

        db.execute(
            """
            INSERT INTO articles (id, title, source, url, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                article_id,
                article.title,
                article.source,
                article.url,
                article.content,
                now_iso(),
            ),
        )

        result = analyse_text(article.content)
        save_analysis(db, article_id, result["tone"], result["emotion"], result["framing"])

        return {"id": article_id, "analysis": result}


@app.post("/rss/pull")
def pull_rss():
    accepted = 0
    auto_analysed = 0

    with get_db() as db:
        for feed in RSS_FEEDS:
            parsed = feedparser.parse(feed["url"])

            for entry in parsed.entries[:8]:
                url = entry.get("link", "").strip()
                title = entry.get("title", "").strip()
                summary = entry.get("summary", "").strip()

                if not url or not title:
                    continue

                existing = db.execute(
                    "SELECT id FROM articles WHERE url = ?",
                    (url,),
                ).fetchone()

                if existing:
                    continue

                article_id = str(uuid4())
                content = summary if summary else title

                db.execute(
                    """
                    INSERT INTO articles (id, title, source, url, content, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        article_id,
                        title,
                        feed["name"],
                        url,
                        content,
                        now_iso(),
                    ),
                )

                result = analyse_text(content)
                save_analysis(db, article_id, result["tone"], result["emotion"], result["framing"])

                accepted += 1
                auto_analysed += 1

    return {
        "accepted": accepted,
        "auto_analysed": auto_analysed,
        "sources_checked": len(RSS_FEEDS),
        "message": "RSS pull complete"
    }


@app.get("/compare")
def compare():
    with get_db() as db:
        rows = db.execute(
            """
            SELECT
                a.id,
                a.title,
                a.source,
                a.url,
                a.content,
                an.tone,
                an.emotion,
                an.framing
            FROM articles a
            JOIN analyses an ON a.id = an.article_id
            ORDER BY a.created_at DESC
            """
        ).fetchall()

    grouped = {}

    for row in rows:
        article = dict(row)
        topic_key = get_topic_key(article["title"])

        if topic_key not in grouped:
            grouped[topic_key] = []

        grouped[topic_key].append(article)

    result = []

    for topic, articles in grouped.items():
        source_count = len(articles)
        tones = [a["tone"] for a in articles]
        divergence = round((max(tones) - min(tones)) * 100) if len(tones) > 1 else 0

        article_terms = {}
        all_terms = []

        for article in articles:
            text = f"{article['title']} {article['content']}"
            terms = tokenize(text)
            deduped_terms = list(dict.fromkeys(terms))
            article_terms[article["source"]] = deduped_terms
            all_terms.extend(deduped_terms)

        counts = Counter(all_terms)
        shared_points = [
            word for word, count in counts.items()
            if count >= max(2, round(source_count * 0.6))
        ][:8]

        source_rows = []
        summary_lines = []

        for article in articles:
            source = article["source"]
            terms = article_terms.get(source, [])

            included_terms = [t for t in terms if t not in shared_points][:6]
            left_out = [t for t in shared_points if t not in terms][:5]

            if included_terms:
                summary_lines.append(
                    f"{source} emphasises: {', '.join(included_terms[:3])}"
                )

            if left_out:
                summary_lines.append(
                    f"{source} does not mention: {', '.join(left_out[:2])}"
                )

            source_rows.append({
                "title": article["title"],
                "source": source,
                "country": SOURCE_COUNTRY.get(source, "??"),
                "url": article["url"],
                "tone": article["tone"],
                "emotion": article["emotion"],
                "framing": article["framing"],
                "included_terms": included_terms,
                "left_out": left_out,
            })

        result.append({
            "topic": topic,
            "source_count": source_count,
            "divergence": divergence,
            "shared_points": shared_points,
            "summary": summary_lines[:6],
            "sources": source_rows,
        })

    result.sort(key=lambda g: (-g["source_count"], -g["divergence"], g["topic"]))
    return result