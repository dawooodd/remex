"""Indonesian sentiment, 5-emotion classifier, and TF-IDF keyword extractor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from remex.preprocess import INDONESIAN_STOPWORDS, normalize_indonesian_text

POSITIVE_WORDS = {
    "bagus",
    "senang",
    "puas",
    "cepat",
    "ramah",
    "membantu",
    "nyaman",
    "aman",
    "bersih",
    "rapi",
    "terima",
    "kasih",
    "semangat",
    "berhasil",
    "lega",
    "mudah",
    "hebat",
    "suka",
    "optimal",
    "mantap",
    "bahagia",
    "tenang",
    "solusi",
    "lancar",
}
NEGATIVE_WORDS = {
    "buruk",
    "kecewa",
    "lambat",
    "mahal",
    "marah",
    "kesal",
    "lelah",
    "stres",
    "susah",
    "sulit",
    "error",
    "rusak",
    "macet",
    "sepi",
    "rugi",
    "cemas",
    "takut",
    "sedih",
    "gagal",
    "rumit",
    "bingung",
    "ribet",
    "antre",
    "kotor",
    "penat",
    "berat",
    "tertekan",
    "batal",
    "lamban",
}
NEGATION_WORDS = {"tidak", "bukan", "kurang", "jangan", "belum"}

EMOTION_LEXICON: dict[str, set[str]] = {
    "Senang / Puas": {
        "senang",
        "puas",
        "bahagia",
        "bagus",
        "ramah",
        "nyaman",
        "lega",
        "mantap",
        "lancar",
    },
    "Marah / Kesal": {
        "marah",
        "kesal",
        "buruk",
        "kecewa",
        "lambat",
        "rusak",
        "kotor",
        "antre",
        "error",
    },
    "Lelah / Stres": {
        "lelah",
        "stres",
        "cemas",
        "penat",
        "berat",
        "tertekan",
        "lembur",
        "pusing",
        "bingung",
    },
    "Sedih / Khawatir": {
        "sedih",
        "takut",
        "sepi",
        "rugi",
        "gagal",
        "susah",
        "sulit",
        "turun",
        "hilang",
    },
    "Harapan / Saran": {
        "semoga",
        "harap",
        "butuh",
        "perlu",
        "saran",
        "tingkatkan",
        "perbaiki",
        "solusi",
    },
}


@dataclass(frozen=True)
class AnalysisResult:
    raw_text: str
    normalized_text: str
    sentiment: str
    sentiment_score: float
    dominant_emotion: str
    emotion_scores: dict[str, int]


def analyze_text(text: str) -> AnalysisResult:
    """Analyze sentiment polarity and dominant emotion from Indonesian text."""
    norm = normalize_indonesian_text(text)
    tokens = norm.split()

    score = 0.0
    for i, tok in enumerate(tokens):
        negated = i > 0 and tokens[i - 1] in NEGATION_WORDS
        if tok in POSITIVE_WORDS:
            score += -1.0 if negated else 1.0
        elif tok in NEGATIVE_WORDS:
            score += 0.6 if negated else -1.0

    if score > 0.25:
        sentiment = "Positif"
    elif score < -0.25:
        sentiment = "Negatif"
    else:
        sentiment = "Netral"

    emo_counts = {
        emo: sum(1 for t in tokens if t in vocab) for emo, vocab in EMOTION_LEXICON.items()
    }
    top_emo = max(emo_counts, key=lambda k: emo_counts[k])
    dominant = top_emo if emo_counts[top_emo] > 0 else "Netral / Informatif"

    return AnalysisResult(
        raw_text=text,
        normalized_text=norm,
        sentiment=sentiment,
        sentiment_score=round(score, 2),
        dominant_emotion=dominant,
        emotion_scores=emo_counts,
    )


def analyze_batch(texts: list[str]) -> pd.DataFrame:
    """Run sentiment & emotion analysis across a collection of user entries."""
    rows: list[dict[str, Any]] = []
    for txt in texts:
        r = analyze_text(txt)
        row = asdict(r)
        row.pop("emotion_scores")
        rows.append(row)
    return pd.DataFrame(rows)


def extract_top_keywords(texts: list[str], top_n: int = 10) -> list[tuple[str, float]]:
    """Extract the most salient Indonesian keywords using TF-IDF weighting."""
    norm_docs = [normalize_indonesian_text(t) for t in texts if (t or "").strip()]
    if not norm_docs:
        return []
    vec = TfidfVectorizer(
        stop_words=sorted(INDONESIAN_STOPWORDS),
        ngram_range=(1, 2),
        max_features=200,
    )
    mat = vec.fit_transform(norm_docs)
    scores = mat.mean(axis=0).A1
    terms = vec.get_feature_names_out()
    ranked = sorted(zip(terms, scores, strict=True), key=lambda x: x[1], reverse=True)
    return [(term, round(float(sc), 4)) for term, sc in ranked[:top_n]]
