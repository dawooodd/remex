"""Unit tests for Remex Indonesian sentiment & emotion analyzer."""

from pathlib import Path

import pandas as pd

from remex.analyzer import analyze_batch, analyze_text, extract_top_keywords
from remex.preprocess import normalize_indonesian_text


def test_slang_normalization() -> None:
    norm = normalize_indonesian_text("Gak kuat bgt, aplikasi lemot & capek!")
    assert "tidak" in norm
    assert "lambat" in norm
    assert "lelah" in norm


def test_sentiment_and_negation() -> None:
    neg = analyze_text("Aplikasi sering error dan lemot, bikin kesel banget")
    assert neg.sentiment == "Negatif"
    assert neg.dominant_emotion == "Marah / Kesal"

    pos = analyze_text("Pelayanan ramah, cepat, bersih dan sangat membantu!")
    assert pos.sentiment == "Positif"

    negated_neg = analyze_text("Tidak kecewa, respon cepat dan langsung ada solusi")
    assert negated_neg.sentiment == "Positif"


def test_batch_and_keywords() -> None:
    sample = Path(__file__).resolve().parents[1] / "data" / "sample_keluh_kesah.csv"
    df = pd.read_csv(sample)
    out = analyze_batch(df["teks"].tolist())
    assert len(out) == len(df)
    assert set(out["sentiment"]).issubset({"Positif", "Netral", "Negatif"})
    kw = extract_top_keywords(df["teks"].tolist(), top_n=5)
    assert len(kw) == 5
