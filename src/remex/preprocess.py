"""Indonesian slang normalization, text cleaning, and stopword removal."""

from __future__ import annotations

import re

SLANG_MAP: dict[str, str] = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "gk": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "bgt!": "banget",
    "capek": "lelah",
    "cape": "lelah",
    "lemot": "lambat",
    "parah": "buruk",
    "kesel": "kesal",
    "bete": "kesal",
    "mantul": "bagus",
    "keren": "bagus",
    "makasih": "terima kasih",
    "thx": "terima kasih",
    "udh": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "bikin": "membuat",
    "gimana": "bagaimana",
    "banget": "sangat",
}

INDONESIAN_STOPWORDS: set[str] = {
    "yang",
    "dan",
    "di",
    "ke",
    "dari",
    "ini",
    "itu",
    "untuk",
    "dengan",
    "pada",
    "adalah",
    "saya",
    "aku",
    "kamu",
    "kita",
    "mereka",
    "nya",
    "sudah",
    "belum",
    "bisa",
    "akan",
    "ada",
    "jadi",
    "kalau",
    "karena",
    "juga",
    "tapi",
    "tetapi",
    "atau",
    "sangat",
    "lebih",
    "dalam",
    "saat",
    "hari",
    "lagi",
    "aja",
    "saja",
}


def normalize_indonesian_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation, and map informal Indonesian slang."""
    cleaned = re.sub(r"https?://\S+", " ", (text or "").lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [SLANG_MAP.get(tok, tok) for tok in cleaned.split()]
    return " ".join(tokens).strip()
