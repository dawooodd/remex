"""Streamlit interactive web app for Remex Indonesian Sentiment & Emotion Analytics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from remex.analyzer import analyze_batch, analyze_text, extract_top_keywords

st.set_page_config(page_title="Remex — Analisis Keluh Kesah & Sentimen", layout="wide")
st.title("💬 Remex — Analisis Sentimen & Emosi Keluh Kesah (Bahasa Indonesia)")
st.caption(
    "Ubah curhatan, ulasan pelanggan, dan masukan teks menjadi insight sentimen & topik utama."
)

tab1, tab2 = st.tabs(["✍️ Cek 1 Teks Langsung", "📊 Analisis Massal (CSV / Data Contoh)"])

with tab1:
    txt = st.text_area(
        "Tuangkan keluh kesah, ulasan, atau masukan Anda di sini:",
        value="Capek banget lembur terus, tapi semoga minggu depan kerjaan lebih lancar.",
        height=110,
    )
    if st.button("Analisis Sekarang", type="primary"):
        res = analyze_text(txt)
        c1, c2, c3 = st.columns(3)
        c1.metric("Sentimen", res.sentiment)
        c2.metric("Skor Polaritas", f"{res.sentiment_score:+.2f}")
        c3.metric("Emosi Dominan", res.dominant_emotion)
        st.caption(f"Teks hasil normalisasi: `{res.normalized_text}`")

with tab2:
    uploaded = st.file_uploader("Unggah berkas CSV (wajib ada kolom `teks`)", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
    else:
        sample = Path(__file__).resolve().parent / "data" / "sample_keluh_kesah.csv"
        df_in = pd.read_csv(sample)
        st.info("Menampilkan 12 data contoh keluh kesah & ulasan.")

    if "teks" in df_in.columns:
        out = analyze_batch(df_in["teks"].astype(str).tolist())
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Masukan", len(out))
        m2.metric("Sentimen Negatif", f"{(out['sentiment'] == 'Negatif').mean() * 100:.1f}%")
        m3.metric("Sentimen Positif", f"{(out['sentiment'] == 'Positif').mean() * 100:.1f}%")
        st.bar_chart(out["sentiment"].value_counts())
        st.subheader("Kata Kunci & Topik Paling Sering Muncul (TF-IDF)")
        kw = extract_top_keywords(df_in["teks"].astype(str).tolist(), top_n=10)
        st.dataframe(
            pd.DataFrame(kw, columns=["Kata Kunci / Topik", "Skor TF-IDF"]),
            use_container_width=True,
        )
        st.subheader("Hasil Analisis Per Baris")
        st.dataframe(
            out[["raw_text", "sentiment", "sentiment_score", "dominant_emotion"]],
            use_container_width=True,
        )
