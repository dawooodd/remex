# 💬 Remex — Analisis Sentimen, Emosi & Topik Keluh Kesah (NLP Bahasa Indonesia)

[![CI](https://github.com/dawooodd/remex/actions/workflows/ci.yml/badge.svg)](https://github.com/dawooodd/remex/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

## 💡 Apa Itu Remex? (Bahasa Mudah untuk Orang Awam)

Berawal dari gagasan sederhana *"tuangkan keluh kesahmu ke sini"*, **Remex** dikembangkan menjadi alat **Pemrosesan Bahasa Alami (NLP)** berbahasa Indonesia yang mampu membaca ribuan teks curhatan, ulasan pelanggan, atau survei karyawan lalu langsung menyimpulkan:
1. **Nada Sentimen:** Apakah masukan bernada **Positif**, **Netral**, atau **Negatif** (paham bahasa santai seperti *gak, lemot, capek, mantul*, termasuk pembalikan arti seperti *"tidak kecewa"*).
2. **Emosi Dominan:** Mengelompokkan ke 5 kategori emosi (*Senang/Puas, Marah/Kesal, Lelah/Stres, Sedih/Khawatir, Harapan/Saran*).
3. **Topik & Keluhan Utama (TF-IDF):** Menemukan kata kunci masalah yang paling sering dikeluhkan agar pengambil keputusan tahu apa yang harus segera diperbaiki.

---

## 🚀 Cara Menjalankan

```bash
git clone https://github.com/dawooodd/remex.git
cd remex
pip install -e ".[dev]"

# Jalankan aplikasi web interaktif
streamlit run app.py

# Jalankan pemeriksaan kode & pengujian otomatis
ruff check .
pytest -q
```

---

## 📂 Struktur Proyek

```text
remex/
├── src/remex/
│   ├── preprocess.py           # Pembersih teks & kamus bahasa gaul Indonesia
│   └── analyzer.py             # Detektor sentimen, 5 emosi & ekstraktor topik TF-IDF
├── data/
│   └── sample_keluh_kesah.csv  # Dataset contoh keluh kesah & masukan
├── tests/
│   └── test_remex.py           # Unit test otomatis (pytest)
├── app.py                      # Dashboard web interaktif Streamlit
└── .github/workflows/ci.yml    # CI otomatis (ruff + pytest)
```

Dikembangkan oleh **Muchammad Nasich** (`github.com/dawooodd`).
