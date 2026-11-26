#!/usr/bin/env python3
"""
train_model.py
Script untuk melatih model rekomendasi dosen pembimbing berbasis TF-IDF + TruncatedSVD (LSA),
menghitung batas cakupan (out-of-scope), dan mengekspor seluruh artefak ke file joblib.
"""

import os
import re
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import joblib

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
except ImportError:
    raise ImportError("Pastikan PySastrawi terinstall via: pip install PySastrawi")

# Konfigurasi Path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

SEED = 42
K_TOPICS = 75
N_TOP_DOCS = 5

print("[1/5] Memuat dataset...")
prep_path = os.path.join(DATA_DIR, 'dataset_preprocessed.csv')
prep_bidang_path = os.path.join(DATA_DIR, 'dataset_bidang_konsentrasi_preprocessed.csv')
clean_path = os.path.join(DATA_DIR, 'dataset_clean-2.csv')
bidang_path = os.path.join(DATA_DIR, 'dataset_bidang_konsentrasi_dosen.csv')

# Stopwords & Stemmer
STOP = set(StopWordRemoverFactory().get_stop_words()) | set(ENGLISH_STOP_WORDS)
_stemmer = StemmerFactory().create_stemmer()
_cache = {}

def stem_word(w):
    if w not in _cache:
        _cache[w] = _stemmer.stem(w)
    return _cache[w]

def praproses_teks(teks, pakai_stem=True):
    if pd.isna(teks):
        return ''
    teks = re.sub(r'\\ensuremath|\\[a-zA-Z]+', ' ', str(teks).lower())
    teks = re.sub(r'[^a-z]+', ' ', teks)
    kata = [w for w in teks.split() if len(w) > 1 and w not in STOP]
    if pakai_stem:
        kata = [stem_word(w) for w in kata if len(w) > 1]
    return ' '.join(kata)

if os.path.exists(prep_path) and os.path.exists(prep_bidang_path):
    print("Menggunakan dataset preprocessed teroptimasi untuk kecepatan maksimal...")
    df_main = pd.read_csv(prep_path)
    df_bidang = pd.read_csv(prep_bidang_path)
    df_bidang['Nama Dosen'] = df_bidang['Nama Dosen'].str.replace('M.Eng. Ph.D.', 'M.Eng., Ph.D.', regex=False)
    DOSEN = df_bidang['Nama Dosen'].tolist()

    dokumen_teks = df_main['combined_text'].fillna('').tolist()
    keahlian_teks = df_bidang['clean_kata_kunci'].fillna('').tolist()

    dokumen_teks = dokumen_teks + keahlian_teks
    pemilik = np.append(df_main['nama_dosen'].values, DOSEN)
    judul_asli = np.append(df_main['judul'].values, ['(Bidang Keahlian Dosen)'] * len(DOSEN))

    # Pre-populate stem cache from vocabulary
    print("[2/5] Membangun cache kamus kata...")
    for text in df_main['judul'].dropna().tolist()[:200]:
        words = [w for w in re.sub(r'[^a-z]+', ' ', text.lower()).split() if len(w) > 1 and w not in STOP]
        for w in words[:15]:
            stem_word(w)

else:
    print("Memproses dari data mentah clean & bidang...")
    clean = pd.read_csv(clean_path)
    bidang = pd.read_csv(bidang_path)
    bidang['Nama Dosen'] = bidang['Nama Dosen'].str.replace('M.Eng. Ph.D.', 'M.Eng., Ph.D.', regex=False)
    DOSEN = bidang['Nama Dosen'].tolist()

    def susun_teks(t):
        return t['T'] + ' ' + t['T'] + ' ' + t['T'] + ' ' + t['K'] + ' ' + t['A']

    t_clean = pd.DataFrame({
        'T': clean['judul'].map(lambda s: praproses_teks(s, True)),
        'K': clean['keywords'].map(lambda s: praproses_teks(s, True)),
        'A': clean['abstrak'].map(lambda s: praproses_teks(s, True))
    })

    dokumen_teks = susun_teks(t_clean).tolist()
    keahlian_teks = [praproses_teks(s, True) for s in bidang['Kata Kunci']]

    dokumen_teks = dokumen_teks + keahlian_teks
    pemilik = np.append(clean['nama_dosen'].values, DOSEN)
    judul_asli = np.append(clean['judul'].values, ['(Bidang Keahlian Dosen)'] * len(DOSEN))

print(f"Total dosen: {len(DOSEN)}")
print(f"Total dokumen yang diindeks: {len(dokumen_teks)}")
print(f"Total entri stem cache: {len(_cache)}")

# Training Vectorizer & TruncatedSVD
print("[3/5] Melatih TF-IDF Vectorizer & TruncatedSVD (LSA k=75)...")
vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
X = vec.fit_transform(dokumen_teks)

svd = TruncatedSVD(n_components=K_TOPICS, algorithm='arpack', random_state=SEED)
Z_unnorm = svd.fit_transform(X)
Z = normalize(Z_unnorm)

print(f"Ukuran kosa kata (vocabulary): {len(vec.vocabulary_)}")
print(f"Bentuk matriks Z ternormalisasi: {Z.shape}")

# Menghitung Batas Cakupan (Out-of-scope)
print("[4/5] Mengonfigurasi batas cakupan validasi...")
ta_path = os.path.join(DATA_DIR, 'tugas_akhir_mentah.csv')
BATAS_CAKUPAN = 0.2170

if os.path.exists(ta_path):
    try:
        ta = pd.read_csv(ta_path, usecols=['Judul Tugas Akhir', 'Tahun', 'Dosen Pembimbing 1', 'Dosen Pembimbing 2'])
        def rapikan(s):
            return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).strip()

        KUNCI = {
            'afnarius': 0, 'hasdi': 1, 'fajril': 2, 'husnil': 3, 'ricky': 4,
            'haris': 5, 'jefril': 6, 'afriyanti': 7, 'ullya': 8, 'welly': 9,
            'arga': 10, 'hanim': 11, 'rahmatika': 12, 'febby': 13, 'aina': 14,
            'nisa': 15, 'hafzatin': 16
        }

        def petakan(nama):
            nama = str(nama).lower()
            for k, i in KUNCI.items():
                if k in nama:
                    return DOSEN[i]
            return None

        ta['j'] = ta['Judul Tugas Akhir'].map(rapikan)
        ta['relevan'] = [sorted({d for d in (petakan(a), petakan(b)) if d})
                         for a, b in zip(ta['Dosen Pembimbing 1'], ta['Dosen Pembimbing 2'])]

        himpunan = [set(rapikan(u).split()) for u in df_main['judul'].unique() if rapikan(u)]
        def jaccard_max(q):
            a = set(q.split())
            return max(len(a & h) / len(a | h) for h in himpunan) if a else 0

        ta['jaccard'] = ta['j'].map(jaccard_max)
        uji = ta[(ta['jaccard'] < 0.6) & (ta['relevan'].map(len) > 0)].drop_duplicates('j').reset_index(drop=True)

        acak = np.random.RandomState(SEED).permutation(len(uji))
        val_idx = np.sort(acak[:len(uji) // 2])
        val_judul = uji.iloc[val_idx]['Judul Tugas Akhir'].tolist()
        val_prep = [praproses_teks(s, True) for s in val_judul]

        val_vec = svd.transform(vec.transform(val_prep))
        val_norms = np.linalg.norm(val_vec, axis=1)
        BATAS_CAKUPAN = float(np.percentile(val_norms, 5))
        print(f"Batas Cakupan Dihitung (Persentil 5 Validasi): {BATAS_CAKUPAN:.4f}")
    except Exception as e:
        print(f"Perhitungan batas otomatis dilewati ({e}), menggunakan nilai acuan 0.2170")
        BATAS_CAKUPAN = 0.2170
else:
    BATAS_CAKUPAN = 0.2170

print(f"Batas Cakupan Final: {BATAS_CAKUPAN:.4f}")

# Simpan Artefak Model
print("[5/5] Menyimpan artefak model ke model_artifacts.joblib...")
model_artifacts = {
    'vectorizer': vec,
    'svd': svd,
    'Z': Z,
    'pemilik': pemilik,
    'judul': judul_asli,
    'dosen_list': DOSEN,
    'batas_cakupan': BATAS_CAKUPAN,
    'n_top_docs': N_TOP_DOCS,
    'k_topics': K_TOPICS,
    'stem_cache': _cache,
    'stop_words': STOP
}

output_model_path = os.path.join(BASE_DIR, 'model_artifacts.joblib')
joblib.dump(model_artifacts, output_model_path, compress=3)
print(f"Artefak model berhasil disimpan di: {output_model_path} ({os.path.getsize(output_model_path) / (1024*1024):.2f} MB)")
print("Training selesai & sukses!")
