#!/usr/bin/env python3
"""
train_model.py
Script untuk melatih model rekomendasi dosen pembimbing berbasis TF-IDF + TruncatedSVD (LSA)
sesuai Rekomendasi_Dosen_Pembimbing_v3.ipynb:
- Skema teks: judul*3 + keywords + abstrak (tanpa dokumen keahlian tambahan, keahlian=False)
- Stemming Sastrawi + Stopword Sastrawi & Inggris
- TF-IDF (sublinear_tf=True, ngram_range=(1, 2), min_df=2) + TruncatedSVD (k=75, arpack)
- Koreksi bias jumlah dokumen berbasis permutasi (B_PERM=300, ALPHA=0.25)
- Perhitungan batas cakupan (persentil ke-5 data validasi)
"""

import os
import re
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

# Konfigurasi Path & Hyperparameter v3
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

SEED = 42
K_TOPICS = 75
N_TOP_DOCS = 5
B_PERM = 300
ALPHA = 0.25
PERM_SEED_OFFSET = 1000

print("[1/5] Memuat dataset mentah (v3 pipeline)...")
clean_path = os.path.join(DATA_DIR, 'dataset_clean-2.csv')
bidang_path = os.path.join(DATA_DIR, 'dataset_bidang_konsentrasi_dosen.csv')
ta_path = os.path.join(DATA_DIR, 'tugas_akhir_mentah.csv')

if not os.path.exists(clean_path) or not os.path.exists(bidang_path):
    raise FileNotFoundError("File dataset_clean-2.csv dan dataset_bidang_konsentrasi_dosen.csv wajib ada di folder data/.")

clean = pd.read_csv(clean_path)
bidang = pd.read_csv(bidang_path)
bidang['Nama Dosen'] = bidang['Nama Dosen'].str.replace('M.Eng. Ph.D.', 'M.Eng., Ph.D.', regex=False)
DOSEN = bidang['Nama Dosen'].tolist()

# Stopwords & Stemmer (sama persis dengan notebook v3)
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
    teks = re.sub(r'\\ensuremath|\\[a-z]+', ' ', str(teks).lower())
    teks = re.sub(r'[^a-z]+', ' ', teks)
    kata = [w for w in teks.split() if len(w) > 1 and w not in STOP]
    if pakai_stem:
        kata = [w for w in map(stem_word, kata) if len(w) > 1]
    return ' '.join(kata)


print("[2/5] Melakukan praproses teks (judul*3 + keywords + abstrak, keahlian=False)...")
t_clean = pd.DataFrame({
    'T': clean['judul'].map(lambda s: praproses_teks(s, True)),
    'K': clean['keywords'].map(lambda s: praproses_teks(s, True)),
    'A': clean['abstrak'].map(lambda s: praproses_teks(s, True))
})

# Skema terpilih v3: judul+keywords+abstrak dengan keahlian=False (tanpa dokumen bidang keahlian)
dokumen_teks = (t_clean['T'] + ' ' + t_clean['T'] + ' ' + t_clean['T'] + ' ' + t_clean['K'] + ' ' + t_clean['A']).tolist()
pemilik = clean['nama_dosen'].values
judul_asli = clean['judul'].values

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

# Menghitung Batas Cakupan (Out-of-scope) dari data validasi
print("[4/5] Menghitung batas cakupan validasi & konfigurasi koreksi bias...")
BATAS_CAKUPAN = 0.2174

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

        himpunan = [h for h in (set(rapikan(u).split()) for u in clean['judul'].unique()) if h]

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
        print(f"Perhitungan batas otomatis dilewati ({e}), menggunakan nilai acuan 0.2174")
        BATAS_CAKUPAN = 0.2174

print(f"Batas Cakupan Final: {BATAS_CAKUPAN:.4f} | Alpha Koreksi Bias: {ALPHA} (B_PERM={B_PERM})")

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
    'alpha': ALPHA,
    'b_perm': B_PERM,
    'perm_seed_offset': PERM_SEED_OFFSET,
    'stem_cache': _cache,
    'stop_words': STOP,
    'model_version': 'v3'
}

output_model_path = os.path.join(BASE_DIR, 'model_artifacts.joblib')
joblib.dump(model_artifacts, output_model_path, compress=3)
print(f"Artefak model berhasil disimpan di: {output_model_path} ({os.path.getsize(output_model_path) / (1024*1024):.2f} MB)")
print("Training model v3 selesai & sukses!")
