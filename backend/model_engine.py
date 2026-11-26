#!/usr/bin/env python3
"""
model_engine.py
Engine inferensi Machine Learning untuk Sistem Rekomendasi Dosen Pembimbing TA.
Memuat artefak model yang sudah di-serialize tanpa melatih ulang saat request HTTP.
"""

import os
import re
import json
import numpy as np
import joblib
from sklearn.preprocessing import normalize

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
except ImportError:
    raise ImportError("Pastikan PySastrawi terinstall.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_artifacts.joblib')
METADATA_PATH = os.path.join(BASE_DIR, 'lecturers_metadata.json')


class RecommendationEngine:
    _instance = None

    def __init__(self):
        self.is_ready = False
        self.vectorizer = None
        self.svd = None
        self.Z = None
        self.pemilik = None
        self.judul_corpus = None
        self.dosen_list = None
        self.batas_cakupan = 0.217
        self.n_top_docs = 5
        self.stem_cache = {}
        self.stop_words = set()
        self.stemmer = None
        self.lecturers_meta = {}
        self.load_engine()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load_engine(self):
        """Memuat artefak model dari joblib dan metadata dari json."""
        if not os.path.exists(MODEL_PATH):
            print(f"[WARN] File artefak model tidak ditemukan di {MODEL_PATH}. Jalankan train_model.py terlebih dahulu.")
            return False

        try:
            print(f"[INFO] Memuat artefak model dari {MODEL_PATH}...")
            artifacts = joblib.load(MODEL_PATH)
            self.vectorizer = artifacts['vectorizer']
            self.svd = artifacts['svd']
            self.Z = artifacts['Z']
            self.pemilik = artifacts['pemilik']
            self.judul_corpus = artifacts['judul']
            self.dosen_list = artifacts['dosen_list']
            self.batas_cakupan = float(artifacts.get('batas_cakupan', 0.217))
            self.n_top_docs = int(artifacts.get('n_top_docs', 5))
            self.stem_cache = artifacts.get('stem_cache', {})
            self.stop_words = artifacts.get('stop_words', set())

            # Inisialisasi stemmer Sastrawi
            self.stemmer = StemmerFactory().create_stemmer()

            # Memuat metadata dosen
            if os.path.exists(METADATA_PATH):
                with open(METADATA_PATH, 'r', encoding='utf-8') as f:
                    meta_list = json.load(f)
                    for item in meta_list:
                        # Index by exact name and normalized name
                        self.lecturers_meta[item['nama_dosen']] = item
                        norm_name = re.sub(r'[^a-z]+', '', item['nama_dosen'].lower())
                        self.lecturers_meta[norm_name] = item

            self.is_ready = True
            print(f"[SUCCESS] Model engine berhasil dimuat! Dosen: {len(self.dosen_list)}, Dokumen: {len(self.judul_corpus)}, Batas Cakupan: {self.batas_cakupan:.4f}")
            return True
        except Exception as e:
            print(f"[ERROR] Gagal memuat model engine: {e}")
            self.is_ready = False
            return False

    def stem_word(self, word: str) -> str:
        """Stem kata dengan lookup di cache terlebih dahulu."""
        if word not in self.stem_cache:
            if self.stemmer:
                self.stem_cache[word] = self.stemmer.stem(word)
            else:
                return word
        return self.stem_cache[word]

    def preprocess(self, text: str) -> str:
        """Membersihkan teks dan melakukan stemming dengan cache."""
        if not text:
            return ""
        # Huruf kecil dan bersihkan sintaks LaTeX / backslash
        t = re.sub(r'\\ensuremath|\\[a-zA-Z]+', ' ', str(text).lower())
        # Hapus karakter non-huruf
        t = re.sub(r'[^a-z]+', ' ', t)
        # Buang stopword
        words = [w for w in t.split() if len(w) > 1 and w not in self.stop_words]
        # Stemming kata
        stemmed_words = [self.stem_word(w) for w in words if len(w) > 1]
        return ' '.join(stemmed_words)

    def recommend(self, judul: str, top: int = 3) -> dict:
        """
        Menghasilkan rekomendasi top-k dosen pembimbing berdasarkan input judul TA.
        """
        if not self.is_ready:
            # Coba load ulang jika belum siap
            if not self.load_engine():
                raise RuntimeError("Model engine belum siap atau gagal dimuat.")

        if not judul or not str(judul).strip():
            raise ValueError("Judul tugas akhir tidak boleh kosong.")

        judul_clean = str(judul).strip()
        q_prep = self.preprocess(judul_clean)

        # Jika setelah diproses tidak ada kata yang tersisa (out-of-scope total)
        if not q_prep:
            return {
                "judul": judul_clean,
                "is_out_of_scope": True,
                "norm": 0.0,
                "batas_cakupan": self.batas_cakupan,
                "recommendations": []
            }

        # Vectorize TF-IDF & SVD Transform
        q_tfidf = self.vectorizer.transform([q_prep])
        q_svd = self.svd.transform(q_tfidf)
        norm = float(np.linalg.norm(q_svd))
        is_out_of_scope = bool(norm < self.batas_cakupan)

        # Hitung Cosine Similarity terhadap seluruh korpus dokumen LSA
        q_norm = normalize(q_svd)
        sim = (q_norm @ self.Z.T)[0]

        # Rata-rata cosine top-5 dokumen per dosen
        skor = np.zeros(len(self.dosen_list))
        for j, d in enumerate(self.dosen_list):
            idx_d = np.where(self.pemilik == d)[0]
            if len(idx_d) > 0:
                s = -np.sort(-sim[idx_d])
                skor[j] = s[:self.n_top_docs].mean()
            else:
                skor[j] = 0.0

        # Ambil top dosen dengan skor tertinggi
        sorted_indices = np.argsort(-skor)[:top]
        recommendations = []

        for rank, j in enumerate(sorted_indices, start=1):
            nama_dosen = self.dosen_list[j]
            dosen_score = round(float(skor[j]), 3)

            # Cari dokumen paling mirip milik dosen tersebut
            idx_d = np.where(self.pemilik == nama_dosen)[0]
            if len(idx_d) > 0:
                best_sub_idx = np.argmax(sim[idx_d])
                mirip_idx = idx_d[best_sub_idx]
                dok_mirip = self.judul_corpus[mirip_idx]
            else:
                dok_mirip = "-"

            # Metadata dosen
            norm_name = re.sub(r'[^a-z]+', '', nama_dosen.lower())
            meta = self.lecturers_meta.get(nama_dosen, self.lecturers_meta.get(norm_name, {}))

            recommendations.append({
                "peringkat": rank,
                "nama_dosen": nama_dosen,
                "cosine_score": dosen_score,
                "dokumen_paling_mirip": dok_mirip,
                "bidang_konsentrasi": meta.get("bidang_konsentrasi", "Sistem Informasi"),
                "foto_url": meta.get("foto_url", ""),
                "scholar_url": meta.get("scholar_url", ""),
                "sinta_url": meta.get("sinta_url", ""),
                "sinta_tier": meta.get("sinta_tier", "SINTA"),
                "nip": meta.get("nip", ""),
                "nidn": meta.get("nidn", "")
            })

        return {
            "judul": judul_clean,
            "is_out_of_scope": is_out_of_scope,
            "norm": round(norm, 4),
            "batas_cakupan": round(self.batas_cakupan, 4),
            "recommendations": recommendations
        }


# Global singleton instance
engine = RecommendationEngine.get_instance()
