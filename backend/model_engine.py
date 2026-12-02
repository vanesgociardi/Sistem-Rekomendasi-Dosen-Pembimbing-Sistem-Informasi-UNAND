#!/usr/bin/env python3
"""
model_engine.py
Engine inferensi Machine Learning untuk Sistem Rekomendasi Dosen Pembimbing TA.
Memuat artefak model yang sudah di-serialize tanpa melatih ulang saat request HTTP.
Dilengkapi sistem validasi bertingkat (panjang input, teks acak/gibberish, kosa kata, dan relevansi domain SI).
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
        self.batas_cakupan = 0.2174
        self.n_top_docs = 5
        self.alpha = 0.25
        self.b_perm = 300
        self.perm_seed_offset = 1000
        self.perm_by_dosen = []
        self.stem_cache = {}
        self.stop_words = set()
        self.stemmer = None
        self.lecturers_meta = {}
        self.it_domain_anchors = set()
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
            self.batas_cakupan = float(artifacts.get('batas_cakupan', 0.2174))
            self.n_top_docs = int(artifacts.get('n_top_docs', 5))
            self.alpha = float(artifacts.get('alpha', 0.25))
            self.b_perm = int(artifacts.get('b_perm', 300))
            self.perm_seed_offset = int(artifacts.get('perm_seed_offset', 1000))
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

            # Membangun kamus kata kunci domain IT & Sistem Informasi
            self._build_domain_anchors()

            # Prekomputasi indeks permutasi untuk koreksi bias jumlah dokumen (v3)
            self._build_permutation_index()

            self.is_ready = True
            print(
                f"[SUCCESS] Model engine v3 berhasil dimuat! Dosen: {len(self.dosen_list)}, "
                f"Dokumen: {len(self.judul_corpus)}, Batas Cakupan: {self.batas_cakupan:.4f}, "
                f"Alpha Bias: {self.alpha} (B_PERM={self.b_perm})"
            )
            return True
        except Exception as e:
            print(f"[ERROR] Gagal memuat model engine: {e}")
            self.is_ready = False
            return False

    def _build_permutation_index(self):
        """
        Prekomputasi indeks permutasi label dosen untuk menghitung skor null (bias jumlah dokumen)
        secara cepat (~3 ms per request) dan deterministik sesuai notebook v3.
        """
        if self.alpha <= 0 or self.b_perm <= 0 or self.pemilik is None or self.dosen_list is None:
            self.perm_by_dosen = []
            return

        counts = [int((self.pemilik == d).sum()) for d in self.dosen_list]
        perm_by_dosen = [np.zeros((self.b_perm, c), dtype=np.int32) for c in counts]
        for b in range(self.b_perm):
            pem = np.random.RandomState(self.perm_seed_offset + b).permutation(self.pemilik)
            for j, d in enumerate(self.dosen_list):
                if counts[j] > 0:
                    perm_by_dosen[j][b] = np.where(pem == d)[0]
        self.perm_by_dosen = perm_by_dosen

    def compute_null_score(self, sim: np.ndarray) -> np.ndarray:
        """Menghitung rata-rata skor null (mu_0) dari B_PERM permutasi label dosen."""
        if not self.perm_by_dosen:
            return np.zeros(len(self.dosen_list))

        null_scores = np.zeros(len(self.dosen_list))
        for j, perm_idx in enumerate(self.perm_by_dosen):
            if perm_idx.shape[1] == 0:
                continue
            vals = sim[perm_idx]  # shape: (b_perm, count_j)
            k = min(self.n_top_docs, vals.shape[1])
            if k == vals.shape[1]:
                null_scores[j] = vals.mean()
            else:
                top_k = -np.partition(-vals, k - 1, axis=1)[:, :k]
                null_scores[j] = top_k.mean()
        return null_scores

    def _build_domain_anchors(self):
        """Menghimpun kata kunci domain spesifik Sistem Informasi & Teknologi dari metadata dosen dan kurikulum SI."""
        anchors = set()

        # Ekstrak kata kunci dari keahlian dosen
        for meta in self.lecturers_meta.values():
            for text_field in [meta.get("bidang_konsentrasi", ""), meta.get("kata_kunci", "")]:
                for phrase in text_field.split(","):
                    p = phrase.strip().lower()
                    if p:
                        for w in re.sub(r'[^a-z0-9]+', ' ', p).split():
                            if len(w) > 2 and w not in self.stop_words:
                                anchors.add(w)

        # Himpunan istilah fundamental keilmuan SI / IT / Komputasi
        core_it_terms = {
            "sistem", "informasi", "aplikasi", "software", "web", "website", "mobile", "android", "ios",
            "database", "basis", "data", "mining", "jaringan", "keamanan", "cyber", "security", "ui", "ux",
            "interface", "antarmuka", "usability", "sus", "tam", "heuristik", "bisnis", "manajemen",
            "tata", "kelola", "governance", "cobit", "itil", "togaf", "enterprise", "arsitektur", "bpr",
            "crm", "erp", "scm", "warehouse", "olap", "etl", "machine", "learning", "deep", "neural",
            "network", "cnn", "rnn", "svm", "naive", "bayes", "means", "knn", "decision", "tree",
            "random", "forest", "regresi", "klasifikasi", "klaster", "clustering", "prediksi", "peramalan",
            "spk", "dss", "ahp", "topsis", "saw", "wp", "moora", "promethee", "profile", "matching",
            "smart", "electre", "gis", "sig", "geografis", "geoinformatika", "spasial", "citra", "nlp",
            "text", "sentimen", "chatbot", "rekomendasi", "algoritma", "komputasi", "iot", "sensor",
            "arduino", "raspberry", "cloud", "api", "restful", "framework", "agile", "scrum", "waterfall",
            "sdlc", "testing", "blackbox", "whitebox", "audit", "rancang", "bangun", "pengembangan",
            "implementasi", "optimasi", "intelligence", "power", "bi", "tableau", "dashboard", "komputer",
            "digital", "otomasi", "integrasi", "server", "prototipe", "gamifikasi", "fintech"
        }
        anchors.update(core_it_terms)

        # Kata-kata umum akademis yang BUKAN penciri spesifik IT (harus dihindari sebagai satu-satunya penentu)
        generic_academic_words = {
            "analisis", "penerapan", "pengaruh", "studi", "evaluasi", "perancangan", "pembuatan",
            "pengujian", "penelitian", "penggunaan", "komparasi", "hubungan", "tingkat", "faktor",
            "pada", "terhadap", "dalam", "berbasis", "menggunakan", "kasus", "tata", "kelola",
            "belajar", "ajar", "dasar", "cara", "bahasa", "indonesia", "baik", "benar", "metode"
        }
        self.it_domain_anchors = {w for w in anchors if w not in generic_academic_words}

        # Frasa multi-kata spesifik domain Sistem Informasi
        self.it_domain_phrases = [
            "tata kelola", "tata kelola ti", "proses bisnis", "rekayasa perangkat lunak",
            "sistem informasi", "teknologi informasi", "sistem pakar", "sistem pendukung keputusan",
            "decision support", "business intelligence", "data mining", "machine learning",
            "deep learning", "artificial intelligence", "neural network", "forward chaining",
            "backward chaining", "text mining", "computer vision", "user interface", "user experience",
            "usability testing", "e-commerce", "e-business", "e-government", "e-learning",
            "smart city", "smart tourism", "internet of things", "web gis", "spatial information",
            "bahasa alami", "pemrosesan bahasa", "natural language"
        ]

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

    def is_gibberish(self, text: str) -> tuple[bool, str]:
        """
        Mendeteksi teks acak / iseng / gibberish:
        1. Pengulangan karakter identik berurutan (>= 3 karakter, misal 'aaaa', 'lll').
        2. Kata dengan konsonan berurutan tak wajar (>= 5 konsonan berturut-turut, misal 'asdfgh', 'zxcvbnm').
        3. Kata panjang (>= 4 huruf) tanpa satu pun huruf vokal (a, e, i, o, u).
        4. Rasio variasi huruf terlalu rendah pada kata panjang (misal 'balallala', 'blablabla', 'lalalala').
        5. Pola suku kata berulang (misal 'wkwkwk', 'hahaha', 'blablabla').
        6. Teks tanpa kata alfabet bermakna (angka atau simbol murni).
        """
        raw = text.strip().lower()
        alpha_clean = re.sub(r'[^a-z\s]+', ' ', raw).strip()
        words = alpha_clean.split()

        if not words:
            return True, "Input hanya memuat angka atau simbol tanpa teks bermakna."

        # Cek pengulangan karakter identik tak wajar di seluruh teks
        if re.search(r'(.)\1{3,}', raw):
            return True, "Terdeteksi pengulangan karakter yang tidak wajar."

        # Cek pola per kata
        for w in words:
            if len(w) >= 4:
                # 5 konsonan berturut-turut
                if re.search(r'[bcdfghjklmnpqrstvwxyz]{5,}', w):
                    return True, f"Kata '{w}' memuat konsonan beruntun yang tidak wajar."
                # Tanpa vokal sama sekali
                if not re.search(r'[aeiou]', w):
                    return True, f"Kata '{w}' tidak memiliki huruf vokal yang valid."
                # Karakter identik berurutan 3+ kali
                if re.search(r'(.)\1{2,}', w):
                    return True, f"Kata '{w}' memuat karakter berulang tak wajar."
                # Rasio variasi karakter rendah pada kata panjang (misal 'balallala', 'lalalala')
                unique_ratio = len(set(w)) / len(w)
                if len(w) >= 6 and unique_ratio <= 0.40:
                    return True, f"Kata '{w}' terdeteksi sebagai teks acak atau iseng."
                # Pengulangan suku kata (misal 'wkwkwk', 'hahaha', 'blablabla', 'lalala')
                if re.search(r'([a-z]{2,4})\1{2,}', w):
                    return True, f"Kata '{w}' terdeteksi memiliki pengulangan suku kata tidak wajar."

        return False, ""

    def check_domain_anchors(self, text: str) -> list[str]:
        """Mengecek keberadaan frasa atau kata kunci jangkar domain Sistem Informasi / IT."""
        t_low = text.lower()
        matched = []

        # 1. Cek frasa domain multi-kata terlebih dahulu
        for phrase in getattr(self, 'it_domain_phrases', []):
            if phrase in t_low:
                matched.append(phrase)

        # 2. Cek istilah tunggal IT
        words = re.sub(r'[^a-z0-9]+', ' ', t_low).split()
        for w in words:
            if w in self.it_domain_anchors or self.stem_word(w) in self.it_domain_anchors:
                matched.append(w)

        return list(dict.fromkeys(matched))

    def recommend(self, judul: str, top: int = 3) -> dict:
        """
        Menghasilkan rekomendasi top-k dosen pembimbing dengan sistem validasi bertingkat:
        1. Validasi teks kosong / spasi
        2. Validasi teks acak / gibberish
        3. Validasi panjang input (< 3 kata atau < 15 karakter)
        4. Validasi ketersediaan kata kunci bermakna (content words)
        5. Validasi kosa kata korpus SI (vocabulary overlap)
        6. Validasi relevansi domain semantik LSA & kemiripan dosen (Out-of-Scope)
        """
        if not self.is_ready:
            if not self.load_engine():
                raise RuntimeError("Model engine belum siap atau gagal dimuat.")

        judul_raw = str(judul).strip() if judul else ""

        # --- VALIDASI 1: Teks Kosong ---
        if not judul_raw:
            return {
                "judul": "",
                "is_valid": False,
                "error_type": "EMPTY",
                "message": "Judul tugas akhir tidak boleh kosong.",
                "detail": "Harap masukkan draf judul atau ide topik tugas akhir yang ingin diajukan.",
                "suggestion": "Contoh: 'Rancang Bangun Sistem Informasi Manajemen Aset Berbasis Web'.",
                "norm": 0.0,
                "max_score": 0.0,
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # --- VALIDASI 2: Teks Acak / Gibberish ---
        gibberish, gibberish_reason = self.is_gibberish(judul_raw)
        if gibberish:
            return {
                "judul": judul_raw,
                "is_valid": False,
                "error_type": "GIBBERISH",
                "message": "Input terdeteksi sebagai teks acak atau tidak bermakna.",
                "detail": gibberish_reason,
                "suggestion": "Gunakan kata-kata baku bahasa Indonesia atau istilah teknis yang lazim dalam bidang Teknologi Informasi.",
                "norm": 0.0,
                "max_score": 0.0,
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # --- VALIDASI 3: Input Terlalu Pendek ---
        words = judul_raw.split()
        if len(words) < 3 or len(judul_raw) < 15:
            return {
                "judul": judul_raw,
                "is_valid": False,
                "error_type": "TOO_SHORT",
                "message": "Draf judul tugas akhir terlalu pendek.",
                "detail": f"Panjang saat ini: {len(words)} kata ({len(judul_raw)} karakter). Minimal dibutuhkan 3 kata lengkap (15 karakter).",
                "suggestion": "Masukkan draf judul yang lebih lengkap dengan menyertakan topik, metode, atau objek penelitian (contoh: 'Penerapan Algoritma K-Means untuk Segmentasi Pelanggan').",
                "norm": 0.0,
                "max_score": 0.0,
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # --- VALIDASI 3b: Input Melebihi Batas Maksimal (Maksimal 300 Karakter) ---
        if len(judul_raw) > 300:
            return {
                "judul": judul_raw[:300] + "...",
                "is_valid": False,
                "error_type": "TOO_LONG",
                "message": "Draf judul tugas akhir melebihi batas maksimal.",
                "detail": f"Panjang judul saat ini: {len(judul_raw)} karakter. Batas maksimal yang diizinkan adalah 300 karakter.",
                "suggestion": "Persingkat draf judul Anda agar lebih padat, ringkas, dan fokus pada topik inti penelitian.",
                "norm": 0.0,
                "max_score": 0.0,
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # Preprocessing teks (bersihkan karakter non-huruf, stopword Sastrawi, dan stemming)
        q_prep = self.preprocess(judul_raw)
        q_tokens = q_prep.split()

        # --- VALIDASI 4: Kata Bermakna Kurang ---
        if len(q_tokens) < 2:
            return {
                "judul": judul_raw,
                "is_valid": False,
                "error_type": "NO_CONTENT_WORDS",
                "message": "Judul tidak memuat kata kunci topik yang cukup spesifik.",
                "detail": "Sebagian besar kata dalam judul berupa kata umum atau kata penghubung yang diabaikan oleh model.",
                "suggestion": "Sertakan istilah spesifik mengenai teknologi, sistem informasi, metode analisis, atau algoritma yang ingin Anda teliti.",
                "norm": 0.0,
                "max_score": 0.0,
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # --- VALIDASI 5: Kosa Kata Korpus SI ---
        vocab = self.vectorizer.vocabulary_
        matched_vocab = [w for w in q_tokens if w in vocab]
        if len(matched_vocab) == 0:
            return {
                "judul": judul_raw,
                "is_valid": False,
                "error_type": "UNKNOWN_VOCABULARY",
                "message": "Kata kunci dalam judul tidak dikenali dalam data penelitian Sistem Informasi.",
                "detail": "Tidak ada satu pun kata pada judul yang cocok dengan korpus publikasi dan keahlian dosen SI UNAND.",
                "suggestion": "Pastikan istilah yang digunakan berkaitan dengan rumpun keilmuan Informatika / Sistem Informasi.",
                "norm": 0.0,
                "max_score": 0.0,
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # --- VALIDASI 5b: Spesifisitas Topik Penelitian ---
        # Mencegah judul yang hanya memuat nama jurusan ("sistem informasi") atau kata umum tanpa topik/metode/objek spesifik
        generic_discipline_words = {
            "sistem", "informasi", "ti", "si", "skripsi", "tugas", "akhir",
            "studi", "kasus", "penelitian", "judul", "tentang", "mengenai", "saya"
        }
        specific_tokens = [w for w in q_tokens if w not in generic_discipline_words]
        recognized_specific = [w for w in specific_tokens if w in vocab]

        if len(recognized_specific) == 0:
            return {
                "judul": judul_raw,
                "is_valid": False,
                "error_type": "TOO_GENERIC",
                "message": "Draf judul terlalu umum atau belum memuat topik penelitian spesifik.",
                "detail": "Kata 'sistem informasi' hanya menyatakan nama rumpun jurusan/bidang. Belum ditemukan topik spesifik, metode komputasi, atau objek masalah yang ingin diteliti.",
                "suggestion": "Lengkapi judul Anda dengan menyertakan topik atau objek spesifik (contoh: 'Sistem Informasi Manajemen Penggajian Karyawan', 'Sistem Informasi Geografis Pemetaan Objek Wisata', atau 'Sistem Informasi Manajemen Aset').",
                "norm": 0.0,
                "max_score": 0.0,
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # Transformasi TF-IDF & LSA SVD
        q_tfidf = self.vectorizer.transform([q_prep])
        q_svd = self.svd.transform(q_tfidf)
        norm = float(np.linalg.norm(q_svd))

        # Hitung Cosine Similarity ke seluruh dokumen dosen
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

        max_score = float(np.max(skor)) if len(skor) > 0 else 0.0

        # --- VALIDASI 6: Relevansi Domain Semantik (Out-of-Scope) ---
        it_anchors = self.check_domain_anchors(judul_raw)
        has_it_anchor = len(it_anchors) > 0

        # Wajib memiliki konteks IT/SI: jika tidak ada kata kunci atau frasa IT sama sekali -> OUT_OF_SCOPE!
        # Jika ada kata kunci IT, tetapi skor kecocokan tertinggi di bawah 0.20 atau norm di bawah 0.10 -> OUT_OF_SCOPE!
        is_out_of_scope = (not has_it_anchor) or (norm < 0.10) or (max_score < 0.20)

        if is_out_of_scope:
            return {
                "judul": judul_raw,
                "is_valid": False,
                "error_type": "OUT_OF_SCOPE",
                "message": "Topik Di Luar Cakupan Sistem Informasi",
                "detail": "Judul tidak memuat fokus keilmuan Sistem Informasi atau Teknologi.",
                "suggestion": "Silakan tambahkan aspek Sistem Informasi atau Teknologi pada ide Anda (contoh: 'Pengembangan Media Pembelajaran Interaktif Bahasa Indonesia Berbasis Web' atau 'Penerapan Natural Language Processing untuk Analisis Teks').",
                "norm": round(norm, 4),
                "max_score": round(max_score, 3),
                "batas_cakupan": round(self.batas_cakupan, 4),
                "recommendations": []
            }

        # --- STATUS VALID: Hitung Koreksi Bias & Ambil Top-k Dosen ---
        null_score = self.compute_null_score(sim)
        urutan = skor - self.alpha * null_score
        sorted_indices = np.argsort(-urutan, kind='stable')[:top]
        recommendations = []

        for rank, j in enumerate(sorted_indices, start=1):
            nama_dosen = self.dosen_list[j]
            dosen_score = round(float(skor[j]), 3)
            corrected_score = round(float(urutan[j]), 3)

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
                "corrected_score": corrected_score,
                "dokumen_paling_mirip": dok_mirip,
                "bidang_konsentrasi": meta.get("bidang_konsentrasi", "Sistem Informasi"),
                "foto_url": meta.get("foto_url", ""),
                "scholar_url": meta.get("scholar_url", ""),
                "sinta_url": meta.get("sinta_url", ""),
                "sinta_tier": meta.get("sinta_tier", "SINTA"),
                "nip": meta.get("nip", ""),
                "nidn": meta.get("nidn", "")
            })

        anchor_str = ", ".join(it_anchors[:3]) if it_anchors else "Sistem Informasi"
        return {
            "judul": judul_raw,
            "is_valid": True,
            "error_type": None,
            "message": "Judul valid dan sesuai dengan bidang Sistem Informasi.",
            "detail": f"Terdeteksi kata kunci domain relevan ({anchor_str}) dengan tingkat keyakinan model yang memadai.",
            "suggestion": "Silakan tinjau rekomendasi dosen pembimbing serta riwayat penelitian yang berkaitan di bawah ini.",
            "norm": round(norm, 4),
            "max_score": round(max_score, 3),
            "batas_cakupan": round(self.batas_cakupan, 4),
            "recommendations": recommendations
        }


# Global singleton instance
engine = RecommendationEngine.get_instance()
