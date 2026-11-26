# Sistem Rekomendasi Dosen Pembimbing Tugas Akhir (DSI UNAND)

Sistem rekomendasi berbasis web untuk mencocokkan ide atau draf judul tugas akhir mahasiswa dengan kepakaran dan rekam jejak publikasi dosen Departemen Sistem Informasi, Fakultas Teknologi Informasi, Universitas Andalas.

Aplikasi ini menggunakan pendekatan **Content-Based Filtering (CBF)** dengan kombinasi pembobotan **TF-IDF (Term Frequency - Inverse Document Frequency)**, reduksi dimensi semantik **Latent Semantic Analysis (TruncatedSVD $k=75$)**, dan pengukuran kemiripan **Cosine Similarity** dengan agregasi rata-rata top-5 dokumen per dosen.

---

## 🛠️ Tech Stack
- **Machine Learning & NLP**: Scikit-Learn (`TfidfVectorizer`, `TruncatedSVD`), PySastrawi (Stemmer & Stopwords), NumPy, Pandas, Joblib.
- **Backend API**: Python Flask, Flask-CORS, Gunicorn.
- **Frontend UI**: React 19, Vite, Tailwind CSS, Material Symbols Outlined, Plus Jakarta Sans & Inter font.
- **Hosting Targets**:
  - **Backend**: Render.com (Web Service Python)
  - **Frontend**: Vercel (Fast Global Edge Network)

---

## 📁 Struktur Direktori
```text
ML TB/
├── backend/
│   ├── app.py                      # REST API Flask (/api/health, /api/recommend, /api/lecturers)
│   ├── model_engine.py             # Inference Engine singleton & cache Sastrawi
│   ├── train_model.py              # Script training & serialisasi TF-IDF + LSA
│   ├── model_artifacts.joblib      # Artefak biner model Machine Learning
│   ├── lecturers_metadata.json     # Metadata ke-17 dosen SI UNAND
│   ├── requirements.txt            # Dependensi Python
│   └── Procfile                    # Konfigurasi start worker untuk Render/Production
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # Komponen utama antarmuka React
│   │   ├── App.css                 # Styling custom
│   │   ├── index.css               # Styling global
│   │   └── main.jsx                # Entry point React
│   ├── index.html                  # HTML entry point (Tailwind config & Fonts)
│   ├── package.json                # Dependensi Node.js
│   ├── vite.config.js              # Konfigurasi Vite & proxy backend
│   └── vercel.json                 # Konfigurasi rewrite SPA untuk Vercel
├── data/                           # Dataset skripsi & bidang konsentrasi dosen
├── .gitignore                      # Mengabaikan venv/, node_modules/, dist/
└── README.md
```

---

## 💻 Menjalankan Secara Lokal

### 1. Backend (Terminal 1)
```bash
cd backend
source venv/bin/activate
python app.py
```
> Server API akan aktif pada `http://127.0.0.1:5005`.

### 2. Frontend (Terminal 2)
```bash
cd frontend
npm install
npm run dev
```
> Buka browser pada `http://localhost:5173`.

---

## 🚀 Panduan Hosting (Deploy Online)

### Langkah 1: Repository GitHub
Repository sudah aktif dan siap diakses di:
👉 **[https://github.com/vanesgociardi/Sistem-Rekomendasi-Dosen-Pembimbing-Sistem-Informasi-UNAND](https://github.com/vanesgociardi/Sistem-Rekomendasi-Dosen-Pembimbing-Sistem-Informasi-UNAND)**

### Langkah 2: Deploy Backend di Render.com
1. Masuk ke [dashboard.render.com](https://dashboard.render.com).
2. Klik **New +** $\to$ pilih **Web Service**.
3. Hubungkan repository GitHub Anda.
4. Isi konfigurasi berikut:
   - **Name**: `rekomendasi-dosen-unand-api` (bebas)
   - **Root Directory**: `backend`
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --workers 2 --threads 2 --timeout 120`
   - **Instance Type**: `Free`
5. Klik **Create Web Service**. Tunggu beberapa menit hingga status menjadi **Live**.
6. Salin URL backend yang diberikan (misalnya: `https://rekomendasi-dosen-unand-api.onrender.com`).

### Langkah 3: Deploy Frontend di Vercel
1. Masuk ke [vercel.com](https://vercel.com) dan login dengan akun GitHub Anda.
2. Klik **Add New...** $\to$ pilih **Project**.
3. Pilih repository GitHub Anda.
4. Di bagian **Configure Project**:
   - **Root Directory**: Klik *Edit*, pilih folder `frontend`.
   - **Framework Preset**: `Vite` (terdeteksi otomatis).
   - Buka bagian **Environment Variables**, tambahkan:
     - **Key**: `VITE_API_BASE_URL`
     - **Value**: Masukkan URL backend Render Anda (contoh: `https://rekomendasi-dosen-unand-api.onrender.com` tanpa tanda garis miring di akhir).
5. Klik **Deploy**.
6. Dalam waktu $\approx 30$ detik, website Anda sudah aktif secara global dengan URL Vercel (contoh: `https://rekomendasi-dosen-unand.vercel.app`)!
