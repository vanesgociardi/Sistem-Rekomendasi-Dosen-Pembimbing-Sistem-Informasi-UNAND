#!/usr/bin/env python3
"""
app.py
REST API Flask untuk Sistem Rekomendasi Dosen Pembimbing Tugas Akhir
Departemen Sistem Informasi, Fakultas Teknologi Informasi, Universitas Andalas.
"""

import os
import sys
import json
from flask import Flask, request, jsonify
from flask_cors import CORS

# Tambahkan direktori backend ke sys.path agar impor model_engine selalu berhasil
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from model_engine import RecommendationEngine
except ImportError:
    from backend.model_engine import RecommendationEngine

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Aktifkan CORS untuk seluruh route agar frontend Vite (http://localhost:5173 atau port lain) dapat mengakses API
CORS(app, resources={r"/api/*": {"origins": "*"}, r"/*": {"origins": "*"}})

# Inisialisasi engine rekomendasi
engine = RecommendationEngine.get_instance()

# Path file metadata dosen
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METADATA_PATH = os.path.join(BASE_DIR, 'lecturers_metadata.json')


@app.route('/', methods=['GET'])
@app.route('/api/health', methods=['GET'])
def health_check():
    """Endpoint untuk mengecek status kesehatan server dan kesiapan model Machine Learning."""
    return jsonify({
        "status": "online",
        "service": "Sistem Rekomendasi Dosen Pembimbing TA - DSI UNAND API",
        "model_ready": engine.is_ready,
        "total_dosen": len(engine.dosen_list) if engine.is_ready and engine.dosen_list else 17,
        "batas_cakupan": engine.batas_cakupan if engine.is_ready else 0.217
    }), 200


@app.route('/api/recommend', methods=['POST'])
def recommend():
    """
    Endpoint utama untuk rekomendasi dosen pembimbing dengan validasi input bertingkat.
    Payload: {"judul": "string", "top": 3 (opsional, default 3)}
    """
    if not request.is_json:
        return jsonify({
            "success": False,
            "error": "Request body harus berupa JSON bertipe application/json."
        }), 400

    data = request.get_json()
    if not data or 'judul' not in data:
        return jsonify({
            "success": False,
            "error": "Field 'judul' wajib diisi."
        }), 400

    judul = str(data.get('judul', '')).strip()
    top = data.get('top', 3)
    try:
        top = int(top)
        if top <= 0:
            top = 3
    except (ValueError, TypeError):
        top = 3

    try:
        result = engine.recommend(judul=judul, top=top)
        return jsonify({
            "success": True,
            "judul": result["judul"],
            "is_valid": result.get("is_valid", True),
            "error_type": result.get("error_type"),
            "message": result.get("message"),
            "detail": result.get("detail"),
            "suggestion": result.get("suggestion"),
            "is_out_of_scope": not result.get("is_valid", True),
            "norm": result.get("norm", 0.0),
            "max_score": result.get("max_score", 0.0),
            "batas_cakupan": result.get("batas_cakupan", 0.2218),
            "recommendations": result.get("recommendations", [])
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Terjadi kesalahan saat memproses rekomendasi: {str(e)}"
        }), 500


@app.route('/api/lecturers', methods=['GET'])
def get_lecturers():
    """
    Endpoint untuk mengembalikan daftar seluruh 17 dosen Departemen Sistem Informasi UNAND
    beserta bidang konsentrasi, kata kunci, foto, dan tautan SINTA / Google Scholar.
    """
    try:
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, 'r', encoding='utf-8') as f:
                lecturers = json.load(f)
            return jsonify({
                "success": True,
                "total": len(lecturers),
                "data": lecturers
            }), 200
        else:
            return jsonify({
                "success": False,
                "error": "File metadata dosen tidak ditemukan."
            }), 404
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Gagal membaca data dosen: {str(e)}"
        }), 500


if __name__ == '__main__':
    # Default port 5005 agar tidak konflik dengan port macOS AirPlay (5000) atau servis lain (5001)
    port = int(os.environ.get('PORT', 5005))
    print(f"🚀 Memulai server REST API pada http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
