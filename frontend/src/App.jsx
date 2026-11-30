import React, { useState, useEffect, useRef } from 'react';
import './App.css';

// Konfigurasi endpoint API Backend (mendukung Environment Variable Vercel & fallback lokal)
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5005';

// Komponen Avatar Dosen dengan penyesuaian posisi wajah (object-top) dan fallback inisial
const LecturerAvatar = ({ src, name, size = 'w-16 h-16' }) => {
  const [imgError, setImgError] = useState(false);

  // Ambil inisial nama dosen (misal: "Ricky Akbar, M.Kom." -> "RA")
  const getInitials = (fullName) => {
    if (!fullName) return 'DS';
    const clean = fullName
      .replace(/Prof\.|Dr\.|Eng\.|Ph\.D\.|M\.Kom\.|M\.T\.|M\.Sc\.|M\.Eng\.|S\.Pd\./gi, '')
      .trim();
    const parts = clean.split(/\s+/).filter(Boolean);
    if (parts.length >= 2) {
      return (parts[0][0] + parts[1][0]).toUpperCase();
    }
    return (parts[0] ? parts[0].substring(0, 2) : 'DS').toUpperCase();
  };

  if (!src || imgError) {
    return (
      <div
        className={`${size} rounded-full bg-gradient-to-br from-primary-container to-secondary flex items-center justify-center text-white font-bold font-title-md shrink-0 shadow-sm border-2 border-white`}
      >
        <span>{getInitials(name)}</span>
      </div>
    );
  }

  return (
    <div className={`${size} rounded-full overflow-hidden shrink-0 shadow-sm border-2 border-white bg-surface-container relative`}>
      <img
        src={src}
        alt={name}
        onError={() => setImgError(true)}
        className="w-full h-full object-cover object-top"
        style={{ objectPosition: 'center 15%' }}
        loading="lazy"
      />
    </div>
  );
};

export default function App() {
  const [activeTab, setActiveTab] = useState('beranda');
  const [inputTitle, setInputTitle] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  // State untuk katalog dosen
  const [lecturers, setLecturers] = useState([]);
  const [lecturersLoading, setLecturersLoading] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('all');

  const resultsRef = useRef(null);

  // Ambil daftar dosen pada awal render
  useEffect(() => {
    fetchLecturers();
  }, []);

  const fetchLecturers = async () => {
    setLecturersLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/api/lecturers`);
      if (res.ok) {
        const json = await res.json();
        if (json.success && json.data) {
          setLecturers(json.data);
        }
      }
    } catch (err) {
      console.warn('Gagal memuat daftar dosen:', err);
    } finally {
      setLecturersLoading(false);
    }
  };

  const handleRecommendSubmit = async (e, customQuery) => {
    if (e) e.preventDefault();
    const query = (typeof customQuery === 'string' ? customQuery : inputTitle).trim();
    if (!query) {
      setError('Silakan masukkan draf judul tugas akhir terlebih dahulu.');
      return;
    }

    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/recommend`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          judul: query,
          top: 3,
        }),
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || 'Terjadi kesalahan pada server.');
      }

      setResult(data);

      // Smooth scroll ke hasil rekomendasi
      setTimeout(() => {
        if (resultsRef.current) {
          resultsRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 100);
    } catch (err) {
      setError(err.message || 'Gagal menghubungi server. Pastikan backend aktif.');
    } finally {
      setIsLoading(false);
    }
  };

  const sampleTitles = [
    {
      label: 'Business Intelligence & Power BI',
      title: 'Penerapan Business Intelligence untuk Visualisasi Data Penjualan Menggunakan Power BI',
      isTest: false,
    },
    {
      label: 'Sistem Informasi Geografis (GIS)',
      title: 'Sistem Informasi Geografis Pemetaan Objek Wisata Berbasis Web',
      isTest: false,
    },
    {
      label: 'Data Mining (K-Means)',
      title: 'Penerapan Data Mining Menggunakan Algoritma K-Means untuk Segmentasi Pelanggan',
      isTest: false,
    },
    {
      label: 'Sistem Pendukung Keputusan (SPK)',
      title: 'Sistem Pendukung Keputusan Penerima Beasiswa dengan Metode TOPSIS',
      isTest: false,
    },
    {
      label: 'Uji Non-SI (Pertanian Murni)',
      title: 'Pengaruh Pupuk Kandang terhadap Pertumbuhan Tanaman Cabai',
      isTest: true,
    },
    {
      label: 'Uji Non-SI (Kedokteran Murni)',
      title: 'Pemberian Antibiotik Amoksisilin pada Pasien Infeksi Saluran Pernapasan',
      isTest: true,
    },
    {
      label: 'Uji Teks Acak (Gibberish)',
      title: 'asdfghjkl zxcvbnm qwertyuiop',
      isTest: true,
    },
    {
      label: 'Uji Input Terlalu Pendek',
      title: 'tes skripsi',
      isTest: true,
    },
  ];

  // Filter daftar dosen
  const filteredLecturers = lecturers.filter((d) => {
    const q = searchQuery.toLowerCase();
    const matchQuery =
      d.nama_dosen.toLowerCase().includes(q) ||
      (d.nip && d.nip.includes(q)) ||
      (d.bidang_konsentrasi && d.bidang_konsentrasi.toLowerCase().includes(q)) ||
      (d.kata_kunci && d.kata_kunci.toLowerCase().includes(q));

    if (!matchQuery) return false;

    if (selectedCategory === 'all') return true;
    if (selectedCategory === 'gis')
      return d.bidang_konsentrasi.toLowerCase().includes('gis') || d.bidang_konsentrasi.toLowerCase().includes('geografis');
    if (selectedCategory === 'bi')
      return d.bidang_konsentrasi.toLowerCase().includes('business intelligence') || d.bidang_konsentrasi.toLowerCase().includes('data warehouse');
    if (selectedCategory === 'ds')
      return d.bidang_konsentrasi.toLowerCase().includes('data science') || d.bidang_konsentrasi.toLowerCase().includes('machine learning');
    if (selectedCategory === 'se')
      return d.bidang_konsentrasi.toLowerCase().includes('software') || d.bidang_konsentrasi.toLowerCase().includes('web') || d.bidang_konsentrasi.toLowerCase().includes('mobile');
    if (selectedCategory === 'dss')
      return d.bidang_konsentrasi.toLowerCase().includes('keputusan') || d.bidang_konsentrasi.toLowerCase().includes('decision support');

    return true;
  });

  return (
    <div className="min-h-screen flex flex-col bg-background font-body-md text-on-background">
      {/* 1. Header / Navbar */}
      <header className="fixed top-0 w-full z-50 bg-surface-container-lowest border-b border-outline-variant shadow-sm backdrop-blur-md">
        <div className="h-16 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <img
              alt="Logo DSI UNAND"
              className="h-9 w-auto object-contain"
              src="https://si.fti.unand.ac.id/images/Logo/dsi5.png"
              onError={(e) => {
                e.target.src =
                  'https://lh3.googleusercontent.com/aida-public/AB6AXuD-fbUMtJUy5XO9J1zibGNhOYGQ2vvN48UjXbetKXX0j4b1Zf0k2HHX79BDsPrFivMNR61mBTD4HD9Qdiwuc3E_9AAnDhXxHIEEKdWIaI7CqdUrzR_u38gM2XiBMMdEhOk1wMxrf6_1XnFVobTplpjaxVa_ITSHmhZp6hkIqxlkW9-aQq33_MSP2pPH_AbWDh6VsS1pgBra7R0hfJwGEK-ZSeHzxecD8VWYDCxDMTgx';
              }}
            />
            <div className="hidden sm:block">
              <span className="font-title-md text-title-md font-bold text-on-surface tracking-tight">
                Departemen Sistem Informasi
              </span>
              <span className="block text-[11px] text-on-surface-variant font-medium">
                Fakultas Teknologi Informasi • Universitas Andalas
              </span>
            </div>
          </div>

          {/* Navigation Links: Hanya Beranda & Daftar Dosen */}
          <nav className="flex items-center gap-1 sm:gap-2">
            <button
              onClick={() => setActiveTab('beranda')}
              className={`px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                activeTab === 'beranda'
                  ? 'bg-primary text-white shadow-sm'
                  : 'text-on-surface-variant hover:text-primary hover:bg-surface-container'
              }`}
            >
              Beranda
            </button>
            <button
              onClick={() => setActiveTab('dosen')}
              className={`px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                activeTab === 'dosen'
                  ? 'bg-primary text-white shadow-sm'
                  : 'text-on-surface-variant hover:text-primary hover:bg-surface-container'
              }`}
            >
              Daftar Dosen
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 pt-20 pb-12 w-full">
        {/* ================= TAB 1: BERANDA (REKOMENDASI) ================= */}
        {activeTab === 'beranda' && (
          <div className="max-w-4xl w-full mx-auto px-4 sm:px-6">
            {/* Form Section */}
            <section className="bg-surface-container-lowest rounded-2xl shadow-sm border border-outline-variant/60 p-6 sm:p-8 mb-8 mt-2">
              <div className="text-center mb-6">
                <span className="font-label-sm text-label-sm uppercase tracking-wider text-primary bg-primary-fixed px-3.5 py-1 rounded-full inline-block mb-3 font-semibold">
                  Sistem Informasi • Universitas Andalas
                </span>
                <h1 className="font-headline-md text-headline-md font-bold text-on-surface mb-2">
                  Rekomendasi Dosen Pembimbing Tugas Akhir
                </h1>
                <p className="font-body-md text-body-md text-on-surface-variant max-w-2xl mx-auto leading-relaxed">
                  Temukan dosen pembimbing yang paling sesuai dengan topik dan bidang penelitian tugas akhir Anda
                  berdasarkan kesesuaian bidang keahlian serta riwayat publikasi dosen.
                </p>
              </div>

              {/* Form Input */}
              <form onSubmit={handleRecommendSubmit} className="space-y-4">
                <div>
                  <div className="flex justify-between items-center mb-1.5">
                    <label htmlFor="judul-ta" className="font-title-md text-sm font-semibold text-on-surface">
                      Judul Tugas Akhir
                    </label>
                    <span className="text-[12px] text-on-surface-variant">
                      {inputTitle.length} karakter
                    </span>
                  </div>
                  <textarea
                    id="judul-ta"
                    rows={4}
                    value={inputTitle}
                    onChange={(e) => setInputTitle(e.target.value)}
                    placeholder="Contoh: Penerapan Algoritma K-Means untuk Segmentasi Data Pelanggan pada E-Commerce..."
                    className="w-full p-4 rounded-xl border border-outline-variant bg-surface text-on-surface font-body-md focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent transition-all shadow-inner placeholder:text-outline"
                  />
                </div>

                {/* Quick Sample Chips */}
                <div>
                  <div className="text-[12px] font-medium text-on-surface-variant mb-2">
                    Coba contoh judul atau uji validasi sistem:
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {sampleTitles.map((s, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => {
                          setInputTitle(s.title);
                          setError(null);
                        }}
                        className={`text-[12px] px-2.5 py-1 rounded-lg transition-colors text-left flex items-center gap-1.5 ${
                          s.isTest
                            ? 'bg-[#FEF3C7]/70 hover:bg-[#FEF3C7] text-[#92400E] border border-[#FCD34D]/70'
                            : 'bg-surface-container hover:bg-surface-container-high text-on-surface-variant hover:text-primary'
                        }`}
                      >
                        {s.isTest && <span className="material-symbols-outlined text-[13px]">tune</span>}
                        {s.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Error Banner */}
                {error && (
                  <div className="p-3.5 rounded-xl bg-error-container text-on-error-container text-sm flex items-center gap-2">
                    <span className="material-symbols-outlined text-[20px] shrink-0">error</span>
                    <span>{error}</span>
                  </div>
                )}

                {/* Submit Button */}
                <div className="pt-2">
                  <button
                    type="submit"
                    disabled={isLoading}
                    className="w-full py-3.5 px-6 rounded-xl bg-primary hover:bg-primary/90 text-white font-title-md font-semibold flex items-center justify-center gap-2 shadow-md hover:shadow-lg transition-all disabled:opacity-60 disabled:cursor-not-allowed"
                  >
                    {isLoading ? (
                      <>
                        <span className="material-symbols-outlined text-[20px] animate-spin-slow">
                          progress_activity
                        </span>
                        <span>Menganalisis Judul...</span>
                      </>
                    ) : (
                      <>
                        <span className="material-symbols-outlined text-[20px]">search</span>
                        <span>Cari Rekomendasi Dosen Pembimbing</span>
                      </>
                    )}
                  </button>
                </div>
              </form>
            </section>

            {/* Results Section */}
            {result && (
              <div ref={resultsRef} className="space-y-6 animate-fade-in">
                {!result.is_valid ? (
                  /* ================= KARTU HASIL VALIDASI GAGAL / OUT OF SCOPE ================= */
                  <div className="bg-surface-container-lowest rounded-2xl shadow-sm border border-amber-300 overflow-hidden animate-fade-in">
                    {/* Header Peringatan Validasi */}
                    <div className="bg-[#FFF7ED] p-6 sm:p-7 border-b border-amber-200">
                      <div className="flex items-start gap-4">
                        <div className="w-12 h-12 rounded-xl bg-[#FFEDD5] text-[#EA580C] flex items-center justify-center shrink-0 shadow-xs">
                          <span className="material-symbols-outlined text-[28px]">
                            {result.error_type === 'TOO_SHORT'
                              ? 'short_text'
                              : result.error_type === 'GIBBERISH'
                              ? 'spellcheck'
                              : result.error_type === 'TOO_GENERIC'
                              ? 'manage_search'
                              : result.error_type === 'NO_CONTENT_WORDS'
                              ? 'text_fields'
                              : 'domain_disabled'}
                          </span>
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#FFEDD5] text-[#9A3412] text-xs font-semibold mb-2">
                            <span className="material-symbols-outlined text-[14px]">warning</span>
                            <span>
                              {result.error_type === 'OUT_OF_SCOPE'
                                ? 'Topik Di Luar Cakupan SI'
                                : result.error_type === 'TOO_SHORT'
                                ? 'Input Terlalu Pendek'
                                : result.error_type === 'GIBBERISH'
                                ? 'Teks Acak Terdeteksi'
                                : result.error_type === 'TOO_GENERIC'
                                ? 'Judul Terlalu Umum'
                                : 'Input Tidak Memenuhi Kriteria'}
                            </span>
                          </div>
                          <h3 className="font-title-lg text-title-lg font-bold text-[#9A3412] mb-1.5 leading-snug">
                            {result.message}
                          </h3>
                          <p className="text-[#C2410C] text-[14px] leading-relaxed">
                            {result.detail}
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Panduan & Saran Perbaikan */}
                    <div className="p-6 sm:p-7 bg-surface space-y-5">
                      <div className="p-4 rounded-xl bg-surface-container-low border border-outline-variant/60">
                        <div className="flex items-start gap-3">
                          <span className="material-symbols-outlined text-[22px] text-primary shrink-0 mt-0.5">
                            lightbulb
                          </span>
                          <div>
                            <h4 className="font-semibold text-sm text-on-surface mb-1">
                              Saran Perbaikan Judul:
                            </h4>
                            <p className="text-sm text-on-surface-variant leading-relaxed">
                              {result.suggestion}
                            </p>
                          </div>
                        </div>
                      </div>

                      {/* Tombol Contoh Judul Relevan yang Bisa Langsung Dicoba */}
                      <div>
                        <div className="text-xs font-semibold text-on-surface-variant uppercase tracking-wider mb-2.5">
                          Atau klik salah satu contoh draf judul relevan di bawah ini:
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                          {[
                            {
                              label: 'Business Intelligence & Power BI',
                              title: 'Penerapan Business Intelligence untuk Visualisasi Data Penjualan Menggunakan Power BI',
                            },
                            {
                              label: 'Sistem Informasi Geografis (GIS)',
                              title: 'Sistem Informasi Geografis Pemetaan Objek Wisata Berbasis Web',
                            },
                            {
                              label: 'Data Mining & Analisis Pelanggan',
                              title: 'Penerapan Data Mining Menggunakan Algoritma K-Means untuk Segmentasi Pelanggan',
                            },
                            {
                              label: 'Sistem Pendukung Keputusan (SPK)',
                              title: 'Sistem Pendukung Keputusan Penerima Beasiswa dengan Metode TOPSIS',
                            },
                          ].map((item, idx) => (
                            <button
                              key={idx}
                              type="button"
                              onClick={() => {
                                setInputTitle(item.title);
                                setError(null);
                                handleRecommendSubmit(null, item.title);
                              }}
                              className="text-left p-3 rounded-xl bg-surface-container hover:bg-primary-fixed hover:text-primary transition-all border border-outline-variant/50 group"
                            >
                              <div className="text-xs font-semibold text-primary mb-1 flex items-center justify-between">
                                <span>{item.label}</span>
                                <span className="material-symbols-outlined text-[16px] group-hover:translate-x-0.5 transition-transform">
                                  arrow_forward
                                </span>
                              </div>
                              <div className="text-[12px] text-on-surface-variant line-clamp-1">
                                {item.title}
                              </div>
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                ) : (
                  /* ================= KARTU REKOMENDASI VALID (TOP 3 DOSEN) ================= */
                  <>
                    <div className="pb-2 border-b border-outline-variant flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div>
                        <h2 className="font-title-lg text-title-lg font-bold text-on-surface">
                          Top 3 Rekomendasi Dosen Pembimbing
                        </h2>
                        <p className="font-body-sm text-body-sm text-on-surface-variant mt-0.5">
                          Dosen dengan tingkat kecocokan tertinggi berdasarkan riwayat publikasi dan bimbingan tugas akhir.
                        </p>
                      </div>
                      <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200 text-xs font-medium self-start sm:self-auto">
                        <span className="material-symbols-outlined text-[16px] text-emerald-600">verified</span>
                        Topik Valid Sistem Informasi
                      </span>
                    </div>

                    {/* Cards Grid */}
                    <div className="space-y-4">
                      {result.recommendations && result.recommendations.length > 0 ? (
                        result.recommendations.map((rec) => {
                          // Hitung persentase kecocokan (0 - 100%)
                          const matchPercent = Math.min(100, Math.max(0, Math.round(rec.cosine_score * 100)));

                          return (
                            <article
                              key={rec.peringkat}
                              className="bg-surface-container-lowest rounded-2xl shadow-sm hover:shadow-md transition-shadow border border-outline-variant/60 p-6 relative overflow-hidden"
                            >
                              {/* Top Bar Indicators */}
                              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                                <div className="flex items-center gap-2">
                                  <span
                                    className={`inline-flex items-center gap-1 px-3 py-1 rounded-full font-label-md text-label-md font-semibold ${
                                      rec.peringkat === 1
                                        ? 'bg-[#FEF3C7] text-[#92400E] border border-[#FCD34D]'
                                        : rec.peringkat === 2
                                        ? 'bg-surface-container-high text-on-surface'
                                        : 'bg-surface-container text-on-surface-variant'
                                    }`}
                                  >
                                    <span className="material-symbols-outlined text-[16px]">
                                      {rec.peringkat === 1 ? 'workspace_premium' : 'military_tech'}
                                    </span>
                                    Rekomendasi #{rec.peringkat}
                                  </span>
                                </div>

                                {/* Skor Kecocokan dalam Bentuk Persen */}
                                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-primary-fixed/40 text-on-surface font-label-md text-label-md border border-primary-container/20">
                                  <span className="material-symbols-outlined text-[16px] text-primary">
                                    check_circle
                                  </span>
                                  Kecocokan: <strong className="font-bold text-primary">{matchPercent}%</strong>
                                </span>
                              </div>

                              {/* Lecturer Profile Info */}
                              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4">
                                <div className="flex items-center gap-4 min-w-0">
                                  <LecturerAvatar src={rec.foto_url} name={rec.nama_dosen} size="w-16 h-16" />
                                  <div className="min-w-0">
                                    <h3 className="font-title-lg text-title-lg font-bold text-on-surface truncate">
                                      {rec.nama_dosen}
                                    </h3>
                                    <div className="mt-1 flex flex-wrap items-center gap-1.5">
                                      <span className="inline-block px-2.5 py-0.5 rounded-md bg-surface-container text-on-surface-variant text-[12px] font-medium">
                                        {rec.bidang_konsentrasi}
                                      </span>
                                    </div>
                                  </div>
                                </div>

                                {/* External Academic Links: Hanya Google Scholar */}
                                <div className="flex items-center gap-2 shrink-0">
                                  {rec.scholar_url && (
                                    <a
                                      href={rec.scholar_url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-surface-container-low hover:bg-surface-container text-on-surface text-xs font-semibold transition-colors border border-outline-variant/40"
                                    >
                                      <span className="material-symbols-outlined text-[16px] text-primary">
                                        school
                                      </span>
                                      <span>Google Scholar</span>
                                    </a>
                                  )}
                                </div>
                              </div>

                              {/* Most Similar Document Card */}
                              <div className="bg-[#FFF7ED]/70 rounded-xl p-4 border border-[#FDBA74]/30">
                                <div className="font-label-sm text-[11px] uppercase tracking-wider text-secondary font-bold mb-1 flex items-center gap-1">
                                  <span className="material-symbols-outlined text-[14px]">format_quote</span>
                                  Dokumen / Publikasi Paling Mirip:
                                </div>
                                <p className="font-body-md text-sm text-on-surface leading-snug italic">
                                  "{rec.dokumen_paling_mirip}"
                                </p>
                              </div>
                            </article>
                          );
                        })
                      ) : (
                        <div className="text-center py-8 bg-surface-container-lowest rounded-xl">
                          <p className="text-on-surface-variant">Tidak ada rekomendasi yang ditemukan.</p>
                        </div>
                      )}
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        )}

        {/* ================= TAB 2: DAFTAR DOSEN ================= */}
        {activeTab === 'dosen' && (
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            {/* Header Directory */}
            <div className="text-center max-w-3xl mx-auto mb-8">
              <span className="font-label-sm text-label-sm uppercase tracking-wider text-primary bg-primary-fixed px-3 py-1 rounded-full inline-block mb-3 font-semibold">
                Direktori Akademik
              </span>
              <h1 className="font-headline-md text-headline-md font-bold text-on-surface mb-2">
                Dosen Departemen Sistem Informasi
              </h1>
              <p className="font-body-md text-on-surface-variant">
                Daftar lengkap 17 dosen tetap Departemen Sistem Informasi FTI Universitas Andalas beserta bidang
                konsentrasi dan tautan profil publikasi ilmiah.
              </p>
            </div>

            {/* Search and Filters */}
            <div className="bg-surface-container-lowest rounded-2xl shadow-sm border border-outline-variant/60 p-4 mb-8">
              <div className="flex flex-col md:flex-row gap-3">
                <div className="relative flex-1">
                  <span className="material-symbols-outlined absolute left-3.5 top-1/2 -translate-y-1/2 text-outline text-[20px]">
                    search
                  </span>
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Cari nama dosen, NIP, atau kata kunci bidang keahlian..."
                    className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-surface border border-outline-variant text-on-surface text-sm focus:outline-none focus:ring-2 focus:ring-primary"
                  />
                  {searchQuery && (
                    <button
                      onClick={() => setSearchQuery('')}
                      className="absolute right-3 top-1/2 -translate-y-1/2 text-outline hover:text-on-surface text-xs"
                    >
                      ✕
                    </button>
                  )}
                </div>

                {/* Filter Categories */}
                <div className="flex flex-wrap gap-1.5 items-center">
                  {[
                    { id: 'all', label: 'Semua Bidang' },
                    { id: 'gis', label: 'GIS & Spasial' },
                    { id: 'bi', label: 'BI & Analytics' },
                    { id: 'ds', label: 'Data Science & AI' },
                    { id: 'se', label: 'Software / Web / Mobile' },
                    { id: 'dss', label: 'SPK / DSS' },
                  ].map((cat) => (
                    <button
                      key={cat.id}
                      onClick={() => setSelectedCategory(cat.id)}
                      className={`text-xs px-3 py-2 rounded-lg font-medium transition-colors ${
                        selectedCategory === cat.id
                          ? 'bg-primary text-white shadow-sm'
                          : 'bg-surface hover:bg-surface-container text-on-surface-variant'
                      }`}
                    >
                      {cat.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Lecturers Grid */}
            {lecturersLoading ? (
              <div className="text-center py-12">
                <span className="material-symbols-outlined text-[32px] text-primary animate-spin-slow">
                  progress_activity
                </span>
                <p className="text-sm text-on-surface-variant mt-2">Memuat direktori dosen...</p>
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                {filteredLecturers.map((d) => (
                  <article
                    key={d.id}
                    className="bg-surface-container-lowest rounded-2xl shadow-sm hover:shadow-md transition-all border border-outline-variant/60 p-5 flex flex-col justify-between relative overflow-hidden group"
                  >
                    <div className="absolute top-0 left-0 w-full h-1 bg-primary-container" />

                    <div>
                      {/* Avatar & Names (Dengan object-top & framing wajah tepat) */}
                      <div className="flex items-start gap-4 mb-3">
                        <LecturerAvatar src={d.foto_url} name={d.nama_dosen} size="w-14 h-14" />
                        <div className="min-w-0">
                          <h3 className="font-title-md font-bold text-on-surface leading-snug group-hover:text-primary transition-colors">
                            {d.nama_dosen}
                          </h3>
                          <p className="text-[11px] text-on-surface-variant mt-0.5">
                            NIP: {d.nip || '-'}
                          </p>
                        </div>
                      </div>

                      {/* Bidang Konsentrasi */}
                      <div className="mb-3">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-secondary block mb-1">
                          Bidang Konsentrasi
                        </span>
                        <p className="text-xs text-on-surface line-clamp-2 leading-relaxed">
                          {d.bidang_konsentrasi}
                        </p>
                      </div>

                      {/* Kata Kunci */}
                      <div className="mb-4">
                        <span className="text-[10px] font-bold uppercase tracking-wider text-on-surface-variant block mb-1">
                          Kata Kunci Riset
                        </span>
                        <div className="flex flex-wrap gap-1">
                          {d.kata_kunci
                            ? d.kata_kunci
                                .split(',')
                                .slice(0, 3)
                                .map((k, i) => (
                                  <span
                                    key={i}
                                    className="text-[10px] bg-surface-container px-2 py-0.5 rounded text-on-surface-variant font-medium"
                                  >
                                    {k.trim()}
                                  </span>
                                ))
                            : null}
                        </div>
                      </div>
                    </div>

                    {/* External Buttons: Hapus SINTA, simpan Google Scholar & Profil Resmi */}
                    <div className="pt-3 border-t border-outline-variant/50 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        {d.scholar_url && (
                          <a
                            href={d.scholar_url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-surface text-on-surface text-[11px] font-semibold hover:bg-surface-container transition-colors border border-outline-variant/30"
                          >
                            <span className="material-symbols-outlined text-[15px] text-primary">school</span>
                            Google Scholar
                          </a>
                        )}
                      </div>

                      {d.profil_url && (
                        <a
                          href={d.profil_url}
                          target="_blank"
                          rel="noreferrer"
                          className="text-[11px] font-medium text-primary hover:underline flex items-center gap-0.5"
                        >
                          Profil <span className="material-symbols-outlined text-[13px]">open_in_new</span>
                        </a>
                      )}
                    </div>
                  </article>
                ))}
              </div>
            )}
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="w-full bg-surface-container-lowest border-t border-outline-variant py-6 mt-auto">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center">
          <p className="font-body-sm text-body-sm text-on-surface-variant">
            © Departemen Sistem Informasi, Fakultas Teknologi Informasi — Universitas Andalas
          </p>
          <p className="text-[11px] text-outline mt-1">
            Sistem Rekomendasi Dosen Pembimbing Tugas Akhir
          </p>
        </div>
      </footer>
    </div>
  );
}
