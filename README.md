# Implementasi Digital Signal Processing untuk Analisis dan Identifikasi Kondisi Kerusakan Bearing

## Deskripsi Proyek

Proyek ini merupakan implementasi Digital Signal Processing (DSP) untuk menganalisis karakteristik sinyal getaran pada bearing menggunakan dataset Case Western Reserve University (CWRU). Pengolahan dilakukan melalui analisis domain waktu, domain frekuensi, Fast Fourier Transform (FFT), Welch Power Spectral Density (PSD), Envelope Analysis, serta ekstraksi dan perbandingan fitur untuk mengidentifikasi karakteristik empat kondisi bearing, yaitu Normal, Inner Race Fault, Ball Fault, dan Outer Race Fault.

Hasil pengolahan digunakan untuk memahami perbedaan karakteristik sinyal pada setiap kondisi bearing dan diimplementasikan dalam aplikasi Bearing Vibration Analyzer (BVA).

## Tujuan Proyek

1. Mengolah dan menganalisis sinyal getaran bearing menggunakan metode Digital Signal Processing.
2. Mengidentifikasi karakteristik sinyal berdasarkan domain waktu dan frekuensi.
3. Menghitung dan menganalisis frekuensi karakteristik bearing.
4. Membandingkan fitur sinyal pada empat kondisi bearing.
5. Mengimplementasikan hasil analisis ke dalam aplikasi Bearing Vibration Analyzer.

## Dataset Penelitian

Dataset yang digunakan berasal dari Case Western Reserve University (CWRU) Bearing Data Center dengan empat kondisi bearing:

- Normal
- Inner Race Fault
- Ball Fault
- Outer Race Fault

Format data yang digunakan adalah MATLAB (.mat).

## Metode Pengolahan Sinyal

Metode yang diterapkan dalam proyek ini meliputi:

- Validasi dan preprocessing dataset.
- Analisis statistik domain waktu.
- Visualisasi waveform.
- Fast Fourier Transform (FFT).
- Welch Power Spectral Density (PSD).
- Perhitungan frekuensi karakteristik FTF, BPFO, BSF, dan BPFI.
- Analisis harmonik.
- Envelope Analysis.
- Feature Extraction dan perbandingan fitur.
- Interpretasi karakteristik kondisi bearing.

## Struktur Repository

- **Tahap 1**: Pembacaan dan pengolahan awal sinyal getaran.
- **Tahap 2 Validasi Dataset**: Pemeriksaan dan validasi dataset.
- **Tahap 3**: Analisis domain waktu, FFT, Welch PSD, frekuensi karakteristik, dan harmonik.
- **Tahap 4**: Pengujian dan evaluasi hasil analisis.
- **Tahap 5**: Analisis lanjutan dan identifikasi kondisi bearing.
- **Tahap Tambahan**: Pengembangan menggunakan Machine Learning.
- **BVA.py**: Program aplikasi Bearing Vibration Analyzer.
- **File CSV**: Hasil perhitungan, ekstraksi fitur, dan analisis.
- **File PNG**: Visualisasi hasil pengolahan sinyal.

## Perangkat dan Pustaka

Proyek dikembangkan menggunakan Python dengan beberapa pustaka:

- NumPy
- Pandas
- SciPy
- Matplotlib
- OpenPyXL
- Tkinter

## Cara Menjalankan Aplikasi

Instal pustaka yang diperlukan:

```bash
pip install numpy pandas matplotlib scipy openpyxl
```

Jalankan program aplikasi:

```bash
python "BVA (3).py"
```

Dataset MATLAB (.mat) perlu disiapkan secara terpisah sebelum menjalankan analisis.

## Hasil Proyek

Hasil proyek berupa visualisasi sinyal domain waktu, spektrum FFT, Welch PSD, Envelope Analysis, tabel ekstraksi fitur, perbandingan karakteristik empat kondisi bearing, serta aplikasi Bearing Vibration Analyzer.

## Pengembangan Tambahan

Proyek juga mencakup pengembangan tambahan menggunakan Machine Learning untuk mendukung analisis karakteristik dan pengelompokan kondisi bearing.

---

**Proyek Akhir Mata Kuliah Pengolahan Sinyal Digital (PSD)**
