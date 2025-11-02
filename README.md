# Aplikasi Web Prediksi Ketepatan Pengiriman

Aplikasi web Flask untuk memprediksi ketepatan waktu pengiriman menggunakan Machine Learning dengan Random Forest Classifier.

## Fitur

### Halaman Utama (Formulir Input)
- **Formulir Input**: Formulir lengkap untuk input semua fitur yang diperlukan
- **Prediksi Real-time**: Prediksi ketepatan pengiriman dengan probabilitas
- **Navigasi**: Tombol untuk mengakses halaman visualisasi dan analisis

### Halaman Visualisasi & Analisis
- **Visualisasi Interaktif**: Grafik-grafik interaktif menggunakan Plotly:
  - Distribusi Ketepatan Waktu Pengiriman
  - Distribusi Pesanan per Warehouse Block
  - Distribusi Mode of Shipment
  - Distribusi Customer Rating
  - Heatmap Korelasi antar Fitur
  - Feature Importance dari Model

## Instalasi

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Pastikan file `DataCustomer.csv` ada di folder yang sama dengan `app.py`

3. Jalankan aplikasi:
```bash
python app.py
```

4. Buka browser dan akses: `http://localhost:5000`

## Struktur File

- `app.py` - Aplikasi Flask utama dengan routing
- `templates/index.html` - Halaman utama dengan formulir input data
- `templates/analytics.html` - Halaman visualisasi data dan analisis
- `requirements.txt` - Dependencies Python
- `DataCustomer.csv` - Dataset training
- `model_rf.pkl` - Model yang sudah ditrain (akan dibuat otomatis jika belum ada)

## Struktur Halaman

### 1. Halaman Utama (`/`)
- Formulir input untuk semua fitur dataset
- Tombol prediksi untuk mendapatkan hasil prediksi
- Tombol navigasi ke halaman visualisasi & analisis

### 2. Halaman Visualisasi & Analisis (`/analytics`)
- Semua grafik interaktif dan analisis data
- Navigasi kembali ke halaman utama

## Penggunaan

1. **Prediksi**:
   - Akses halaman utama (`http://localhost:5000`)
   - Isi formulir dengan data yang ingin diprediksi
   - Klik tombol "Prediksi Ketepatan Pengiriman"
   - Hasil prediksi akan muncul dengan probabilitas untuk setiap kelas

2. **Visualisasi & Analisis**:
   - Klik tombol "Lihat Visualisasi & Analisis" di halaman utama, atau
   - Akses langsung `http://localhost:5000/analytics`
   - Lihat semua grafik interaktif untuk analisis lebih lanjut

## Deployment ke Railway

Aplikasi ini sudah siap untuk di-deploy ke Railway. Berikut langkah-langkahnya:

1. **Buat Akun di Railway**: Kunjungi [railway.app](https://railway.app) dan buat akun
2. **Install Railway CLI** (opsional):
   ```bash
   npm install -g @railway/cli
   ```
3. **Deploy via GitHub**:
   - Push code ke repository GitHub
   - Di Railway dashboard, pilih "New Project" → "Deploy from GitHub repo"
   - Pilih repository Anda
   - Railway akan otomatis detect dan deploy aplikasi
4. **Deploy via Railway CLI**:
   ```bash
   railway login
   railway init
   railway up
   ```
5. **Set Environment Variables** (jika diperlukan)
6. Aplikasi akan otomatis deploy dan dapat diakses melalui URL yang diberikan Railway

**Catatan**: Pastikan file `DataCustomer.csv` sudah ada di repository karena model akan dibuat otomatis saat aplikasi pertama kali dijalankan.

