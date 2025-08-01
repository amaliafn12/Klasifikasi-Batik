# 🎨 Batik Classification System

Sistem klasifikasi batik menggunakan machine learning dengan HOG features dan neural network, berdasarkan kodingan dari notebook `UAS_PDM.ipynb`.

## 📁 File yang Diperlukan

1. **`app_batik.py`** - Aplikasi Streamlit untuk klasifikasi batik
2. **`requirements.txt`** - Dependensi Python (versi fleksibel)
3. **`batik_model.keras`** - Model yang sudah terlatih
4. **`label_encoder.pkl`** - Label encoder
5. **`UAS_PDM.ipynb`** - Notebook asli (untuk referensi)

## 🚀 Cara Penggunaan

### 1. Install Dependensi

```bash
pip install -r requirements.txt
```

Atau install satu per satu:

```bash
pip install tensorflow opencv-python numpy scikit-learn streamlit pillow
```

### 2. Jalankan Aplikasi Streamlit

```bash
streamlit run app_batik.py
```

Aplikasi akan terbuka di browser dengan interface yang user-friendly untuk upload dan prediksi gambar batik.

## 🎮 Fitur Aplikasi

### 📱 Interface Streamlit

- **Upload gambar** - Drag & drop atau klik untuk upload
- **Preview gambar** - Tampilkan gambar yang diupload
- **Prediksi real-time** - Hasil prediksi langsung muncul
- **Probabilitas semua kelas** - Tampilkan confidence untuk setiap jenis batik

### 🔍 Ekstraksi Fitur

- Menggunakan resize dan flatten gambar ke 90x90 pixel
- Menghasilkan 8100 fitur yang sesuai dengan model
- Normalisasi pixel values ke range [0, 1]

### 🧠 Model Neural Network

- Arsitektur: Dense layers dengan Dropout
- Layer 1: 256 neurons + Dropout(0.3)
- Layer 2: 128 neurons + Dropout(0.3)
- Output: Softmax untuk klasifikasi multi-class

### 🎯 Kelas Batik yang Dikenali

- **megamendung**
- **parang**
- **kawung**
- **ceplok**
- **tumpal**

## 📊 Contoh Output

```
🎨 Klasifikasi Batik dengan Deep Learning

Upload gambar batik untuk prediksi jenis batik.

[File Uploader]

Hasil prediksi: megamendung
Confidence: 85.23%

Probabilitas semua kelas:
- megamendung: 85.23%
- parang: 8.45%
- kawung: 3.12%
- ceplok: 2.10%
- tumpal: 1.10%
```

## 🔧 Konfigurasi

### Format Gambar yang Didukung

- JPG
- JPEG
- PNG

### Ukuran Gambar

- Gambar akan otomatis di-resize ke 90x90 pixel
- Aspect ratio akan dipertahankan

## 🔧 Troubleshooting

### Error: "Model tidak dapat dimuat"

- Pastikan file `batik_model.keras` ada di folder yang sama
- Pastikan file `label_encoder.pkl` ada di folder yang sama

### Error: "Module not found"

```bash
pip install tensorflow opencv-python numpy scikit-learn streamlit pillow
```

### Error: "Could not load image"

- Pastikan format gambar: JPG, PNG, JPEG
- Pastikan file gambar tidak rusak

### Error Linter di IDE

Jika IDE menampilkan error linter untuk import TensorFlow:
- **Ini hanya masalah IDE, bukan runtime error**
- Aplikasi akan tetap berjalan dengan normal
- Pastikan TensorFlow sudah terinstall: `pip install tensorflow`
- Restart IDE jika diperlukan

### Error: "Shape input tidak sesuai"

- Pastikan gambar diupload dengan format yang benar
- Coba upload gambar lain
- Pastikan file gambar tidak rusak

## 📝 Keunggulan Versi Ini

- ✅ **Interface user-friendly** - Streamlit web app
- ✅ **Upload gambar mudah** - Drag & drop
- ✅ **Prediksi real-time** - Hasil langsung muncul
- ✅ **Dependensi minimal** - Hanya 6 library utama
- ✅ **Kompatibilitas tinggi** - Bekerja di berbagai sistem
- ✅ **Tidak ada konflik** - Versi fleksibel
- ✅ **Deploy mudah** - Siap untuk Streamlit Cloud
- ✅ **Error handling robust** - Penanganan error yang komprehensif
- ✅ **Validasi input** - Memastikan format dan ukuran yang benar

## 📝 Catatan

- Aplikasi ini menggunakan TensorFlow/Keras untuk neural network
- Feature extraction menggunakan resize dan flatten gambar
- Interface menggunakan Streamlit untuk kemudahan penggunaan
- Model dan encoder sudah terlatih dan siap digunakan
- **Versi fleksibel** - Tidak ada constraint versi yang ketat
- **Error handling lengkap** - Menangani berbagai kemungkinan error

## 🆘 Bantuan

Jika mengalami masalah:

1. Install dependensi: `pip install tensorflow opencv-python numpy scikit-learn streamlit pillow`
2. Jalankan aplikasi: `streamlit run app_batik.py`
3. Pastikan file model ada: `batik_model.keras` dan `label_encoder.pkl`
4. Upload gambar dengan format yang didukung
5. Lihat notebook `UAS_PDM.ipynb` untuk referensi lengkap

## 🌐 Deploy ke Streamlit Cloud

Untuk deploy ke Streamlit Cloud:

1. Push code ke GitHub
2. Connect repository ke Streamlit Cloud
3. Deploy otomatis dengan file yang sudah ada
