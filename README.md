<h1 align="center">Klasifikasi Penyakit Daun Apel</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Google%20Colab-Platform-orange?style=flat&logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/TensorFlow-2.19.0-orange?style=flat&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Hugging%20Face-Models-yellow?style=flat&logo=huggingface&logoColor=white" alt="Hugging Face">
  <img src="https://img.shields.io/badge/scikit--learn-1.6.1-blue?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Pandas-2.2.2-green?style=flat&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/NumPy-2.0.2-blue?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://custom-icon-badges.demolab.com/badge/Matplotlib-3.10.0-blue?style=flat&logo=matplotlib&logoColor=white" alt="Matplotlib">
</p>

## Deskripsi Singkat Proyek

Proyek ini adalah sistem klasifikasi gambar berbasis pembelajaran mendalam (Deep Learning) untuk mendeteksi berbagai jenis penyakit pada daun tanaman apel. Dengan menggunakan arsitektur **Convolutional Neural Network (CNN)** kustom, sistem ini mampu mengklasifikasikan citra daun apel ke dalam 4 kelas kondisi: Kerak Apel (*Apple Scab*), Busuk Hitam (*Black Rot*), Karat Daun Apel (*Cedar Apple Rust*), dan Daun Sehat (*Healthy*). Proyek ini membandingkan kinerja model Baseline CNN dengan model Improved CNN yang menggunakan stabilisasi Batch Normalization dan Dropout untuk mengurangi overfitting. Selain melatih model, proyek ini juga mengonversi model final ke dalam format multi-platform seperti TensorFlow Lite (TFLite) dan TensorFlow.js (TFJS) untuk deployment di perangkat seluler atau web.

## Fitur Utama

- **Klasifikasi Multi-Kelas Citra**: Mampu mengidentifikasi 4 kelas kondisi daun apel dari dataset total 9.715 gambar dengan resolusi input standar `224x224` piksel.
- **Prapemrosesan & Generator Data**: Pengecekan resolusi citra secara acak, visualisasi sebaran resolusi, pembagian data secara acak terstratifikasi (Train: 70%, Val: 15%, Test: 15%), serta augmentasi data menggunakan `ImageDataGenerator`.
- **Eksperimen Pemodelan Komparatif**: Implementasi Baseline CNN sederhana (3 layer konvolusi) dibandingkan dengan Improved CNN (4 layer konvolusi dengan Batch Normalization, Activation ReLU, Dense 256, dan Dropout 0.4).
- **Mekanisme Pelatihan Optimal (Callbacks)**: Pelatihan model final menggunakan callback dinamis berupa `ModelCheckpoint` untuk menyimpan model dengan akurasi validasi terbaik (`best_model.keras`), `EarlyStopping` untuk mencegah overfitting saat loss validasi mulai stagnan, serta `ReduceLROnPlateau` untuk menurunkan learning rate secara otomatis.
- **Visualisasi Hasil Evaluasi**: Menampilkan Confusion Matrix, Classification Report lengkap (precision, recall, f1-score), analisis tingkat keyakinan (confidence levels) model, serta visualisasi prediksi benar vs salah pada data uji.
- **Konversi Model Multi-Platform**: Mendukung ekspor model ke format **TensorFlow SavedModel**, **TensorFlow Lite (.tflite)** untuk aplikasi mobile/embedded, serta **TensorFlow.js (TFJS)** untuk aplikasi web interaktif.

## Struktur Folder

```text
├── Apple Dataset/                  # Dataset daun apel asli (4 kelas)
├── dataset_split/                  # Dataset hasil split (train, val, test)
├── pelatihan_model.ipynb           # Notebook training, evaluasi, & ekspor
└── requirements.txt                # Daftar dependensi Python
```

## Requirement Sistem

- Python 3.12 atau versi yang kompatibel.
- Koneksi internet untuk mengunduh pustaka Python yang diperlukan saat setup.
- Spesifikasi perangkat keras dengan dukungan GPU direkomendasikan jika ingin mempercepat pelatihan model CNN.

## Petunjuk Setup Environment

Ikuti langkah-langkah di bawah ini untuk menyiapkan lingkungan pengembangan lokal:

1. **Clone Repositori dan Masuk ke Direktori Kerja**
   ```bash
   git clone https://github.com/azharangga/apple-leaf-disease-classification.git
   cd apple-leaf-disease-classification
   ```

2. **Instalasi Dependency**
   Pasang seluruh pustaka yang terdaftar pada file `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan Aplikasi

Proyek ini dapat dijalankan menggunakan beberapa metode berikut:

### Metode 1: Menggunakan Google Colab (Sangat Direkomendasikan)
Metode ini adalah cara termudah karena tidak memerlukan instalasi TensorFlow secara lokal yang kompleks dan dapat memanfaatkan GPU gratis dari Google untuk mempercepat training CNN.
1. Unggah folder proyek (termasuk notebook `pelatihan_model.ipynb` dan folder `Apple Dataset`) ke Google Drive Anda.
2. Buka notebook melalui Google Colab.
3. Hubungkan ke runtime GPU (klik *Runtime* -> *Change runtime type* -> pilih *T4 GPU*).
4. Jalankan sel kode secara berurutan.

### Metode 2: Menggunakan Jupyter Notebook / VS Code (Lokal)
Jika ingin menjalankan secara lokal di komputer Anda:
1. Pastikan Anda telah menyelesaikan langkah-langkah di bagian **Petunjuk Setup Environment**.
2. Jalankan server Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Atau buka folder proyek ini menggunakan VS Code dan pastikan ekstensi **Jupyter** sudah terpasang.
4. Pilih kernel Python yang sesuai dan jalankan sel notebook secara berurutan.

---

### Tahapan Pipeline Eksperimen di dalam Notebook:

Jalankan file `pelatihan_model.ipynb` secara berurutan untuk menjalankan seluruh tahapan eksperimen:
1. **Data Loading & EDA**: Menghubungkan Drive, memetakan kelas, menghitung jumlah gambar per kelas, mengecek resolusi acak, dan melakukan visualisasi sebaran resolusi gambar.
2. **Preprocessing & Split**: Membagi data ke dalam folder `dataset_split/` (70/15/15), dan membuat objek `ImageDataGenerator` untuk memuat data.
3. **Modelling & Quick Train**: Membangun model Baseline CNN dan Improved CNN, lalu melakukan quick train (5 epoch) untuk membandingkan performa arsitektur awal.
4. **Final Model Training**: Melatih arsitektur Improved CNN dengan Keras Callbacks (Checkpoint, EarlyStopping, ReduceLROnPlateau) selama 15 epoch.
5. **Evaluasi Akhir**: Melakukan evaluasi di test set, menampilkan Classification Report dan Confusion Matrix, serta visualisasi prediksi sampel dan distribusi confidence score.
6. **Ekspor Model**: Mengonversi model menjadi SavedModel, format TFLite (`tflite/`), dan format TensorFlow.js (`tfjs_model/`).

## Proses Training dan Evaluasi Model

### Hasil Perbandingan Eksperimen Model

Berikut adalah tabel performa model pada data validasi setelah melalui tahapan pelatihan:

| Model | Final Train Accuracy | Final Val Accuracy | Final Train Loss | Final Val Loss | Keterangan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Final Model** | `96.81%` | `94.92%` | `0.0897` | `0.1766` | Improved CNN (Dilatih 15 Epoch dengan Callbacks) |
| **Baseline** | `93.90%` | `91.69%` | `0.1744` | `0.3092` | Kustom CNN (Quick Train 5 Epoch) |
| **Improved** | `92.12%` | `81.80%` | `0.2373` | `0.9478` | Improved CNN (Quick Train 5 Epoch) |

### Evaluasi pada Data Uji (Test Set)

Model terbaik (Final Model) diuji menggunakan data uji independen yang tidak digunakan selama pelatihan, dan memperoleh hasil sebagai berikut:
- **Test Accuracy**: `93.90%`
- **Test Loss**: `0.1905`

### Classification Report Data Uji

Performa detail per kelas penyakit daun apel:

```text
                          precision    recall  f1-score   support

      Apple___Apple_scab       0.99      0.80      0.88       378
       Apple___Black_rot       0.93      0.98      0.95       374
Apple___Cedar_apple_rust       0.95      0.99      0.97       330
         Apple___healthy       0.90      0.99      0.95       378

                accuracy                           0.94      1460
               macro avg       0.94      0.94      0.94      1460
            weighted avg       0.94      0.94      0.94      1460
```

## Repositori & Tautan Model (Hugging Face)

Karena ukuran file model yang cukup besar, seluruh format model hasil latihan disimpan dan di-host di Hugging Face Model Hub, bukan di dalam repositori Git ini.

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue)](https://huggingface.co/azharanggakusuma/apple-leaf-disease-classification/tree/main)

Di dalam repositori Hugging Face tersebut, Anda dapat mengunduh:
1. **SavedModel (`saved_model/`)**: Format standar TensorFlow untuk deployment server.
2. **TensorFlow Lite (`tflite/`)**: File `model.tflite` dan `label.txt` untuk perangkat mobile/edge.
3. **TensorFlow.js (`tfjs_model/`)**: File `model.json` beserta shard binary-nya untuk aplikasi web.

### Cara Penggunaan Model

Setelah mengunduh model dari Hugging Face, Anda dapat menggunakannya dengan panduan berikut:

- **Menggunakan TensorFlow Lite untuk Inferensi (.tflite):**
  ```python
  import tensorflow as tf
  import numpy as np

  # Load TFLite model
  interpreter = tf.lite.Interpreter(model_path="tflite/model.tflite")
  interpreter.allocate_tensors()

  # Dapatkan informasi tensor input dan output
  input_details = interpreter.get_input_details()
  output_details = interpreter.get_output_details()

  # Persiapkan input (contoh data acak sesuai resolusi 224x224x3)
  input_data = np.array(np.random.random_sample(input_details[0]['shape']), dtype=np.float32)
  interpreter.set_tensor(input_details[0]['index'], input_data)

  interpreter.invoke()
  output_data = interpreter.get_tensor(output_details[0]['index'])
  print("Hasil Prediksi (Proses TFLite):", output_data)
  ```

- **TensorFlow.js (TFJS):**
  Model web disimpan di folder `tfjs_model/` dan dapat dimuat di aplikasi web JavaScript menggunakan pustaka `@tensorflow/tfjs` melalui fungsi `tf.loadLayersModel('path/to/model.json')`.

## Kontribusi

Kontribusi pada proyek ini dipersilakan dengan cara membuat Issue atau Pull Request. Pastikan untuk menguji fungsionalitas notebook secara menyeluruh sebelum melakukan pengajuan perubahan.

## Pembuat

Azharangga Kusuma
