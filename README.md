<div align="center">

# Strawberry Ripeness Classification

### Klasifikasi Tingkat Kematangan Buah Stroberi Menggunakan HSV dan Support Vector Machine

**FINAL PROJECT / PENGOLAHAN CITRA DIGITAL**

Kelompok 13 &middot; M. Agil Asshofi &amp; Daffa Gastia Prabaswara

<br>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Image_Processing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-SVM-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

![Method](https://img.shields.io/badge/Method-HSV_%2B_SVM_(RBF)-B22222?style=flat-square)
![Features](https://img.shields.io/badge/Features-49_numerik-0A66C2?style=flat-square)
![Classes](https://img.shields.io/badge/Classes-3-2E8B57?style=flat-square)
![Status](https://img.shields.io/badge/Status-Academic_Project-6B7280?style=flat-square)

<br>

*Pendekatan pengolahan citra digital untuk mengenali tingkat kematangan stroberi melalui karakteristik warna.*

</div>

---

## Daftar Isi

| Bagian | Deskripsi |
|:--|:--|
| [01. Tentang Proyek](#01-tentang-proyek) | Latar belakang dan gambaran umum |
| [02. Tujuan Penelitian](#02-tujuan-penelitian) | Sasaran yang ingin dicapai |
| [03. Kategori Klasifikasi](#03-kategori-klasifikasi) | Tiga tingkat kematangan |
| [04. Dataset](#04-dataset) | Sumber dan struktur data |
| [05. Teknologi](#05-teknologi-yang-digunakan) | Tools dan library |
| [06. Konsep Dasar](#06-konsep-dasar) | Mengapa HSV dan SVM RBF |
| [07. Metodologi](#07-metodologi-penelitian) | Tahapan pemrosesan citra |
| [08. Alur Sistem](#08-alur-sistem) | Diagram proses klasifikasi |
| [09. Struktur Repository](#09-struktur-repository) | Organisasi folder dan file |
| [10. Instalasi](#10-instalasi-dan-persiapan) | Persiapan lingkungan |
| [11. Menjalankan Proyek](#11-menyiapkan-dan-menjalankan-proyek) | Panduan eksperimen |
| [12. Evaluasi](#12-evaluasi-model) | Pengukuran performa |
| [13. Keterbatasan dan Pengembangan](#13-keterbatasan-dan-pengembangan) | Batasan dan rencana lanjutan |
| [14. Pemecahan Masalah](#14-pemecahan-masalah) | Kendala umum dan solusinya |
| [15. Tim Pengembang](#15-tim-pengembang) | Anggota kelompok |

---

## 01. Tentang Proyek

Proyek ini merupakan implementasi replikasi pengolahan citra digital untuk mengklasifikasikan **tingkat kematangan buah stroberi** berdasarkan karakteristik warna pada citra.

Warna merupakan indikator paling nyata dari kematangan stroberi: buah berubah dari hijau-putih, menjadi kemerahan, hingga merah pekat saat matang. Sistem ini memanfaatkan perubahan tersebut dengan merepresentasikan warna dalam ruang warna **HSV (Hue, Saturation, Value)**, lalu mengklasifikasikannya menggunakan **Support Vector Machine (SVM)** dengan kernel **Radial Basis Function (RBF)**.

Proyek mencakup alur lengkap: segmentasi objek dari anotasi, ekstraksi fitur warna, standardisasi, pelatihan model, hingga evaluasi performa.

### Ringkasan Penelitian

| Komponen | Keterangan |
|:--|:--|
| Bidang | Digital Image Processing |
| Objek Penelitian | Buah stroberi |
| Pendekatan | Image Processing dan Machine Learning klasik |
| Ruang Warna | HSV |
| Ekstraksi Fitur | HSV Color Features |
| Algoritma | Support Vector Machine |
| Kernel | Radial Basis Function (RBF) |
| Jumlah Fitur | 49 fitur numerik |
| Jumlah Kelas | 3 kelas kematangan |
| Bahasa | Python |

---

## 02. Tujuan Penelitian

1. Memproses citra stroberi berdasarkan anotasi segmentasi untuk memperoleh area objek.
2. Mengekstraksi karakteristik warna objek menggunakan ruang warna HSV.
3. Mengklasifikasikan stroberi ke dalam tiga tingkat kematangan menggunakan SVM kernel RBF.
4. Mengevaluasi hasil klasifikasi dengan metrik yang sesuai (Accuracy, Precision, Recall, F1-score, dan Confusion Matrix).

---

## 03. Kategori Klasifikasi

Sistem mengelompokkan stroberi ke dalam tiga kategori berdasarkan tingkat kematangannya.

<table>
<thead>
<tr>
<th align="center">Label</th>
<th align="center">Kategori</th>
<th>Karakteristik</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">🟢 0</td>
<td><strong>Unripe</strong></td>
<td>Stroberi belum matang.</td>
</tr>
<tr>
<td align="center">🟡 1</td>
<td><strong>Semi-ripe</strong></td>
<td>Stroberi dalam tahap peralihan menuju matang.</td>
</tr>
<tr>
<td align="center">🔴 2</td>
<td><strong>Fully-ripe</strong></td>
<td>Stroberi sudah matang penuh.</td>
</tr>
</tbody>
</table>

> **Catatan:** Urutan label di atas adalah ilustrasi pemetaan kelas. Pastikan nilai label disesuaikan dengan class ID pada anotasi dataset dan implementasi kode.

---

## 04. Dataset

Dataset yang digunakan adalah **Multi-Class Strawberry Ripeness Detection Dataset** yang tersedia di Kaggle.

| Informasi | Keterangan |
|:--|:--|
| Nama Dataset | Multi-Class Strawberry Ripeness Detection Dataset |
| Platform | Kaggle |
| Jenis Data | Citra digital stroberi |
| Format Anotasi | YOLO Segmentation (koordinat polygon) |
| Penggunaan | Segmentasi objek dan klasifikasi kematangan |

> Dataset **tidak disertakan** dalam repository agar ukuran repository tetap ringan. Unduh secara mandiri sebelum menjalankan eksperimen.

### Format Anotasi YOLO Segmentation

Setiap citra memiliki satu file `.txt` dengan nama yang sama. Tiap baris mewakili satu objek:

```text
<class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

- `class_id` adalah indeks kelas kematangan.
- Pasangan `x, y` adalah titik polygon yang sudah **dinormalisasi** (rentang 0 sampai 1) terhadap lebar dan tinggi citra, sehingga perlu dikalikan dengan ukuran citra sebelum digunakan.

---

## 05. Teknologi yang Digunakan

| Teknologi | Fungsi |
|:--|:--|
| Python | Bahasa pemrograman utama |
| OpenCV | Pembacaan, konversi ruang warna, dan pemrosesan citra |
| NumPy | Operasi numerik dan manipulasi array |
| Pandas | Pengelolaan dataset fitur dan label |
| Matplotlib | Visualisasi data dan hasil evaluasi |
| Scikit-learn | Standardisasi fitur, pelatihan SVM, dan evaluasi |
| Joblib | Penyimpanan dan pemuatan model |

---

## 06. Konsep Dasar

### Mengapa HSV?

Ruang warna BGR/RGB mencampur informasi warna dan pencahayaan dalam tiga kanal, sehingga sensitif terhadap perubahan cahaya. HSV memisahkan informasi tersebut menjadi tiga komponen yang lebih intuitif.

| Kanal | Makna | Relevansi pada Stroberi |
|:--:|:--|:--|
| **H** (Hue) | Jenis warna (corak) | Pergeseran dari hijau, kuning, hingga merah |
| **S** (Saturation) | Kejenuhan atau kemurnian warna | Seberapa pekat warna merah yang muncul |
| **V** (Value) | Kecerahan | Tingkat terang atau gelap permukaan buah |

> Pada OpenCV, rentang nilai Hue adalah 0 sampai 179, sedangkan Saturation dan Value berada pada rentang 0 sampai 255.

### Mengapa SVM dengan Kernel RBF?

- SVM bekerja baik pada data berdimensi menengah seperti 49 fitur dan tidak membutuhkan data sebanyak jaringan saraf dalam.
- Kernel **RBF** mampu membentuk batas keputusan non-linear, sesuai dengan sifat warna kematangan yang bertahap dan saling tumpang tindih antar kelas.
- Standardisasi fitur diperlukan karena SVM RBF berbasis jarak sehingga sensitif terhadap perbedaan skala.

---

## 07. Metodologi Penelitian

Metodologi terdiri dari delapan tahap yang saling terhubung.

| Tahap | Proses | Deskripsi |
|:--:|:--|:--|
| 7.1 | Pembacaan Dataset dan Anotasi | Membaca citra beserta file anotasi YOLO Segmentation berisi koordinat polygon objek. |
| 7.2 | Cropping Objek | Menggunakan polygon untuk memperoleh area stroberi yang akan diproses. |
| 7.3 | Preprocessing dan Mask | Menyiapkan citra dan membuat mask berdasarkan area objek agar ekstraksi fitur fokus pada stroberi, bukan latar belakang. |
| 7.4 | Konversi Ruang Warna | Mengubah citra dari BGR ke HSV. |
| 7.5 | Ekstraksi Fitur HSV | Menghasilkan **49 fitur numerik** sebagai representasi masukan model. |
| 7.6 | Standardisasi Fitur | Menyamakan skala fitur sebelum klasifikasi. |
| 7.7 | Klasifikasi SVM | Melatih SVM kernel RBF untuk menentukan kategori kematangan. |
| 7.8 | Evaluasi Model | Mengukur performa dengan Accuracy, Precision, Recall, F1-score, dan Confusion Matrix. |

---

## 08. Alur Sistem

```mermaid
flowchart TD
    A["Dataset Citra Stroberi"] --> B["Anotasi YOLO Segmentation"]
    B --> C["Cropping Objek Berdasarkan Polygon"]
    C --> D["Preprocessing dan Pembuatan Mask"]
    D --> E["Konversi BGR ke HSV"]
    E --> F["Ekstraksi 49 Fitur HSV"]
    F --> G["Standardisasi Fitur"]
    G --> H["Klasifikasi SVM Kernel RBF"]
    H --> I["Prediksi Tingkat Kematangan"]
    I --> J["Evaluasi Model"]

    style A fill:#e8f1ff,stroke:#3776AB,color:#172554
    style F fill:#fff3df,stroke:#d97706,color:#78350f
    style H fill:#fce7e7,stroke:#b91c1c,color:#7f1d1d
    style J fill:#e7f5ec,stroke:#16834a,color:#14532d
```

### Ringkasan Input dan Output Tiap Tahap

| Tahap | Proses | Input | Output |
|:--:|:--|:--|:--|
| 01 | Input Dataset | Folder citra dan anotasi | Pasangan citra dan label |
| 02 | Segmentasi | Citra dan polygon | Area objek stroberi |
| 03 | Preprocessing | Area objek | Citra crop dan mask |
| 04 | Konversi HSV | Citra BGR | Citra HSV |
| 05 | Feature Extraction | Citra HSV dan mask | Vektor 49 fitur |
| 06 | Standardisasi | Matriks fitur | Fitur terstandardisasi |
| 07 | SVM Classification | Fitur dan label | Model dan prediksi kelas |
| 08 | Evaluation | Prediksi dan label aktual | Metrik performa |

---

## 09. Struktur Repository

> Struktur di bawah adalah **contoh**. Sesuaikan dengan isi repository yang sebenarnya.

```text
.
├── dataset/                 # Dataset hasil unduhan Kaggle (tidak di-commit)
│   ├── images/
│   └── labels/
├── assets/                  # Gambar untuk README (confusion matrix, dll.)
├── models/                  # Model SVM dan scaler hasil training (.joblib)
├── notebooks/               # Notebook eksperimen (jika ada)
├── src/                     # Script preprocessing, ekstraksi fitur, training, evaluasi
├── requirements.txt
└── README.md
```

---

## 10. Instalasi dan Persiapan

### 10.1 Prasyarat

- Python 3.x
- Git
- Ruang penyimpanan yang cukup untuk dataset

### 10.2 Clone Repository

```bash
git clone <URL_REPOSITORY>
cd <NAMA_FOLDER_REPOSITORY>
```

Sesuaikan URL dan nama folder dengan repository proyek.

### 10.3 Membuat Virtual Environment

```bash
py -m venv .venv
```

### 10.4 Mengaktifkan Virtual Environment

**Windows (Command Prompt)**

```bash
.venv\Scripts\activate.bat
```

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 10.5 Menginstal Library

Perbarui pip terlebih dahulu:

```bash
python -m pip install --upgrade pip
```

Instal seluruh library yang dibutuhkan:

```bash
python -m pip install opencv-python numpy pandas matplotlib scikit-learn joblib
```

Jika repository menyediakan `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

---

## 11. Menyiapkan dan Menjalankan Proyek

### 11.1 Persiapan Dataset

1. Unduh Multi-Class Strawberry Ripeness Detection Dataset dari Kaggle.
2. Ekstrak dataset ke direktori lokal.
3. Pastikan file citra dan anotasi segmentasi tersedia.
4. Pastikan nama file citra dan anotasi berpasangan.
5. Sesuaikan lokasi dataset pada konfigurasi atau kode pemrosesan.
6. Periksa kembali pemetaan class ID terhadap tiga kategori kematangan.

### 11.2 Menjalankan Proyek

Jalankan tahapan sesuai urutan berikut.

```bash
# 1. Preprocessing dataset
python <script_preprocessing>.py

# 2. Ekstraksi fitur HSV
python <script_ekstraksi_fitur>.py

# 3. Training model SVM
python <script_training>.py

# 4. Evaluasi model
python <script_evaluasi>.py
```

> **Perhatian:** Nama script di atas adalah placeholder. Ganti dengan nama file aktual di repository.

Jika implementasi menggunakan Jupyter Notebook, jalankan setiap cell secara berurutan mulai dari pembacaan dataset sampai evaluasi model.

---

## 12. Evaluasi Model

### 12.1 Metrik Evaluasi

| Metrik | Keterangan |
|:--|:--|
| Accuracy | Proporsi prediksi benar terhadap seluruh data pengujian. |
| Precision | Ketepatan model dalam memprediksi suatu kelas. |
| Recall | Kemampuan model menemukan data yang benar-benar termasuk dalam suatu kelas. |
| F1-score | Rata-rata harmonik Precision dan Recall. |
| Confusion Matrix | Matriks prediksi benar dan kesalahan klasifikasi antar kelas. |

### 12.2 Hasil Eksperimen

Hasil akan diisi setelah eksperimen selesai dijalankan.

| Metrik | Hasil |
|:--|:--:|
| Accuracy | - |
| Precision (Macro / Weighted) | - |
| Recall (Macro / Weighted) | - |
| F1-score (Macro / Weighted) | - |

**Hasil per kelas**

| Kelas | Precision | Recall | F1-score | Support |
|:--|:--:|:--:|:--:|:--:|
| 🟢 Unripe | - | - | - | - |
| 🟡 Semi-ripe | - | - | - | - |
| 🔴 Fully-ripe | - | - | - | - |

### 12.3 Visualisasi Hasil

Visualisasi yang disarankan:

- Confusion Matrix.
- Perbandingan hasil prediksi dan label aktual.
- Distribusi kategori kematangan pada data latih dan data uji.

Contoh penempatan gambar:

```markdown
<div align="center">
  <img src="assets/confusion_matrix.png"
       alt="Confusion Matrix"
       width="650">
  <p><em>Gambar 1. Confusion Matrix Model SVM</em></p>
</div>
```

Pastikan gambar sudah tersedia di direktori `assets/` sebelum ditampilkan.

---

## 13. Keterbatasan dan Pengembangan

### Keterbatasan

- Fitur hanya berbasis warna, sehingga tidak menangkap tekstur, bentuk, atau ukuran buah.
- Kondisi pencahayaan, bayangan, dan pantulan cahaya dapat memengaruhi nilai HSV.
- Kelas **Semi-ripe** berpotensi tumpang tindih dengan kelas tetangganya karena kematangan bersifat bertahap.
- Proses cropping bergantung pada anotasi polygon, sehingga belum dapat mendeteksi stroberi pada citra baru tanpa anotasi.

### Rencana Pengembangan

- Menambahkan fitur tekstur (misalnya GLCM) atau fitur bentuk.
- Melakukan tuning hyperparameter `C` dan `gamma` dengan Grid Search dan cross-validation.
- Membandingkan dengan algoritma lain seperti KNN, Random Forest, atau CNN.
- Menambahkan tahap deteksi otomatis agar sistem dapat memproses citra tanpa anotasi.
- Membuat antarmuka sederhana untuk prediksi pada citra baru.

---

## 14. Pemecahan Masalah

| Masalah | Kemungkinan Penyebab | Solusi |
|:--|:--|:--|
| Script PowerShell tidak mau mengaktifkan `.venv` | Execution Policy membatasi script | Jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, lalu aktifkan kembali. |
| `ModuleNotFoundError` | Library belum terpasang atau venv belum aktif | Aktifkan venv, lalu instal ulang library. |
| Citra tidak terbaca (`None`) | Path salah atau nama file tidak sesuai | Periksa path dataset dan pastikan citra berpasangan dengan anotasi. |
| Hasil crop tidak sesuai objek | Polygon belum dikalikan ukuran citra | Pastikan koordinat dinormalisasi dikonversi ke piksel. |
| Label tertukar saat evaluasi | Pemetaan class ID tidak konsisten | Periksa kembali pemetaan class ID pada anotasi dan kode. |

---

## 15. Tim Pengembang

Proyek ini disusun oleh **Kelompok 13** sebagai Proyek Akhir mata kuliah Pengolahan Citra Digital.

| No. | Nama | Peran |
|:--:|:--|:--|
| 01 | M. Agil Asshofi | Anggota Kelompok 13 |
| 02 | Daffa Gastia Prabaswara | Anggota Kelompok 13 |

---

<div align="center">

### STRAWBERRY RIPENESS CLASSIFICATION

**Kelompok 13 &middot; Pengolahan Citra Digital**

*Digital Image Processing, Academic Project*

</div>