<div align="center">🍓 Strawberry Ripeness Classification
Klasifikasi Tingkat Kematangan Buah Stroberi Menggunakan HSV dan Support Vector Machine
<p>
  <strong>Proyek Akhir · Pengolahan Citra Digital (PCD)</strong><br>
  <sub>Kelompok 13 · M. Agil Asshofi &amp; Daffa Gastia Prabaswara</sub>
</p><p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Scikit--learn-SVM-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Status-Academic%20Project-2E8B57?style=for-the-badge" alt="Project status">
</p><p><em>Mengenali kematangan stroberi melalui karakteristik warna citra digital.</em></p></div>📌 Daftar Isi
- Tentang Proyek
- Tujuan
- Kategori Klasifikasi
- Dataset
- Teknologi
- Metodologi
- Alur Sistem
- Instalasi
- Menyiapkan Dataset
- Menjalankan Proyek
- Evaluasi
- Tim Pengembang
🍓 Tentang Proyek
Proyek ini merupakan replikasi pengolahan citra digital untuk mengklasifikasikan tingkat kematangan buah stroberi berdasarkan karakteristik warna pada citra.

Sistem memanfaatkan ruang warna HSV (Hue, Saturation, Value) untuk merepresentasikan karakteristik warna stroberi. Fitur warna yang diperoleh kemudian digunakan oleh algoritma Support Vector Machine (SVM) dengan kernel Radial Basis Function (RBF) untuk menentukan kelas kematangan buah.
Fokus penelitian: membangun alur klasifikasi berbasis fitur warna, mulai dari pemrosesan objek stroberi hingga evaluasi performa model.

🎯 Tujuan
1. Memproses citra stroberi berdasarkan anotasi segmentasi untuk memperoleh area objek.
2. Mengekstraksi karakteristik warna objek menggunakan ruang warna HSV.
3. Mengklasifikasikan stroberi ke dalam tiga tingkat kematangan menggunakan SVM kernel RBF.
4. Mengevaluasi hasil klasifikasi menggunakan metrik evaluasi yang sesuai.
🌱 Kategori Klasifikasi
Label	Kategori	Deskripsi singkat
🟢 0	Belum matang (Unripe)	Stroberi berada pada tahap belum matang.
🟡 1	Setengah matang (Semi-ripe)	Stroberi berada pada tahap peralihan menuju matang.
🔴 2	Matang (Fully-ripe)	Stroberi berada pada tahap matang.


Catatan: nomor label di atas merupakan ilustrasi urutan kelas. Pastikan nilainya disesuaikan dengan pemetaan class ID pada anotasi dataset dan kode proyek.
🗂️ Dataset
Dataset yang digunakan adalah Multi-Class Strawberry Ripeness Detection Dataset.
<div align="center">
</div>Sumber: Multi-Class Strawberry Ripeness Detection Dataset — Kaggle

Dataset diunduh secara terpisah dan tidak disertakan dalam repository. Pengguna perlu mengunduh dataset secara mandiri sebelum menjalankan proses eksperimen.
🧰 Teknologi yang Digunakan
Teknologi	Kegunaan
Python	Bahasa pemrograman utama
OpenCV	Pembacaan, pemrosesan, dan konversi citra
NumPy	Operasi numerik dan pengolahan array
Pandas	Pengelolaan data fitur dan label
Matplotlib	Visualisasi data dan hasil evaluasi
Scikit-learn	Standardisasi fitur, pelatihan SVM, dan evaluasi model
Joblib	Penyimpanan dan pemuatan model atau objek hasil pelatihan


⚙️ Metodologi
Tahapan utama pengembangan sistem adalah sebagai berikut:
1. Pembacaan dataset dan anotasi — membaca citra stroberi beserta anotasi YOLO Segmentation.
2. Cropping objek — menggunakan koordinat polygon anotasi untuk mengambil area objek stroberi.
3. Preprocessing dan pembuatan mask — mempersiapkan citra dan memisahkan area objek dari latar belakang.
4. Konversi ruang warna — mengubah citra dari BGR ke HSV.
5. Ekstraksi fitur HSV — menghasilkan 49 fitur numerik yang merepresentasikan karakteristik warna objek.
6. Standardisasi fitur — menyamakan skala fitur sebelum proses klasifikasi.
7. Klasifikasi SVM — melatih model Support Vector Machine dengan kernel RBF.
8. Evaluasi model — mengukur performa menggunakan accuracy, precision, recall, F1-score, dan confusion matrix.
🔄 Alur Sistem
```mermaid
flowchart TD
    A[Dataset citra stroberi] --> B[Anotasi YOLO Segmentation]
    B --> C[Cropping objek berdasarkan polygon]
    C --> D[Preprocessing dan pembuatan mask]
    D --> E[Konversi BGR ke HSV]
    E --> F[Ekstraksi 49 fitur HSV]
    F --> G[Standardisasi fitur]
    G --> H[SVM dengan kernel RBF]
    H --> I[Prediksi tingkat kematangan]
    I --> J[Evaluasi: Accuracy, Precision, Recall, F1-score, Confusion Matrix]
```
💻 Instalasi
Ikuti langkah berikut untuk menyiapkan lingkungan proyek. Contoh perintah di bawah menggunakan Windows dan Command Prompt atau PowerShell.
1. Clone repository
git clone <URL_REPOSITORY>
cd <NAMA_FOLDER_REPOSITORY>
Ganti <URL_REPOSITORY> dan <NAMA_FOLDER_REPOSITORY> sesuai alamat repository proyek.
2. Buat virtual environment
py -m venv .venv
3. Aktifkan virtual environment
Command Prompt:
.venv\Scripts\activate.bat
PowerShell:
.\.venv\Scripts\Activate.ps1
4. Perbarui pip dan instal library
python -m pip install --upgrade pip
python -m pip install opencv-python numpy pandas matplotlib scikit-learn joblib
Jika repository sudah menyediakan requirements.txt, instal dependensi menggunakan:
python -m pip install -r requirements.txt
📦 Menyiapkan Dataset
1. Buka tautan dataset Kaggle pada bagian Dataset.
2. Unduh dan ekstrak dataset ke komputer.
3. Pastikan file citra dan anotasi segmentasi tersedia serta pasangan nama file-nya sesuai.
4. Sesuaikan lokasi/path dataset pada konfigurasi atau kode pemrosesan di repository.
5. Pastikan pemetaan class ID anotasi sesuai dengan tiga kategori kematangan yang digunakan.
Dataset tidak disimpan di repository untuk menghindari ukuran repository yang terlalu besar. Jangan lupa menyesuaikan path dataset pada komputer masing-masing.

▶️ Menjalankan Proyek
Jalankan file preprocessing, ekstraksi fitur, pelatihan, dan evaluasi sesuai urutan implementasi di repository.

Sesuaikan perintah berikut dengan nama file aktual di repository:
# Contoh format perintah — ganti nama file sesuai implementasi proyek
python <script_preprocessing>.py
python <script_ekstraksi_fitur>.py
python <script_training>.py
python <script_evaluasi>.py
Jika seluruh tahapan digabungkan dalam satu notebook, jalankan notebook tersebut secara berurutan dari tahap pembacaan dataset hingga evaluasi model.
📊 Evaluasi Model
Model dievaluasi menggunakan metrik berikut:
Metrik	Keterangan
Accuracy	Proporsi prediksi yang benar terhadap seluruh data uji.
Precision	Ketepatan prediksi pada setiap kelas.
Recall	Kemampuan model menemukan data yang benar-benar termasuk dalam suatu kelas.
F1-score	Rata-rata harmonik precision dan recall.
Confusion Matrix	Matriks untuk melihat jumlah prediksi benar dan kesalahan antar kelas.


Hasil eksperimen
Isi bagian ini setelah eksperimen dijalankan. Jangan mencantumkan angka sebelum hasil evaluasi tersedia.

Metrik	Hasil
Accuracy	—
Precision (macro/weighted)	—
Recall (macro/weighted)	—
F1-score (macro/weighted)	—


Tambahkan gambar confusion matrix atau visualisasi hasil pada bagian ini setelah file hasil evaluasi tersedia, misalnya assets/confusion_matrix.png.
👥 Tim Pengembang
<div align="center">Nama	Peran
M. Agil Asshofi	Anggota Kelompok 13
Daffa Gastia Prabaswara	Anggota Kelompok 13


Kelompok 13 · Proyek Akhir Pengolahan Citra Digital
</div><div align="center">🍓 Strawberry Ripeness Classification
<sub>Proyek akademik untuk Mata Kuliah Pengolahan Citra Digital.</sub>
</div>