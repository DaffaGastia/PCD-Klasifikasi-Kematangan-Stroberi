PANDUAN PROGRAM KLASIFIKASI KEMATANGAN STROBERI - HSV + SVM

1. SUSUN FOLDER SEPERTI INI

PCD_KELOMPOK13/
  strawberry_hsv_svm.py
  requirements_strawberry.txt
  strawberry_dataset/
    images/
    labels/
    (data.yaml jika tersedia)

Letakkan dua file program ini tepat di dalam folder PCD_KELOMPOK13,
sejajar dengan folder strawberry_dataset.

2. INSTALL LIBRARY (Windows CMD / PowerShell)

Buka terminal di folder PCD_KELOMPOK13 lalu jalankan:

  py -m venv .venv
  .venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install -r requirements_strawberry.txt

Jika perintah py tidak tersedia, coba gunakan python sebagai pengganti py.

3. TAHAP PERTAMA: INSPEKSI DATASET

Pada awal file strawberry_hsv_svm.py, MODE sudah diatur menjadi:

  MODE = "inspect"

Jalankan:

  python strawberry_hsv_svm.py

Program akan memeriksa jumlah gambar, label, pasangan gambar-label, jumlah objek
per ID kelas, contoh isi label, serta mencari data.yaml jika tersedia.

Laporan akan dibuat di:

  hasil_stroberi/dataset_audit.txt

Buka file dataset_audit.txt dan kirimkan isinya/screenshot kepada pembimbing
atau gunakan untuk memastikan ID kelas. Jangan menebak mapping ID kelas.

4. TAHAP KEDUA: CROP, HSV, DAN SVM

Setelah mapping ID kelas telah dipastikan melalui data.yaml atau verifikasi
jumlah kelas terhadap dokumentasi dataset, ubah bagian ini di script:

  CLASS_ID_TO_NAME = {
      ID_UNRIPE: "unripe",
      ID_SEMI_RIPE: "semi_ripe",
      ID_FULLY_RIPE: "fully_ripe",
  }

Ganti ID_UNRIPE, ID_SEMI_RIPE, dan ID_FULLY_RIPE dengan angka ID yang benar.
Jangan menyalin contoh angka dari sumber lain sebelum memastikan urutannya.

Kemudian ubah:

  MODE = "run"

Jalankan lagi:

  python strawberry_hsv_svm.py

5. OUTPUT YANG DIBUAT

hasil_stroberi/
  dataset_audit.txt
  crops/                    (hasil crop per kelas dan split)
  masks/                    (mask hasil GrabCut)
  preview_mask/             (contoh crop asli berdampingan dengan hasil mask)
  fitur_hsv_49.csv           (48 histogram HSV + proporsi piksel merah)
  metadata_citra.csv
  catatan_cropping.txt
  model_svm_hsv.joblib
  prediksi_data_test.csv
  classification_report.txt
  metrics.json
  confusion_matrix.png

PENTING:
- Program mengasumsikan label YOLO detection: class_id x_center y_center width height.
- Jika gambar dan label berada pada folder train/valid/test, split sumber dipertahankan.
- Jika tidak ada split, program membuat train/test 80:20 berdasarkan gambar sumber,
  bukan berdasarkan crop, untuk menghindari kebocoran antar crop dari foto yang sama.
- Program menggunakan GrabCut sebagai mask awal. Periksa gambar pada preview_mask;
  jika mask tidak tepat, perbaiki pendekatan segmentasinya sebelum menerima fitur sebagai final.
- Dataset memiliki distribusi kelas tidak seimbang. Model memakai class_weight='balanced'
  dan laporan menampilkan metrik per kelas serta macro average.
- Hasil model/akurasi belum dapat ditentukan sebelum script dijalankan pada dataset asli.
