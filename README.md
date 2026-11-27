@'
# Klasifikasi Tingkat Kematangan Buah Stroberi

Proyek Akhir Mata Kuliah Pengolahan Citra Digital (PCD).

## Judul Penelitian

Replikasi Pengolahan Citra Digital untuk Klasifikasi Tingkat Kematangan Buah Stroberi Menggunakan Metode HSV dan Support Vector Machine (SVM).

## Anggota Kelompok 13

- M. Agil Asshofi
- Daffa Gastia Prabaswara

## Deskripsi

Proyek ini mengembangkan sistem klasifikasi tingkat kematangan buah stroberi berdasarkan karakteristik warna citra digital.

Sistem menggunakan ruang warna HSV untuk ekstraksi fitur dan Support Vector Machine (SVM) dengan kernel Radial Basis Function (RBF) untuk klasifikasi.

## Kategori Klasifikasi

1. Belum matang (Unripe)
2. Setengah matang (Semi-ripe)
3. Matang (Fully-ripe)

## Dataset

Multi-Class Strawberry Ripeness Detection Dataset.

Sumber:
https://www.kaggle.com/datasets/mahyeks/multi-class-strawberry-ripeness-detection-dataset

Dataset diunduh secara terpisah dan tidak disertakan dalam repository.

## Teknologi

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Joblib

## Metode

1. Pembacaan dataset dan anotasi YOLO Segmentation.
2. Cropping objek berdasarkan polygon.
3. Preprocessing dan pembuatan mask.
4. Konversi warna BGR ke HSV.
5. Ekstraksi 49 fitur HSV.
6. Standardisasi fitur.
7. Klasifikasi menggunakan SVM RBF.
8. Evaluasi menggunakan accuracy, precision, recall, F1-score, dan confusion matrix.

## Instalasi

Buat virtual environment:

```bash
py -m venv .venv