## Judul Proyek
Implementasi Deep Learning dalam Pengenalan Gestur Jari Tangan untuk Menampilkan Ikon dan Teks Ekspresi Menggunakan Convolutional Neural Network (CNN)

## Mata Kuliah
Pembelajaran Mesin / Deep Learning (Proyek UAS)

## Tim
TIM UHUY

## Anggota
- Maulana Fattah (221113430) – Ketua  
- Muhammad Ridwan (221112668)  
- Hans Christian Sianturi (221113102)  

## Institusi
Program Studi Teknik Informatika  
Fakultas Informatika  
Universitas Mikroskil  
Medan – 2026  

---

## Deskripsi Proyek
Proyek ini merupakan implementasi sistem pengenalan gestur jari tangan berbasis deep learning menggunakan Convolutional Neural Network (CNN). Sistem dirancang untuk mengenali gestur tangan secara real-time dengan memanfaatkan webcam sebagai perangkat input. Citra tangan yang ditangkap akan diproses melalui tahapan preprocessing, kemudian diklasifikasikan ke dalam kelas gestur tertentu.

Hasil klasifikasi ditampilkan dalam bentuk visual berupa ikon dan teks ekspresi yang sesuai dengan gestur yang terdeteksi. Proyek ini dikembangkan sebagai bagian dari Ujian Akhir Semester (UAS) mata kuliah Pembelajaran Mesin / Deep Learning.

---

## Kelas Gestur
Sistem mampu mengenali enam kelas gestur jari tangan, yaitu:
1. Jempol (Thumbs Up)
2. Peace (V Sign)
3. OK
4. Rock (Metal Sign)
5. Lima (Tangan Terbuka)
6. Tinju (Fist)

---

## Metodologi

### Pengumpulan Data
Dataset dikumpulkan secara mandiri menggunakan webcam. Setiap gestur direkam dalam bentuk citra digital dan disimpan ke dalam folder terpisah sesuai dengan label kelasnya. Seluruh data citra menggunakan format RGB.

### Preprocessing
Tahapan preprocessing dilakukan untuk meningkatkan kualitas data sebelum masuk ke model CNN, meliputi:
- Resize citra menjadi 64 × 64 piksel  
- Normalisasi nilai piksel ke rentang 0–1  
- Deteksi warna kulit menggunakan ruang warna HSV  
- Segmentasi tangan berdasarkan kontur terbesar  

### Model Deep Learning
Model yang digunakan adalah Convolutional Neural Network (CNN) dengan arsitektur sebagai berikut:
- Convolution Layer dengan 32, 64, dan 128 filter  
- Max Pooling Layer  
- Fully Connected Layer  
- Dropout Layer dengan nilai 0.5  
- Softmax Output Layer untuk 6 kelas gestur  

### Pelatihan dan Evaluasi
Dataset dibagi menjadi 80% data latih dan 20% data uji. Evaluasi model dilakukan menggunakan metrik akurasi dan classification report. Model menunjukkan performa yang baik serta stabil pada pengujian real-time.

---

## Implementasi Sistem
Sistem diimplementasikan dalam bentuk aplikasi desktop menggunakan bahasa pemrograman Python. OpenCV digunakan untuk pengolahan citra dan tampilan real-time, sedangkan TensorFlow dan Keras digunakan untuk membangun, melatih, dan menjalankan model CNN. Model yang telah dilatih disimpan dan dimuat kembali saat aplikasi dijalankan untuk keperluan inferensi real-time.

---

## Konfigurasi Environment

### Library
- OpenCV  
- NumPy  
- TensorFlow / Keras  
- Scikit-learn  

### Framework
- TensorFlow  
- Keras  

### Perangkat Keras
- Laptop atau PC  
- Webcam internal atau eksternal  

---

## Analisis Performa
Waktu inferensi model tergolong cepat sehingga sistem mampu melakukan pengenalan gestur secara real-time tanpa keterlambatan yang signifikan. Penggunaan sumber daya sistem relatif ringan karena arsitektur CNN yang digunakan sederhana, sehingga aplikasi dapat dijalankan pada komputer dengan spesifikasi menengah tanpa memerlukan GPU khusus.

---

## Source Code dan Repositori
Source code dan file proyek disimpan pada:
- GitHub atau OneDrive

---

## Video Demonstrasi
Video demonstrasi berisi penjelasan konsep proyek, proses pengumpulan dataset, preprocessing, arsitektur CNN, demo aplikasi real-time, serta hasil evaluasi sistem.

---

## Kesimpulan
Proyek ini berhasil mengimplementasikan sistem pengenalan gestur jari tangan berbasis Convolutional Neural Network (CNN). Sistem mampu mengenali gestur tangan secara real-time dan menampilkan hasil yang sesuai dalam bentuk visual. Hasil pengujian menunjukkan bahwa pendekatan deep learning efektif untuk mendukung interaksi manusia dan komputer.
