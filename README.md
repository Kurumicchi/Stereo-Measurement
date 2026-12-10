# Stereo Camera Measurement

Proyek pengukuran tinggi badan seseorang dan dimensi objek menggunakan kamera stereo berbasis computer vision.

Program memanfaatkan proses kalibrasi kamera stereo, image rectification, perhitungan disparity, dan rekonstruksi 3D untuk memperkirakan jarak serta ukuran objek dari video stereo.

Area tubuh dan objek dipilih secara manual menggunakan OpenCV `selectROI()`. Hasil pemilihan tersebut kemudian diproses untuk mendapatkan estimasi pengukuran dalam koordinat 3D.

Proyek tugas mata kuliah Computer Vision dan Image Processing.

## Link Demo

https://drive.google.com/file/d/1Pc7TCXzMIqIK_BTiWgiRd_kl5J_jkdlV/view?usp=drive_link

## Konten

* `main.py` — aplikasi utama: pemrosesan video stereo, pemilihan ROI, perhitungan disparity, dan pengukuran.
* `config.py` — menyimpan konfigurasi proyek, path file, parameter chessboard, dan disparity.
* `run_calibration.py` — menjalankan seluruh proses kalibrasi kamera dan rectification.
* `calibration/camera_calibration.py` — melakukan kalibrasi masing-masing kamera.
* `calibration/stereo_calibration.py` — melakukan kalibrasi kamera stereo.
* `calibration/rectification.py` — membuat rectification maps dan melakukan rectification pada pasangan gambar stereo.
* `calibration/parameters/` — menyimpan contoh parameter kalibrasi stereo dalam format YAML.
* `processing/disparity.py` — menghitung dan melakukan normalisasi disparity menggunakan StereoSGBM.
* `processing/depth.py` — melakukan rekonstruksi 3D dan estimasi kedalaman.
* `processing/measurement.py` — menghitung posisi 3D, jarak, dan dimensi objek.
* `processing/point_selection.py` — memilih titik yang bersesuaian secara manual dari gambar stereo.
* `processing/detection_utils.py` — menyediakan fungsi utilitas untuk bounding box dan deteksi.
* `evaluation/evaluation.py` — membandingkan hasil pengukuran dengan ukuran sebenarnya dan menghitung persentase error.
* `data/` — menyimpan gambar, video contoh, file kalibrasi, serta folder untuk data kalibrasi dan hasil pengukuran.
* `test.py` — pengujian gambar stereo statis untuk memilih titik yang bersesuaian secara manual.

## Requirements

* Python 3.10 atau lebih baru
* OpenCV
* NumPy

Install library yang dibutuhkan:

```bash
python -m pip install -r requirements.txt
```

Proyek ini tidak menggunakan YOLO, Ultralytics, PyTorch, atau framework deteksi objek lainnya. Pemilihan area subjek dan objek dilakukan secara manual menggunakan OpenCV.

## Test

Aktifkan virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Jalankan program menggunakan video stereo side-by-side:

```bash
python main.py --video data/videos/recording.mp4
```

Program juga mendukung dua file video terpisah yang sudah tersinkronisasi:

```bash
python main.py --left-video data/videos/left.mp4 --right-video data/videos/right.mp4
```

Pilih area tubuh terlebih dahulu, kemudian pilih area objek yang ingin diukur. Tekan Enter atau Space untuk mengonfirmasi setiap pemilihan.

Program akan menampilkan hasil estimasi pengukuran beserta visualisasi disparity. Tekan `q` atau Escape untuk menghentikan program.

Untuk menyimpan video hasil pengukuran:

```bash
python main.py --video data/videos/recording.mp4 --save-output data/results/measurement_output.mp4
```

## Kalibrasi Kamera

Proyek menggunakan satu file kalibrasi stereo dalam format `.npz` yang menyimpan seluruh parameter kamera dan stereo, termasuk camera matrix, distortion coefficients, rotation, translation, rectification maps, dan reprojection matrix.

File kalibrasi disimpan pada:

```text
data/calibration_results/stereo_calibration.npz
```

## Evaluation

<p align="center">
    <img src="data\result.png" width="600">
</p>

Hasil pengukuran dapat dibandingkan dengan ukuran sebenarnya menggunakan penggaris atau meteran.

Fungsi evaluasi tersedia pada `evaluation/evaluation.py` untuk menghitung persentase error antara hasil pengukuran program dan ukuran sebenarnya.

Gunakan hasil pengukuran aktual dari percobaan. Nilai contoh yang terdapat pada script hanya digunakan sebagai ilustrasi.

## Catatan

* Parameter ukuran chessboard pada `config.py` masih berupa nilai awal dan harus disesuaikan dengan chessboard yang digunakan.
* File kalibrasi yang disertakan merupakan contoh untuk referensi dan pengujian, bukan hasil kalibrasi kamera laboratorium.
* Proses kalibrasi menggunakan satuan milimeter untuk ukuran chessboard dan translasi stereo.
* Video stereo harus memiliki frame yang tersinkronisasi dan ukuran gambar yang sesuai.
* ROI yang dipilih akan digunakan kembali sepanjang video. Kamera diasumsikan tidak berpindah dan posisi subjek serta objek tetap berada dalam area yang dipilih.
* Hasil pengukuran X/Y/Z objek merupakan dimensi berdasarkan sumbu koordinat kamera yang telah di-rectify. Nilainya dapat berbeda dari panjang, lebar, dan tinggi fisik apabila objek berada dalam posisi miring.
* Pengukuran tinggi badan mengasumsikan sumbu vertikal kamera sejajar dengan posisi berdiri subjek.
* StereoSGBM dapat menghasilkan disparity yang kurang akurat pada area tanpa tekstur, reflektif, transparan, atau tertutup objek lain.
* Hasil pengukuran merupakan estimasi sehingga perlu dibandingkan dengan pengukuran fisik secara langsung.