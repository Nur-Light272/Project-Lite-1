**Nama:** Nur Rakhman

**NPM:** 1052600039

**Kelas:** 1MMSIPJJ01

**Mata kuliah:** Implementasi AI – Pertemuan 11

# Review Paper dan GitHub: Pemilihan Jenis Prosesor (CPU vs GPU vs TPU) untuk Beban Kerja Artificial Intelligence

## 1. Permasalahan

Pelatihan dan inferensi model *Deep Learning* membutuhkan daya komputasi besar, namun pemilihan perangkat keras yang tidak tepat sering menyebabkan pemborosan biaya dan *bottleneck* performa. Pengguna dan pengembang membutuhkan acuan berbasis data untuk memilih antara CPU, GPU, atau TPU sesuai arsitektur model yang digunakan.

**Jenis data:** numerik dan log performa perangkat keras (*tabular benchmark*).

## 2. Referensi

| Komponen | Keterangan |
| --- | --- |
| **Judul paper** | Benchmarking TPU, GPU, and CPU Platforms for Deep Learning |
| **Penulis & tahun** | Yu Emma Wang, Gu-Yeon Wei, David Brooks (2019) |
| **Jurnal / konferensi** | arXiv / Harvard University Technical Report (arXiv:1907.10701) |
| **DOI / link paper** | [https://arxiv.org/abs/1907.10701](https://arxiv.org/abs/1907.10701) |
| **Repositori GitHub** | https://github.com/facebookresearch/DeepBench |

## 3. Metode

Penelitian ini menggunakan metode *benchmarking* sistematis bernama **ParaDnn** untuk menguji tiga arsitektur model utama: *Fully Connected* (FC), *Convolutional Neural Network* (CNN), dan *Recurrent Neural Network* (RNN). Pengujian membandingkan performa perangkat keras menggunakan analisis *Roofline Model* untuk mengidentifikasi apakah suatu model terhambat oleh kecepatan komputasi (*compute-bound*) atau kecepatan akses memori (*memory-bound*).

## 4. Alur Proses

1. **Data:** Dataset sintetis dan standar industri yang dihasilkan untuk merepresentasikan beban kerja riil pada jaringan FC, CNN, dan RNN.
2. **Pra-pemrosesan:** Penentuan variabel *hyperparameter* seperti ukuran *batch* (*batch size*), jumlah lapisan, dan ukuran filter konvolusi agar adil di semua perangkat keras.
3. **Pemodelan:** Menjalankan skrip pelatihan dan inferensi pada tiga platform berbeda: Intel Skylake CPU, NVIDIA V100 GPU, dan Google Cloud TPU v2/v3.
4. **Evaluasi:** Mengukur metrik *throughput* (gambar/detik), latensi, efisiensi memori (*memory bandwidth*), dan pemanfaatan puncak FLOPS (*Floating Point Operations Per Second*).

## 5. Kelebihan

* Memberikan panduan konkret berbasis karakteristik model, bukan sekadar perbandingan spesifikasi di atas kertas.
* Menggunakan *Roofline Model* yang memudahkan pengembang mengidentifikasi lokasi *bottleneck* komputasi.
* Mengungkap bahwa TPU tidak selalu menjadi pilihan terbaik untuk semua jenis model AI.

## 6. Keterbatasan

* Fokus pengujian berada pada perangkat keras generasi 2018–2019 (V100, TPU v2/v3), sehingga rasio efisiensi perangkat modern (seperti H100 atau TPU v5) mungkin bergeser.
* Tidak memperhitungkan faktor biaya langganan *cloud* per jam secara dinamis pada saat pengujian dilakukan.

## 7. Insight

Tidak ada satu prosesor yang unggul mutlak untuk semua kasus AI. TPU sangat efisien untuk model CNN besar dengan *batch size* tinggi karena arsitektur *systolic array*-nya, sedangkan GPU jauh lebih fleksibel dan unggul untuk model RNN serta eksperimen dengan ukuran *batch* kecil. Untuk inferensi ringan atau pra-pemrosesan data, CPU tetap menjadi pilihan paling efisien dari segi biaya.

## 8. Uji Coba di Google Colab

**Notebook yang dicoba:** Simulasi perbandingan kecepatan perkalian matriks (operasi dasar *Deep Learning*) antara CPU dan GPU di Google Colab menggunakan `PyTorch`.

Salin dan jalankan kode berikut di satu sel pada [Google Colab](https://colab.research.google.com) (pastikan sudah mengatur **Runtime → Change runtime type → T4 GPU**):

```python
import time
import torch
import matplotlib.pyplot as plt

# 1. Cek ketersediaan perangkat keras
device_gpu = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Perangkat GPU yang tersedia: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Tidak ada (Aktifkan T4 GPU di Runtime)'}")

# 2. Ukuran matriks yang akan diuji (representasi lapisan Neural Network)
sizes = [500, 1000, 2000, 4000, 6000]
cpu_times = []
gpu_times = []

for n in sizes:
    # Pembuatan matriks acak di CPU
    a_cpu = torch.randn(n, n)
    b_cpu = torch.randn(n, n)
    
    # Benchmark CPU
    start = time.time()
    _ = torch.matmul(a_cpu, b_cpu)
    cpu_times.append(time.time() - start)
    
    # Benchmark GPU (jika tersedia)
    if torch.cuda.is_available():
        a_gpu = a_cpu.to(device_gpu)
        b_gpu = b_cpu.to(device_gpu)
        torch.cuda.synchronize() # Sinkronisasi sebelum mulai hitung waktu
        
        start = time.time()
        _ = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize() # Tunggu proses GPU selesai
        gpu_times.append(time.time() - start)
    else:
        gpu_times.append(0)

# 3. Cetak tabel hasil
print("\nUkuran Matriks | Waktu CPU (detik) | Waktu GPU (detik) | Percepatan")
print("-" * 68)
for i, n in enumerate(sizes):
    speedup = cpu_times[i] / gpu_times[i] if gpu_times[i] > 0 else 0
    print(f"{n}x{n:<10} | {cpu_times[i]:<17.5f} | {gpu_times[i]:<17.5f} | {speedup:.1f}x lebih cepat")

# 4. Visualisasi grafik perbandingan
plt.figure(figsize=(8, 5))
plt.plot(sizes, cpu_times, marker='o', label='CPU', color='red')
plt.plot(sizes, gpu_times, marker='s', label='GPU (T4)', color='green')
plt.title('Perbandingan Waktu Eksekusi Perkalian Matriks: CPU vs GPU')
plt.xlabel('Ukuran Matriks (N x N)')
plt.ylabel('Waktu Eksekusi (detik)')
plt.legend()
plt.grid(True)
plt.show()

```
<img width="572" height="497" alt="image" src="https://github.com/user-attachments/assets/40f7f3b6-85e1-4fb3-8f3b-f47820f41dd7" />


**Contoh jika error:**
Jika muncul pesan `CUDA out of memory`, kurangi angka terbesar pada variabel `sizes` (misalnya ubah `6000` menjadi `4000`), lalu jalankan ulang sel. Jika output GPU bernilai `0`, klik menu **Runtime → Change runtime type**, pilih **T4 GPU**, lalu klik **Save** dan jalankan ulang.

## 9. Sumber

1. Wang, Y. E., Wei, G. Y., & Brooks, D. (2019). Benchmarking TPU, GPU, and CPU Platforms for Deep Learning. *arXiv preprint arXiv:1907.10701*. [https://arxiv.org/abs/1907.10701](https://arxiv.org/abs/1907.10701)
2. Repositori DeepBench (Referensi Benchmark Perangkat Keras AI): https://github.com/facebookresearch/DeepBench
