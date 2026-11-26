# NoxCitra — Reveal the unseen

**Aplikasi peningkatan visibilitas citra low-light untuk gambar dan rekaman CCTV.** Dibangun dengan Python, OpenCV, dan Streamlit.

## Fitur

- Gambar: unggah JPG/PNG atau pilih dari 15 pasangan contoh LOL eval15.
- Perbandingan Before / After (slider geser atau berdampingan).
- Visualisasi Adaptive Gamma → CLAHE pada kanal L ruang LAB → Bilateral Filter.
- Histogram kanal luminansi, metrik SD / IE / AG, dan PSNR / SSIM saat tersedia pasangan referensi.
- Pengolahan video MP4/AVI per frame, pratinjau serta ekspor MP4 yang ramah browser (jika codec tersedia).
- Mode standar hasil kalibrasi dan pengaturan eksperimen lewat sidebar.

## Jalankan secara publik dengan alamat tetap

Baca **[CARA_DEPLOY.md](CARA_DEPLOY.md)** untuk langkah paling mudah upload ke GitHub, lalu deploy di Streamlit Community Cloud.

**Pengaturan penting:** Pilih **Python 3.12**, branch `main`, entrypoint `app.py` dan custom subdomain `noxcitra` *jika tersedia*.

## Menjalankan di laptop

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Pengujian

```bash
python -m unittest discover -s tests -v
```

Pada 15 pasang citra LOL eval15 dan parameter standar, rerata acuan evaluasi metode usulan adalah **PSNR 16,5299 dB** dan **SSIM 0,7145**. Nilai pada gambar atau video baru bisa berbeda. Skor kecepatan pemrosesan dipengaruhi hardware dan bukan jaminan real-time.

## Batasan hosting gratis

- Unggahan gambar maksimum **20 MB** dan 12 MP; video **40 MB**, maksimal **600 frame** dengan resolusi output dibatasi ke 1280 × 720.
- Video tidak menyertakan suara sumber. Rekaman sangat panjang sebaiknya diproses di perangkat lokal.
- Komputasi dilakukan pada server; gunakan hanya file yang boleh diunggah dan tidak sensitif.
- Hosting gratis dapat tidur setelah tidak ada kunjungan. Link tetap, tetapi aplikasi mungkin membutuhkan waktu saat pertama dibuka kembali.

## Penggunaan dataset

Paket menyertakan sampel dari **LOL dataset** untuk pengujian pendidikan. Pastikan syarat penggunaan dan redistribusi dataset terpenuhi sebelum menjadikan repository publik. Repository **Private** dianjurkan ketika ketentuan distribusi belum jelas.

Metode ini adalah **pemrosesan citra klasik**, bukan AI yang membuat ulang informasi yang hilang. Peningkatan kecerahan tidak menjamin detail asli yang sebelumnya tidak terekam akan muncul.
