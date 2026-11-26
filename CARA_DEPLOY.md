# Cara membuat link tetap NoxCitra — Panduan pemula

Kamu tidak perlu Google Colab atau Cloudflare setelah berhasil melakukan deployment ini.

## A. Siapkan file di komputer

1. Download `NoxCitra_Deploy_GitHub.zip` dan **ekstrak** di komputer.
2. Buka folder hasil ekstraksi `NoxCitra_Deploy_GitHub`.
3. Pastikan file `app.py` dan `requirements.txt` terlihat, bersama folder `assets`, `samples`, dan `.streamlit`.

## B. Buat repository GitHub

1. Buka https://github.com dan login/daftar.
2. Klik **New repository** (atau https://github.com/new).
3. Isi **Repository name**: `noxcitra`.
4. **Private** disarankan jika belum mengecek hak redistribusi dataset contoh; Streamlit dapat meminta otorisasi GitHub tambahan untuk repository private.
5. Klik **Create repository**, dan jika memungkinkan jangan mengaktifkan opsi awal README agar upload lebih mudah.
6. Pada halaman repository, klik tautan **uploading an existing file** (atau menu **Add file → Upload files**).
7. **PENTING:** unggah **isi folder hasil ekstraksi**, BUKAN ZIP-nya. Di Chrome, kamu dapat menyeret seluruh file dan subfolder dari folder `NoxCitra_Deploy_GitHub` ke halaman GitHub. Pastikan subfolder `assets/`, `samples/eval15/low/`, `samples/eval15/high/`, dan `.streamlit/config.toml` ikut terunggah.
8. Klik **Commit changes**.
9. Periksa repository: `app.py` harus langsung di tingkat teratas, jangan di dalam folder lain.

## C. Deploy di Streamlit Community Cloud

1. Buka https://share.streamlit.io/ lalu login dengan GitHub.
2. Izinkan akses ke repository jika diminta (terutama jika repository private).
3. Klik **Create app → Yup, I have an app**.
4. Pilih repository `noxcitra`, branch **main**, dan file aplikasi **app.py**.
5. Pada **App URL**, coba nama **noxcitra** (jika belum digunakan). Jika nama sudah dipakai, pilih variasi seperti `noxcitra-vision`.
6. Di **Advanced settings**, pilih **Python 3.12**. Biarkan bagian Secrets kosong (aplikasi ini tidak butuh token API).
7. Klik **Deploy** dan perhatikan prosesnya sampai aplikasi tampil.
8. Jika berhasil, simpan link `.streamlit.app` yang muncul. Link itu tidak berubah setiap kali aplikasi diakses, selama aplikasinya masih dikelola di akun kamu.
9. Jika repository kamu **Private** tetapi dosen atau teman ingin membuka aplikasi tanpa login, buka **App settings → Sharing** lalu pilih **This app is public and searchable**. Repository di GitHub tetap private; aplikasi dapat dibuat public secara terpisah.

## D. Jika muncul error

- **ModuleNotFoundError:** pastikan `requirements.txt` di tingkat atas repository.
- **FileNotFoundError gambar/logo:** periksa folder `assets`, `samples` dan nama file (huruf besar-kecil berpengaruh di Linux).
- **Kesalahan instal OpenCV:** pastikan `requirements.txt` memakai `opencv-python-headless`, bukan dua paket OpenCV sekaligus.
- **Video tidak bisa diputar:** file H.264 membutuhkan `ffmpeg`; pastikan `packages.txt` tersedia, atau gunakan video MP4 yang didukung browser.
- **Aplikasi tidur (sleep):** buka kembali URL aplikasi dan pilih bangunkan aplikasi jika ditawarkan.
- **Halaman error umum:** di halaman aplikasi klik **Manage app → Logs** untuk melihat pesan spesifik. Kirim bagian error ke ChatGPT untuk diperbaiki.

## E. Mengubah kode nanti

Ubah `app.py` atau file lain di GitHub dan **Commit changes**. Streamlit Community Cloud biasanya memulai pembaruan otomatis dari commit terbaru. Tidak perlu menjalankan Colab.

**Keamanan:** Jangan pernah mengunggah password, token GitHub, file `.env`, atau `.streamlit/secrets.toml` ke repository. Jangan menggunakan rekaman CCTV privat/sensitif dalam aplikasi publik.

Referensi resmi:
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository
