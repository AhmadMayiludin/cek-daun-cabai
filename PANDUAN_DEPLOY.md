# Cara publikasi "Cek Daun Cabai" ke Streamlit (gratis)

Isi folder ini:
- `app.py` — kode website
- `models/` — bobot 3 model (fp16, total ±114 MB; tiap file < 100 MB)
- `info_model.json` — skor macro-F1 tiap model
- `requirements.txt` — pustaka yang dipasang server Streamlit

## Coba di laptop dulu
```
cd "D:\TUGAS AKHIR 2026\web_streamlit"
python -m streamlit run app.py
```
Buka http://localhost:8501

## 1. Taruh di GitHub
File model 53 MB tidak bisa diunggah lewat tombol "Upload files" di web GitHub (batas 25 MB),
jadi pakai perintah git:

1. Buat akun di github.com (kalau belum), lalu klik **New repository**.
   Nama misalnya `cek-daun-cabai`, pilih **Private** atau Public, JANGAN centang "Add a README". Klik **Create repository**.
2. Di PowerShell (ganti `USERNAME` dengan username GitHub):
```
cd "D:\TUGAS AKHIR 2026\web_streamlit"
git init
git add .
git commit -m "Website Cek Daun Cabai"
git branch -M main
git remote add origin https://github.com/USERNAME/cek-daun-cabai.git
git push -u origin main
```
   Saat push pertama, akan muncul jendela login GitHub — login di situ.

## 2. Deploy di Streamlit Community Cloud
1. Buka https://share.streamlit.io lalu **Continue with GitHub**.
2. Klik **Create app** → **Deploy a public app from GitHub**.
3. Isi: Repository = `USERNAME/cek-daun-cabai`, Branch = `main`, Main file path = `app.py`.
4. App URL: tulis nama yang diinginkan, misalnya `cek-daun-cabai` → jadi `cek-daun-cabai.streamlit.app`.
5. (Opsional) **Advanced settings** → Python version bebas (3.12–3.14).
6. Klik **Deploy**. Pemasangan pertama ±5–10 menit (memasang PyTorch).

## Catatan
- App gratis akan "tidur" kalau lama tidak dibuka; buka link-nya lalu klik tombol bangunkan, tunggu ±1 menit.
- Kalau ubah `app.py`, cukup `git add . && git commit -m "ubah" && git push` — Streamlit memperbarui otomatis.
- Data latih TIDAK ikut diunggah, hanya bobot model.
