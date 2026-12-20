# Deploy ke Render.com — Langkah Lengkap

## Prasyarat
- Akun GitHub (gratis): https://github.com
- Akun Render (gratis, tidak butuh kartu kredit): https://render.com

---

## Langkah 1 — Push ke GitHub

Buka terminal di folder `Deploy/`, jalankan satu per satu:

```bash
git init
git add .
git commit -m "Initial deploy: SPK Dashboard Kelompok 2"
```

Buat repo baru di GitHub:
- Buka https://github.com/new
- Repository name: `spk-dashboard` (atau nama lain)
- Visibility: **Public** (agar Render bisa akses di free tier)
- **Jangan** centang "Add README" — kita sudah punya
- Klik **Create repository**

GitHub akan menampilkan perintah push. Jalankan:

```bash
git remote add origin https://github.com/USERNAME/spk-dashboard.git
git branch -M main
git push -u origin main
```

---

## Langkah 2 — Deploy di Render

1. Buka https://render.com → klik **New +** → pilih **Web Service**
2. Klik **Connect a repository** → pilih repo `spk-dashboard` yang baru dibuat
3. Render akan otomatis mendeteksi `render.yaml` — klik **Apply**
4. Atau isi manual:
   - **Name:** `spk-dashboard-kelompok2`
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:server --workers 1 --threads 2 --timeout 120`
   - **Instance Type:** `Free`
5. Klik **Create Web Service**

---

## Langkah 3 — Tunggu Build

Build pertama ~5–8 menit (install dependencies + load data saat startup).

Monitor di tab **Logs** di dashboard Render. Siap ketika muncul:
```
[INFO] Listening at: http://0.0.0.0:10000
```

URL dashboard: `https://spk-dashboard-kelompok2.onrender.com`
(nama subdomain sesuai nama service yang kamu beri)

---

## Catatan Penting

### Cold Start
Render free tier mematikan app setelah **15 menit tidak ada request**.
Request berikutnya akan butuh ~30–40 detik untuk "bangun" kembali.

**Solusi untuk presentasi:** Buka URL dashboard ~2 menit sebelum presentasi
agar app sudah aktif saat dosen membukanya.

### Update Dashboard
Setiap kali ada perubahan, cukup:
```bash
git add .
git commit -m "Update: deskripsi perubahan"
git push origin main
```
Render otomatis rebuild dan redeploy.

### Jika Build Gagal
Error paling umum:

| Error | Solusi |
|---|---|
| `ModuleNotFoundError` | Pastikan semua package ada di `requirements.txt` |
| `gunicorn: command not found` | Sudah ada di `requirements.txt` — pastikan ter-push |
| `Worker timeout` | Sudah di-handle: `--timeout 120` di start command |
| `No such file or directory: data/...` | Pastikan folder `data/` ter-push (cek `.gitignore`) |
