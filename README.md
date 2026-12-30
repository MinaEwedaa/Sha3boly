# Document Humanizer (`doc-humanizer`)

Cache-first `.docx` AI-detection and selective humanization pipeline + lightweight web UI.

## 1. Run Locally

### Backend (FastAPI)
```powershell
cd D:\College\GP\doc-humanizer\backend
.\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8000
```

### Frontend (Static)
Open `D:\College\GP\doc-humanizer\frontend\index.html` or serve it:
```powershell
cd D:\College\GP\doc-humanizer\frontend
python -m http.server 3000
```

## 2. Deploy Backend to Railway
- Root directory: `backend`
- Builder: `Dockerfile` (configured in `backend/railway.toml`, sets `LOW_RAM_MODE=true` and CPU PyTorch)
- Environment variables on Railway:
  - `GEMINI_API_KEY=<your key>`
  - `ALLOWED_ORIGINS=https://<your-vercel-app>.vercel.app`
  - Optional persistent volume mounted at `/app/data` for `pipeline_cache.sqlite`

## 3. Deploy Frontend to Vercel
- Root directory: `frontend` (static site, zero build step)
- Open the deployed site, expand **Backend & API Key Settings**, and paste your Railway URL.
