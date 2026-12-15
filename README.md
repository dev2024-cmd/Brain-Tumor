# EM-Wave S11 Antenna Tumor Detection (AI/ML)

End-to-end supervised ML application for detecting tumor presence from antenna $S_{11}$ return-loss frequency sweeps (`30–70 GHz`), powered by FastAPI, React 18, scikit-learn, and Supabase Postgres.

- **Labels:** `0` = `without_tumor` (healthy), `1` = `with_tumor` (tumor cells present)
- **Models:** Logistic Regression (Base), Support Vector Machine (RBF), Random Forest Classifier
- **Storage:** Supabase Postgres (`predictions`, `custom_sweeps`) with browser `localStorage` cache/fallback and CSV/JSON export

## Local Run

1. Install Python dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. (Optional) Configure Supabase in `.env.local` (copy from `.env.example`):
   ```env
   SUPABASE_URL=https://YOUR_PROJECT_REF.supabase.co
   SUPABASE_SERVICE_ROLE_KEY=YOUR_SUPABASE_SERVICE_ROLE_KEY
   ```
3. Run the app:
   ```powershell
   uvicorn main:app --reload --host 127.0.0.1 --port 8000
   ```
   Or double-click `run_app.bat`. Open `http://127.0.0.1:8000` (API docs at `/docs`).

## Deploy to Vercel + Supabase

1. **Create Supabase tables:**
   Open your Supabase project → **SQL Editor**, paste and run `supabase/schema.sql`.
2. **Push this folder to a GitHub repository** (`.env.local` is gitignored; `backend/artifacts/models.pkl` and `metrics_summary.json` are committed so Vercel loads them immediately).
3. **Import the repo in Vercel** (`https://vercel.com/new`):
   - Vercel automatically detects `main:app` via `main.py` and `pyproject.toml` (zero-config FastAPI).
   - Add **Environment Variables** in Vercel Project Settings:
     - `SUPABASE_URL`
     - `SUPABASE_SERVICE_ROLE_KEY`
   - Click **Deploy**.
