# Zomato Order Intelligence

The frontend is a Next.js app that calls the repository's FastAPI backend for live ETA, cancellation-risk, health, model-info, and support responses. Analysis sections that have no API endpoint are clearly labeled as saved project results.

## Run the frontend and backend locally

Use two PowerShell terminals from the repository root. Python setup is needed once on a fresh checkout; the project requires Python 3.12 and the pinned packages in `requirements.txt`.

### Terminal 1: start FastAPI

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If `.venv` is already set up, skip the first three commands. Keep this terminal open. The backend loads the saved models from `models/`. If the ignored local Chroma support index is missing, prediction routes still work and the support API reports its safe fallback; rebuild the index with `python scripts/partD_build_index.py` when needed.

### Terminal 2: start Next.js

```powershell
Set-Location .\web
npm ci
if (!(Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm run dev
```

Open **http://localhost:3000**. The development server proxies `/api/*` to FastAPI on `127.0.0.1:8000`, so the browser uses one origin and does not need backend CORS changes. The app's settings default to `/api` in development. Do not replace it with a direct backend URL unless that server allows the frontend origin.

## Build and checks

Run these from `web/`:

```powershell
npm run lint
npx tsc --noEmit
npm test
npm run build
```

The build statically exports the frontend to `web/out`; generated install icons are derived from the supplied icon and remain ignored by Git. The loading screens use still stickers, and the startup screen stays visible for two seconds.

## Visual assets

The demo includes the supplied 256×256 brand icon, 1600×600 banner, eight mascot stickers, and four support stickers in `public/brand/` and `public/mascots/`. These image files are included in this visual demo so a fresh clone renders the same design. Remove them before a submission that must follow the capstone brief's text-only asset rule.

## GitHub Pages and backend hosting

The GitHub Actions workflow is configured to publish the static frontend at **https://yashraj-personal.github.io/zomato-order-intelligence/** when GitHub Pages is set to use GitHub Actions. GitHub Pages serves only the frontend; it does not run this repository's Python API. To use live predictions on the hosted page, deploy FastAPI separately, set the frontend API URL in Settings to that public API address, and configure the backend to allow the Pages origin through CORS. Local runs use the development proxy and do not need that extra CORS setup.

The frontend does not contain API keys or other credentials. Never put private values in `NEXT_PUBLIC_*` settings.
