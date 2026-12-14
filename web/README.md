# Zomato Order Intelligence

## Local operation

The interface and backend run locally without an API key or downloaded model weights. Set `ZOI_OFFLINE=1` to disable cloud-provider paths. When Qwen or the cross-encoder is not installed, the backend uses the documented deterministic answer and hybrid-retrieval fallbacks.

Optional local model weights can be downloaded with `PYTHONPATH=. python scripts/setup_local_models.py` when sufficient disk space and network access are available. Model-backed results are only reported when those weights are present and used.

The frontend calls same-origin Next.js API routes. On Vercel, those routes run TypeScript replicas exported from the saved Python pipelines; local development proxies prediction and status calls to FastAPI. A checked-in 200-row parity fixture verifies that the TypeScript ETA and cancellation predictions match the current Python artifacts. Support uses the configured provider path in the hosted app and FastAPI locally. Analysis sections with no API endpoint are labeled as saved project results.

## Vercel environment variables

Deploy the `web/` directory as the Vercel project root. Keep `NEXT_PUBLIC_API_BASE_URL=/api`; the app's server routes handle hosted requests. Set provider credentials only as server environment variables (never prefix them with `NEXT_PUBLIC_`): `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_API_TOKEN`. The default model IDs are `GEMINI_MODEL=gemini-3.5-flash-lite` and `CLOUDFLARE_AI_MODEL=@cf/zai-org/glm-4.7-flash`. Google lists Gemini 3.6 Flash and Gemini 3.5 Flash-Lite as separate models; there is no `gemini-3.6-flash-lite` model ID.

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

`npm run build` creates the production frontend build. `npm run build:static` exports a static frontend to `web/out` for local packaging. Generated install icons are derived from the supplied icon and remain ignored by Git. The loading screens use still stickers, and the startup screen stays visible for two seconds.

## Visual assets

The demo includes the supplied 256×256 brand icon, 1600×600 banner, eight mascot stickers, and four support stickers in `public/brand/` and `public/mascots/`. These image files are included in this visual demo so a fresh clone renders the same design. Remove them before a submission that must follow the capstone brief's text-only asset rule.

To regenerate TypeScript model artifacts and the checked-in 200-row Python parity fixture after saved model changes, run `PYTHONPATH=. python web/tools/export_models.py` from the repository root, then run `npm test` and `npm run build` from `web/`. The exporter reads the saved pipelines and does not change `models/` or `data/`.
