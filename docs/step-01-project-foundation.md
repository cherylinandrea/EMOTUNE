# Step 1 — Project Foundation

> Save this file as `docs/step-01-project-foundation.md` inside your `emotune` repo.

## Goal
Get a small but working skeleton running on your laptop: a website (Next.js), a server (FastAPI), and one link between them (`/health`). No emotion detection yet.

## What we are building
- One Git repository called `emotune` with all the folders the project will ever need.
- A **backend** (FastAPI) with one endpoint: `GET /health` → `{"status": "ok"}`.
- A **frontend** (Next.js) with one page that asks the backend "are you alive?" and shows **connected** or **unreachable**.
- A basic GitHub Actions check that runs tests and builds on every push.

## Why it exists
Every later step (ML, camera, recommendations) plugs into this skeleton. If the skeleton is solid, later problems are easy to locate.

## Prerequisites
- Windows + VS Code
- Git (`git --version`)
- Python 3.10, 3.11 or 3.12 (`python --version`)
- Node.js LTS + npm (`node --version`, `npm --version`)
- A free GitHub account

## Tools/dependencies
| Part | Tool |
|---|---|
| Backend | FastAPI, Uvicorn, pydantic-settings |
| Backend tests | pytest, httpx |
| Frontend | Next.js, React, TypeScript, Tailwind CSS |
| CI | GitHub Actions (free tier) |

All free. No paid services.

## Files/folders changed
```
emotune/
├── .github/workflows/ci.yml
├── backend/
│   ├── app/__init__.py
│   ├── app/config.py
│   ├── app/main.py
│   ├── requirements.txt
│   └── requirements-dev.txt
├── frontend/            (created by create-next-app)
│   └── src/app/page.tsx (replaced)
├── ml/
│   ├── README.md
│   └── requirements.txt
├── tests/test_health.py
├── docs/                (8 placeholder files + this guide)
├── .env.example
├── .gitignore
├── docker-compose.yml   (placeholder)
├── pytest.ini
└── README.md
```

## Exact commands
Follow the chat message for the full list. In short:
1. Create the `emotune` folder and run `git init`.
2. Create the folders (`backend`, `ml`, `tests`, `docs`, `.github\workflows`).
3. Create the Next.js app: `npx create-next-app@latest frontend ...`
4. Create the backend virtual environment and install `requirements-dev.txt`.
5. Paste the code files from the chat into the paths listed above.
6. Copy `.env.example` values into `backend\.env` and `frontend\.env.local`.
7. Run both servers, run `pytest`, make the first commit.

## Code explanation (very simple)
- **`backend/app/main.py`** — creates the server. It has one door, `/health`, that answers "ok". It also allows the website (running on port 3000) to talk to it. This permission is called CORS.
- **`backend/app/config.py`** — reads settings (like which website addresses are allowed) from environment variables so nothing secret or environment-specific is hard-coded.
- **`tests/test_health.py`** — two small checks: `/health` answers "ok", and the website address is allowed by CORS.
- **`frontend/src/app/page.tsx`** — the home page. When it opens, it calls the backend's `/health` and shows the result.
- **`.github/workflows/ci.yml`** — a robot on GitHub that runs the backend tests and builds the frontend whenever you push code.
- **`.gitignore`** — tells Git which files to never upload (passwords, virtual environments, `node_modules`).
- **`.env.example`** — a list of the settings the project needs, with safe example values. The real `.env` files stay on your laptop only.

## Environment variables
| Variable | Where | Example | Meaning |
|---|---|---|---|
| `APP_ENV` | `backend/.env` | `development` | Which mode the server runs in |
| `CORS_ORIGINS` | `backend/.env` | `http://localhost:3000` | Website addresses allowed to call the backend (comma-separated) |
| `NEXT_PUBLIC_API_URL` | `frontend/.env.local` | `http://localhost:8000` | Where the website finds the backend |

## How to run
Open **two** terminals in VS Code.

Terminal 1 — backend:
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

Terminal 2 — frontend:
```powershell
cd frontend
npm run dev
```

## How to test
From the repo root, with the backend venv active:
```powershell
pytest
```
Frontend checks:
```powershell
cd frontend
npm run lint
npm run build
```

## Expected result
- `http://localhost:8000/health` shows `{"status":"ok", ...}`
- `http://localhost:8000/docs` shows the auto-generated API page
- `http://localhost:3000` shows "EmoTune" and **Backend: connected**
- `pytest` prints `2 passed`
- After pushing, the GitHub **Actions** tab shows a green check

## Common errors
| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again |
| `python` is not recognized | Reinstall Python and tick "Add to PATH", or use `py -3.12` instead of `python` |
| Page says **unreachable** | Backend is not running, or the port/URL is wrong. Check `NEXT_PUBLIC_API_URL`; restart `npm run dev` after changing it |
| Browser console shows a CORS error | `CORS_ORIGINS` in `backend/.env` must exactly match the website address; restart uvicorn |
| `ModuleNotFoundError: No module named 'app'` when running pytest | Run `pytest` from the repo root (where `pytest.ini` lives) |
| Port 8000 or 3000 already in use | Close the other program, or use another port and update `.env` values |

## Troubleshooting
- Test the backend alone first (`/health` in the browser) before blaming the frontend.
- Test the frontend alone next (it should load even if the backend is off, showing "unreachable").
- Environment variable changes need a server restart.
- If `npm run build` fails in CI but works locally, check that the Node versions are similar.

## Completion checklist
- [ ] Repo has all folders and is pushed to GitHub
- [ ] Backend runs and `/health` works
- [ ] Frontend runs and shows "connected"
- [ ] `pytest` passes (2 tests)
- [ ] `npm run lint` and `npm run build` pass
- [ ] GitHub Actions run is green
- [ ] No `.env` file was committed (`git status` shows none)

## What comes next
**Step 2 — ML Training** (FER2013 dataset, preprocessing, EfficientNetV2-S fine-tuning, metrics). It will not start until you say so.
