# EmoTune

An AI-powered, privacy-conscious, emotion-aware music recommendation web app that detects facial expressions through a webcam and suggests mood-based songs from Spotify.

Webcam frames stay in the browser. Face detection and emotion inference run locally. Only small structured results (emotion, confidence, intent) can reach the backend.

## Status

V1 in progress. See `docs/development-plan.md`.

## Quick start

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend

Open a separate terminal from the repository root:

```powershell
cd frontend
npm install
npm run dev
```

### Tests

Run from the repository root with the backend virtual environment activated:

```powershell
pytest
```
