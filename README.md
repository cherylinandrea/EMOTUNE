# EmoTune

A privacy-conscious, emotion-aware music recommendation web app.

Webcam frames stay in the browser. Face detection and emotion inference run
locally. Only small structured results (emotion, confidence, intent) can reach
the backend.

## Status

V1 in progress. See `docs/development-plan.md`.

## Quick start

Backend:

    cd backend
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements-dev.txt
    uvicorn app.main:app --reload --port 8000

Frontend:

    cd frontend
    npm install
    npm run dev

Tests (from repo root, backend venv active):

    pytest
