# Step 7 — FastAPI

> Save this file as `docs/step-07-fastapi.md` in your repo.
> Per the master plan's section 18 and the condensed Step 7 list: required
> endpoints, validation, errors, CORS, tests, Postman. **Output: a
> lightweight API.** "Start with only the endpoints actually required by
> the current step" — so this adds exactly one new endpoint,
> `POST /recommendation`, alongside Step 1's existing `GET /health`.

## 1. Goal

Expose Step 6's recommendation logic as a real HTTP API: validated input,
structured errors, locked-down CORS, and both automated (pytest) and
manual (Postman) verification — while staying genuinely lightweight, per
the spec's explicit instruction not to build a large API surface
unnecessarily.

## 2. What we are building

```
POST /recommendation  { emotion, intent, confidence? }
   -> Pydantic validates against the known 7 emotions / 2 intents (422 if not)
   -> RecommendationService (Python mirror of Step 6's TS logic)
   -> { descriptor: {...}, track: {...} }

Any error (validation, or an unexpected crash) -> one consistent JSON shape:
   { "error": { "code": "...", "message": "..." } }
```

## 3. Why it exists

The spec lists "recommendation orchestration" and "music-provider access"
as backend responsibilities (section 18), and the privacy architecture
explicitly allows "lightweight structured results... e.g. emotion,
confidence, and intent" to reach the backend — this is exactly that: a
small, validated, well-tested surface, nothing more.

**Note on scope**: this step does NOT change Step 6's frontend
`RecommendationService`/`/recommendation-test` page — they still work
exactly as before, calling the local TypeScript logic. Wiring the real UI
to call this new backend endpoint (instead of, or alongside, the local
copy) is Step 8's job ("Frontend Experience"), not this one.

## 4. Prerequisites

- Steps 1–6 complete.
- [Postman](https://www.postman.com/downloads/) installed, to import and
  run the collection this step adds (or use the free
  [Newman](https://www.npmjs.com/package/newman) CLI, which is how this
  step's collection was actually verified — see section 12).

## 5. Tools/dependencies

No new Python packages — FastAPI and Pydantic are already in
`backend/requirements.txt` from Step 1.

## 6. Files/folders

```
backend/app/
├── main.py                        UPDATED: registers the new router +
│                                   error handlers, tightens CORS headers
├── schemas.py                     NEW: Pydantic request/response/error models
├── errors.py                      NEW: structured error handling
├── routers/
│   └── recommendation.py          NEW: POST /recommendation
└── recommendation/                NEW: Python mirror of Step 6's frontend logic
    ├── strategy_map.py             the 14 mappings (same data, same typo fix)
    ├── curated_catalog.py          the actual tracks (same search-fallback placeholders)
    ├── music_provider.py           MusicProvider + CuratedMusicProvider
    └── service.py                  RecommendationService

tests/
└── test_recommendation.py         NEW: 23 total tests (14 combos + validation + CORS + health regression)

postman/
└── EmoTune.postman_collection.json   NEW
```

## 7. Exact commands

Nothing new to install — just run the existing backend as usual:

```powershell
cd C:\projects\emotune\backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

Run the tests from the repo root:
```powershell
cd C:\projects\emotune
pytest
```

## 8. Code architecture explanation (simple language)

- **`schemas.py`** — defines exactly what a request/response looks like.
  `emotion` and `intent` use Python's `Literal` type, so FastAPI itself
  rejects anything outside the 7 known emotions or 2 known intents with a
  422 — before any of our own code even runs.
- **`recommendation/` package** — the same 14 strategy mappings and
  curated-track placeholders from Step 6, just in Python instead of
  TypeScript. Same reasoning as the frontend version: every placeholder
  track is a real, always-valid Spotify search link, not a fabricated
  track ID. **If you curate one side, curate the other to match** — there
  is no automatic sync between the frontend and backend copies.
- **`errors.py`** — makes every error response (a bad request, or even an
  unexpected crash) come back in the exact same shape:
  `{"error": {"code": ..., "message": ...}}`. An unexpected crash never
  leaks internal details — it logs the real error on the server and shows
  the caller a safe, generic message.
- **`routers/recommendation.py`** — the actual endpoint. Thin on purpose:
  validate (handled by schemas.py), call the service, shape the response.
- **`main.py` (updated)** — wires the new router and error handlers in,
  and narrows CORS from allowing any header (`"*"`) to just `Content-Type`
  — V1 has no authentication, so there's no reason to allow more than
  that yet.

## 9. How to run

```powershell
uvicorn app.main:app --reload --port 8000
```
Then either use the Postman collection (section 12) or curl:
```powershell
curl -X POST http://localhost:8000/recommendation -H "Content-Type: application/json" -d "{\"emotion\":\"happy\",\"intent\":\"cheer-me-up\"}"
```

## 10. How to test

```powershell
pytest
```
23 tests: all 14 emotion x intent combinations, optional `confidence`
accepted, `confidence` out of `[0,1]` rejected, an invalid emotion
rejected, an invalid intent rejected, a missing field rejected, CORS
headers present, and Step 1's `/health` still working.

## 11. Expected outputs

- `pytest` reports `23 passed`.
- Every valid `POST /recommendation` returns `200` with a `descriptor` and
  a `track` whose `url` starts with `https://open.spotify.com/`.
- Every invalid request returns `422` with the exact shape
  `{"error": {"code": "validation_error", "message": "..."}}`.

## 12. Postman

Import `postman/EmoTune.postman_collection.json` into Postman (or run it
headlessly with Newman: `npx newman run postman/EmoTune.postman_collection.json`
against a running server). It has 6 requests: `GET /health`, two valid
`POST /recommendation` calls, and three invalid-input cases, each with
assertions already written.

## 13. Common errors

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'app'` running pytest | Run from the repo root, not from `backend/` (same as Step 1) |
| A request returns FastAPI's default verbose validation error instead of our `{"error": ...}` shape | Confirm `register_error_handlers(app)` is actually called in `main.py` before the app starts handling requests |
| CORS error in the browser console | Confirm `CORS_ORIGINS` in `backend/.env` matches your frontend's actual origin, same as Step 1 |
| Postman/Newman shows `ECONNREFUSED` | The server isn't running — start it with `uvicorn app.main:app --port 8000` first |

## 14. Troubleshooting

- If a recommendation looks wrong, check `backend/app/recommendation/strategy_map.py`
  and `curated_catalog.py` first — same troubleshooting order as Step 6,
  just on the Python side now.
- If the frontend's `/recommendation-test` page (Step 6) and this new
  endpoint ever disagree on what a given emotion+intent should return,
  that's expected until the two copies are manually kept in sync — see
  the note in section 8.

## 15. Completion checklist

- [ ] `pytest` passes (23 tests)
- [ ] Postman collection imported and all 6 requests pass (or
      `npx newman run ...` passes)
- [ ] `POST /recommendation` works for a few manual combos via curl or
      Postman
- [ ] CORS still allows your actual frontend origin
- [ ] Existing Steps 1–6 still work
- [ ] `docs/step-07-fastapi.md` saved in the repo

## 16. How this was validated

This step is ordinary backend code with no camera/model dependency, so I
validated it about as thoroughly as possible in this environment:

- **All 23 pytest tests actually run and pass** — a real FastAPI
  `TestClient`, not mocked, exercising all 14 emotion x intent
  combinations plus every validation/error case.
- **The Postman collection was actually run against a live server** using
  Newman (Postman's CLI runner) — not just eyeballed as JSON. All 6
  requests, 6 test scripts, 12 assertions — all passed, for real, over a
  real HTTP connection.
- I caught and fixed one real issue before shipping: the installed
  Starlette version had deprecated `HTTP_422_UNPROCESSABLE_ENTITY` in
  favor of `HTTP_422_UNPROCESSABLE_CONTENT` — switched to the
  non-deprecated constant.

Nothing in this step needed a browser or real camera, so there's no "not
tested" caveat this time.

## 17. What comes next

**Step 8 — Frontend Experience** (the real landing/camera/observation/
result UI flow, tying Steps 4-6 together — and the point where the
frontend would be wired to call this new backend endpoint, if you want
that instead of the local TypeScript copy). Will not start until you say
"start Step 8".
