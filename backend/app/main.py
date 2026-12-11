from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.errors import register_error_handlers
from app.routers import recommendation

settings = get_settings()

app = FastAPI(title="EmoTune API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    # UPDATED (Step 7): narrowed from ["*"] to just what the frontend
    # actually sends. V1 has no auth, so no Authorization header is
    # needed; if that changes later, add it here explicitly rather than
    # reopening the wildcard.
    allow_headers=["Content-Type"],
)

register_error_handlers(app)
app.include_router(recommendation.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "emotune-backend",
        "env": settings.app_env,
    }
