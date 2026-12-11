"""The recommendation endpoint — the one new endpoint this step adds
beyond Step 1's GET /health, per "start with only the endpoints actually
required by the current step."
"""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas import (
    CuratedTrackResponse,
    RecommendationRequest,
    RecommendationResponse,
    StrategyDescriptorResponse,
)
from app.recommendation.music_provider import CuratedMusicProvider
from app.recommendation.service import RecommendationService

router = APIRouter()

# A single shared instance is fine: CuratedMusicProvider is a stateless,
# read-only local lookup (no per-request state, no network connection to
# manage).
_service = RecommendationService(CuratedMusicProvider())


@router.post("/recommendation", response_model=RecommendationResponse)
async def post_recommendation(payload: RecommendationRequest) -> RecommendationResponse:
    """Given a confirmed emotion and the user's chosen intent, return one
    concrete recommendation (a strategy descriptor plus a track/playlist).

    `payload.emotion` and `payload.intent` are already validated against
    the known 7 emotions / 2 intents by schemas.py's Literal types before
    this function body ever runs — an invalid value never reaches here,
    it gets a structured 422 from the validation error handler instead.
    """
    result = await _service.get_recommendation(payload.emotion, payload.intent)

    return RecommendationResponse(
        descriptor=StrategyDescriptorResponse(
            emotion=result.descriptor.emotion,
            intent=result.descriptor.intent,
            tags=result.descriptor.tags,
            label=result.descriptor.label,
        ),
        track=CuratedTrackResponse(
            title=result.track.title,
            artist=result.track.artist,
            url=result.track.url,
            kind=result.track.kind,
        ),
    )
