"""Pydantic schemas for the EmoTune API.

EmotionLabel and Intent are Literal types matching the frontend's
EMOTION_CLASSES (ml/src/labels.py, frontend/src/lib/emotion/labels.ts) and
Intent (frontend/src/lib/recommendation/types.ts) exactly. Keeping them as
Literal, not a bare `str`, means an invalid value is rejected by FastAPI's
own validation (a 422 response) before any of our code runs — this is the
"input validation" and "structured errors" the spec asks for, not
something layered on afterward.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EmotionLabel = Literal["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
Intent = Literal["cheer-me-up", "sit-with-it"]

TrackKind = Literal["track", "album", "playlist", "search-fallback"]


class RecommendationRequest(BaseModel):
    """What the frontend sends after Step 5 confirms an emotion and the user picks an intent.

    Per the privacy rule in docs/architecture.md: only this kind of
    lightweight structured result may reach the backend — never raw
    webcam frames or images.
    """

    emotion: EmotionLabel
    intent: Intent
    # Optional: Step 5's aggregator reports a confidence for "stable"
    # results. Accepted for potential future logging/telemetry use, but
    # never required and never affects which strategy is selected for
    # this version (the strategy mapping depends only on emotion+intent).
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class StrategyDescriptorResponse(BaseModel):
    emotion: EmotionLabel
    intent: Intent
    tags: list[str]
    label: str


class CuratedTrackResponse(BaseModel):
    title: str
    artist: str
    url: str
    kind: TrackKind


class RecommendationResponse(BaseModel):
    descriptor: StrategyDescriptorResponse
    track: CuratedTrackResponse


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    """The one consistent error shape every error response uses, instead of
    each failure mode inventing its own JSON shape."""

    error: ErrorDetail
