"""The single entry point the API router calls — mirrors
frontend/src/lib/recommendation/recommendationService.ts.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas import EmotionLabel, Intent
from app.recommendation.strategy_map import StrategyDescriptor, get_strategy_descriptor
from app.recommendation.curated_catalog import CuratedTrack
from app.recommendation.music_provider import MusicProvider


@dataclass(frozen=True)
class Recommendation:
    descriptor: StrategyDescriptor
    track: CuratedTrack


class RecommendationService:
    def __init__(self, provider: MusicProvider):
        self._provider = provider

    async def get_recommendation(self, emotion: EmotionLabel, intent: Intent) -> Recommendation:
        descriptor = get_strategy_descriptor(emotion, intent)
        track = await self._provider.get_recommendation(descriptor)
        return Recommendation(descriptor=descriptor, track=track)
