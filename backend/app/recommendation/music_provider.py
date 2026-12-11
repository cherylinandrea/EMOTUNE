"""MusicProvider is the seam between "what strategy fits this mood" and
"what actual song/playlist do we hand back" — mirrors
frontend/src/lib/recommendation/musicProvider.ts. Spotify is a content
provider, not the recommendation intelligence; a future
SpotifySearchProvider must be swappable in without RecommendationService
(or anything that calls it) changing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.recommendation.curated_catalog import CuratedTrack, get_curated_track
from app.recommendation.strategy_map import StrategyDescriptor


class MusicProvider(ABC):
    @abstractmethod
    async def get_recommendation(self, descriptor: StrategyDescriptor) -> CuratedTrack:
        ...


class CuratedMusicProvider(MusicProvider):
    """V1's default (and only) provider: a local lookup, no network dependency."""

    async def get_recommendation(self, descriptor: StrategyDescriptor) -> CuratedTrack:
        return get_curated_track(descriptor.emotion, descriptor.intent)
