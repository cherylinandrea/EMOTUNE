"""The actual tracks/playlists the backend hands back for each of the 14
strategies — a Python mirror of
frontend/src/lib/recommendation/curatedCatalog.ts.

Same reasoning as the frontend copy: every entry starts as a real, always-
valid Spotify search-results URL built from that strategy's own tags, so
the API never returns a broken link — but it's a starter placeholder, not
an actual curated pick.

TO CURATE: replace an entry's value directly, right here, e.g.

    "happy:cheer-me-up": CuratedTrack(
        title="Walking on Sunshine",
        artist="Katrina & The Waves",
        url="https://open.spotify.com/track/05dMXabOTBqdFdhq6ANkD5",
        kind="track",
    ),

If you curate one side (frontend or backend), curate the other to match —
there is no automatic sync between them. Depending on how Step 8 wires the
frontend to this API, you may end up only needing to maintain one copy;
until then, keep both current.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote

from app.schemas import EmotionLabel, Intent, TrackKind
from app.recommendation.strategy_map import get_strategy_descriptor


@dataclass(frozen=True)
class CuratedTrack:
    title: str
    artist: str
    url: str
    kind: TrackKind


def _spotify_search_url(query: str) -> str:
    return f"https://open.spotify.com/search/{quote(query)}"


def _placeholder(emotion: EmotionLabel, intent: Intent) -> CuratedTrack:
    descriptor = get_strategy_descriptor(emotion, intent)
    query = " ".join(descriptor.tags) + " songs"
    return CuratedTrack(
        title=f"{descriptor.label} — search results",
        artist="Various Artists",
        url=_spotify_search_url(query),
        kind="search-fallback",
    )


_CURATED_CATALOG: dict[str, CuratedTrack] = {
    "sad:cheer-me-up": _placeholder("sad", "cheer-me-up"),
    "sad:sit-with-it": _placeholder("sad", "sit-with-it"),
    "angry:cheer-me-up": _placeholder("angry", "cheer-me-up"),
    "angry:sit-with-it": _placeholder("angry", "sit-with-it"),
    "happy:cheer-me-up": _placeholder("happy", "cheer-me-up"),
    "happy:sit-with-it": _placeholder("happy", "sit-with-it"),
    "fear:cheer-me-up": _placeholder("fear", "cheer-me-up"),
    "fear:sit-with-it": _placeholder("fear", "sit-with-it"),
    "neutral:cheer-me-up": _placeholder("neutral", "cheer-me-up"),
    "neutral:sit-with-it": _placeholder("neutral", "sit-with-it"),
    "surprise:cheer-me-up": _placeholder("surprise", "cheer-me-up"),
    "surprise:sit-with-it": _placeholder("surprise", "sit-with-it"),
    "disgust:cheer-me-up": _placeholder("disgust", "cheer-me-up"),
    "disgust:sit-with-it": _placeholder("disgust", "sit-with-it"),
}


def get_curated_track(emotion: EmotionLabel, intent: Intent) -> CuratedTrack:
    key = f"{emotion}:{intent}"
    if key not in _CURATED_CATALOG:
        raise KeyError(f"No curated track for emotion={emotion!r} intent={intent!r}")
    return _CURATED_CATALOG[key]
