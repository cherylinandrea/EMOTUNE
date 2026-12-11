"""The 14 emotion+intent -> strategy mappings from the master spec's
section 13 — a Python mirror of frontend/src/lib/recommendation/strategyMap.ts.

Kept as data (a dict), not if/else branches, for the same reason as the
frontend version: adding or tuning a mapping should never mean hunting
through logic. If you change one side, change the other to match — there
is no automatic sync between the Python and TypeScript copies.

Same one correction as the frontend: "accesssible" (a typo in the source
spec, Neutral + Cheer me up) is fixed to "accessible" here too.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas import EmotionLabel, Intent

EMOTION_CLASSES: tuple[EmotionLabel, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

INTENTS: tuple[Intent, ...] = ("cheer-me-up", "sit-with-it")


@dataclass(frozen=True)
class StrategyDescriptor:
    emotion: EmotionLabel
    intent: Intent
    tags: list[str]
    label: str


def _entry(emotion: EmotionLabel, intent: Intent, label: str, tags: list[str]) -> tuple[str, StrategyDescriptor]:
    return f"{emotion}:{intent}", StrategyDescriptor(emotion=emotion, intent=intent, tags=tags, label=label)


_STRATEGY_MAP: dict[str, StrategyDescriptor] = dict(
    [
        _entry("sad", "cheer-me-up", "Upbeat & Warm", ["upbeat", "warm", "energetic", "major-key"]),
        _entry("sad", "sit-with-it", "Acoustic & Calm", ["acoustic", "calm", "emotional", "warm"]),
        _entry("angry", "cheer-me-up", "Energetic & Positive", ["energetic", "positive"]),
        _entry("angry", "sit-with-it", "Ambient & Calming", ["ambient", "calming", "low-energy"]),
        _entry("happy", "cheer-me-up", "Upbeat & Joyful", ["upbeat", "joyful"]),
        _entry("happy", "sit-with-it", "Warm & Mellow", ["warm", "mellow"]),
        _entry("fear", "cheer-me-up", "Reassuring & Gentle", ["reassuring", "uplifting", "gentle"]),
        _entry("fear", "sit-with-it", "Ambient & Soothing", ["ambient", "soothing"]),
        _entry("neutral", "cheer-me-up", "Upbeat & Accessible", ["upbeat", "accessible"]),
        _entry("neutral", "sit-with-it", "Calm & Instrumental", ["calm", "instrumental"]),
        _entry("surprise", "cheer-me-up", "Energetic & Diverse", ["energetic", "diverse"]),
        _entry("surprise", "sit-with-it", "Exploratory & Atmospheric", ["exploratory", "atmospheric"]),
        _entry("disgust", "cheer-me-up", "Familiar & Upbeat", ["familiar", "upbeat"]),
        _entry("disgust", "sit-with-it", "Mellow & Neutralizing", ["mellow", "neutralizing"]),
    ]
)


def get_strategy_descriptor(emotion: EmotionLabel, intent: Intent) -> StrategyDescriptor:
    """Look up the strategy descriptor for an emotion+intent pair.

    Raises KeyError if given a value outside the known 7 emotions / 2
    intents. In practice this should be unreachable through the API itself
    — Pydantic's Literal types in schemas.py already reject anything else
    with a 422 before this function is ever called — but this function is
    also used directly by tests and should never silently return None.
    """
    key = f"{emotion}:{intent}"
    if key not in _STRATEGY_MAP:
        raise KeyError(f"No strategy descriptor for emotion={emotion!r} intent={intent!r}")
    return _STRATEGY_MAP[key]


def get_all_strategy_descriptors() -> list[StrategyDescriptor]:
    return [get_strategy_descriptor(emotion, intent) for emotion in EMOTION_CLASSES for intent in INTENTS]
