"""Real-time listening session mood trajectory & adaptive playlist sequencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class TrajectoryArc(StrEnum):
    """Target energy/valence progression curve for a listening session."""

    WARM_UP = "warm_up"
    COOL_DOWN = "cool_down"
    PEAK_ARC = "peak_arc"
    STEADY_VIBE = "steady_vibe"
    MOOD_LIFT = "mood_lift"


_MOOD_TAG_COORDS: dict[str, tuple[float, float, float]] = {
    "energetic": (0.88, 0.78, 128.0),
    "upbeat": (0.82, 0.85, 124.0),
    "bright": (0.72, 0.88, 118.0),
    "intense": (0.94, 0.42, 138.0),
    "driving": (0.85, 0.62, 130.0),
    "dance": (0.86, 0.80, 125.0),
    "warm": (0.55, 0.72, 106.0),
    "chill": (0.32, 0.62, 92.0),
    "calm": (0.22, 0.65, 84.0),
    "ambient": (0.18, 0.55, 78.0),
    "dreamy": (0.35, 0.58, 95.0),
    "moody": (0.42, 0.30, 98.0),
    "melancholic": (0.28, 0.22, 86.0),
    "dark": (0.58, 0.20, 112.0),
    "nostalgic": (0.45, 0.52, 102.0),
}


@dataclass(frozen=True)
class MoodPoint:
    """Normalized energy/valence/tempo coordinate for a track or artist."""

    item_id: str
    title: str
    energy: float
    valence: float
    tempo_bpm: float = 110.0
    mood_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.item_id.strip():
            raise ValueError("item_id must not be empty")
        if not self.title.strip():
            raise ValueError("title must not be empty")
        if not (0.0 <= self.energy <= 1.0):
            raise ValueError("energy must be in [0.0, 1.0]")
        if not (0.0 <= self.valence <= 1.0):
            raise ValueError("valence must be in [0.0, 1.0]")
        if self.tempo_bpm <= 0.0:
            raise ValueError("tempo_bpm must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "title": self.title,
            "energy": round(self.energy, 4),
            "valence": round(self.valence, 4),
            "tempo_bpm": round(self.tempo_bpm, 2),
            "mood_tags": list(self.mood_tags),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MoodPoint:
        return cls(
            item_id=str(payload["item_id"]),
            title=str(payload["title"]),
            energy=float(payload["energy"]),
            valence=float(payload["valence"]),
            tempo_bpm=float(payload.get("tempo_bpm", 110.0)),
            mood_tags=tuple(str(t) for t in payload.get("mood_tags", ())),
        )


def infer_mood_point(
    item_id: str,
    title: str,
    mood_tags: tuple[str, ...] | list[str] = (),
) -> MoodPoint:
    """Infer normalized (energy, valence, tempo_bpm) coordinates from mood tags."""
    clean_tags = tuple(t.strip() for t in mood_tags if str(t).strip())
    matched = [
        _MOOD_TAG_COORDS[t.lower()] for t in clean_tags if t.lower() in _MOOD_TAG_COORDS
    ]
    if not matched:
        return MoodPoint(
            item_id=item_id,
            title=title,
            energy=0.5,
            valence=0.5,
            tempo_bpm=110.0,
            mood_tags=clean_tags,
        )
    energy = sum(c[0] for c in matched) / len(matched)
    valence = sum(c[1] for c in matched) / len(matched)
    tempo = sum(c[2] for c in matched) / len(matched)
    return MoodPoint(
        item_id=item_id,
        title=title,
        energy=energy,
        valence=valence,
        tempo_bpm=tempo,
        mood_tags=clean_tags,
    )


@dataclass(frozen=True)
class SequencedPlaylist:
    """Adaptively sequenced listening session playlist with smoothness metrics."""

    session_id: str
    arc: TrajectoryArc
    items: tuple[MoodPoint, ...]
    smoothness_score: float
    arc_adherence_score: float
    mean_step_distance: float
    generated_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "arc": self.arc.value,
            "item_count": len(self.items),
            "items": [item.to_dict() for item in self.items],
            "smoothness_score": round(self.smoothness_score, 6),
            "arc_adherence_score": round(self.arc_adherence_score, 6),
            "mean_step_distance": round(self.mean_step_distance, 6),
            "generated_at": self.generated_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SequencedPlaylist:
        return cls(
            session_id=str(payload["session_id"]),
            arc=TrajectoryArc(str(payload["arc"])),
            items=tuple(MoodPoint.from_dict(i) for i in payload.get("items", ())),
            smoothness_score=float(payload["smoothness_score"]),
            arc_adherence_score=float(payload["arc_adherence_score"]),
            mean_step_distance=float(payload["mean_step_distance"]),
            generated_at=str(payload.get("generated_at", _utc_now_iso())),
        )
