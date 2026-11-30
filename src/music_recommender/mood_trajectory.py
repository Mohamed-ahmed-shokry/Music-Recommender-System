"""Real-time listening session mood trajectory & adaptive playlist sequencing."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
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


def _mood_distance(e1: float, v1: float, e2: float, v2: float) -> float:
    """Normalized Euclidean distance in [0, 1] over 2D (energy, valence) space."""
    return math.hypot(e1 - e2, v1 - v2) / math.sqrt(2.0)


def target_curve(arc: TrajectoryArc, length: int) -> list[tuple[float, float]]:
    """Generate target (energy, valence) points along the requested arc."""
    if length <= 0:
        return []
    if length == 1:
        if arc == TrajectoryArc.COOL_DOWN:
            return [(0.3, 0.55)]
        if arc == TrajectoryArc.WARM_UP:
            return [(0.7, 0.7)]
        return [(0.55, 0.65)]

    points: list[tuple[float, float]] = []
    for idx in range(length):
        t = idx / (length - 1)
        if arc == TrajectoryArc.WARM_UP:
            points.append((0.25 + 0.65 * t, 0.45 + 0.40 * t))
        elif arc == TrajectoryArc.COOL_DOWN:
            points.append((0.88 - 0.65 * t, 0.72 - 0.17 * t))
        elif arc == TrajectoryArc.PEAK_ARC:
            peak = math.sin(math.pi * t)
            points.append((0.30 + 0.62 * peak, 0.48 + 0.36 * peak))
        elif arc == TrajectoryArc.MOOD_LIFT:
            points.append((0.55 + 0.10 * t, 0.25 + 0.65 * t))
        else:  # STEADY_VIBE
            points.append((0.55, 0.60))
    return points


class MoodTrajectoryEngine:
    """Thread-safe listening session mood trajectory and playlist sequencer."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, SequencedPlaylist] = {}
        self._playlists_sequenced_total: int = 0

    def sequence_playlist(
        self,
        session_id: str,
        candidates: list[MoodPoint] | tuple[MoodPoint, ...],
        arc: TrajectoryArc | str = TrajectoryArc.WARM_UP,
        *,
        max_items: int | None = None,
        smoothness_weight: float = 0.4,
    ) -> SequencedPlaylist:
        """Adaptively order candidate items to follow the target mood trajectory."""
        if not session_id.strip():
            raise ValueError("session_id must not be empty")
        if smoothness_weight < 0.0:
            raise ValueError("smoothness_weight must be >= 0")

        resolved_arc = (
            arc if isinstance(arc, TrajectoryArc) else TrajectoryArc(str(arc).lower())
        )
        pool = list(candidates)
        if not pool:
            raise ValueError("candidates must not be empty")

        target_len = (
            len(pool) if max_items is None else min(len(pool), max(1, max_items))
        )
        targets = target_curve(resolved_arc, target_len)

        remaining = list(pool)
        ordered: list[MoodPoint] = []
        arc_distances: list[float] = []

        for t_energy, t_valence in targets:
            best_pos = 0
            best_cost = float("inf")
            best_arc_dist = 0.0
            for cand_idx, cand in enumerate(remaining):
                arc_dist = _mood_distance(
                    cand.energy, cand.valence, t_energy, t_valence
                )
                if ordered:
                    prev = ordered[-1]
                    step_dist = _mood_distance(
                        prev.energy, prev.valence, cand.energy, cand.valence
                    )
                else:
                    step_dist = 0.0
                cost = arc_dist + smoothness_weight * step_dist
                if cost < best_cost:
                    best_cost = cost
                    best_pos = cand_idx
                    best_arc_dist = arc_dist
            ordered.append(remaining.pop(best_pos))
            arc_distances.append(best_arc_dist)

        if len(ordered) > 1:
            step_dists = [
                _mood_distance(
                    ordered[i - 1].energy,
                    ordered[i - 1].valence,
                    ordered[i].energy,
                    ordered[i].valence,
                )
                for i in range(1, len(ordered))
            ]
            mean_step = sum(step_dists) / len(step_dists)
        else:
            mean_step = 0.0

        mean_arc = sum(arc_distances) / len(arc_distances)
        smoothness_score = max(0.0, min(1.0, 1.0 - mean_step))
        adherence_score = max(0.0, min(1.0, 1.0 - mean_arc))

        playlist = SequencedPlaylist(
            session_id=session_id,
            arc=resolved_arc,
            items=tuple(ordered),
            smoothness_score=smoothness_score,
            arc_adherence_score=adherence_score,
            mean_step_distance=mean_step,
        )
        with self._lock:
            self._sessions[session_id] = playlist
            self._playlists_sequenced_total += 1
        return playlist

    def get_session_playlist(self, session_id: str) -> SequencedPlaylist | None:
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> list[SequencedPlaylist]:
        with self._lock:
            return list(self._sessions.values())

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            playlists = list(self._sessions.values())
            mean_smoothness = (
                sum(p.smoothness_score for p in playlists) / len(playlists)
                if playlists
                else 0.0
            )
            mean_adherence = (
                sum(p.arc_adherence_score for p in playlists) / len(playlists)
                if playlists
                else 0.0
            )
            return {
                "active_sessions": len(playlists),
                "playlists_sequenced_total": self._playlists_sequenced_total,
                "mean_smoothness": round(mean_smoothness, 6),
                "mean_arc_adherence": round(mean_adherence, 6),
                "supported_arcs": [arc.value for arc in TrajectoryArc],
                "recent_session_ids": [p.session_id for p in playlists[-10:]],
            }

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "sessions": [p.to_dict() for p in self._sessions.values()],
                "playlists_sequenced_total": self._playlists_sequenced_total,
            }

    def import_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            if "sessions" in state:
                self._sessions = {
                    p.session_id: p
                    for p in (
                        SequencedPlaylist.from_dict(item) for item in state["sessions"]
                    )
                }
            self._playlists_sequenced_total = int(
                state.get("playlists_sequenced_total", len(self._sessions))
            )

    def save_state(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.export_state(), indent=2), encoding="utf-8")
        return target

    def load_state(self, path: str | Path) -> None:
        source = Path(path)
        self.import_state(json.loads(source.read_text(encoding="utf-8")))


_GLOBAL_TRAJECTORY_ENGINE: MoodTrajectoryEngine | None = None
_GLOBAL_LOCK = threading.Lock()


def get_global_trajectory_engine() -> MoodTrajectoryEngine:
    global _GLOBAL_TRAJECTORY_ENGINE
    with _GLOBAL_LOCK:
        if _GLOBAL_TRAJECTORY_ENGINE is None:
            _GLOBAL_TRAJECTORY_ENGINE = MoodTrajectoryEngine()
        return _GLOBAL_TRAJECTORY_ENGINE


def set_global_trajectory_engine(engine: MoodTrajectoryEngine | None) -> None:
    global _GLOBAL_TRAJECTORY_ENGINE
    with _GLOBAL_LOCK:
        _GLOBAL_TRAJECTORY_ENGINE = engine
