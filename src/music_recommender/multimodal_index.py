"""Multi-modal audio/lyrics semantic vector index & hybrid ANN recall evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ModalityType(StrEnum):
    """Supported embedding modalities for multi-modal fusion."""

    COLLABORATIVE = "collaborative"
    AUDIO = "audio"
    LYRICS = "lyrics"


@dataclass(frozen=True)
class ModalityWeights:
    """Fusion weights across collaborative, audio, and lyrics embeddings."""

    collaborative: float = 0.5
    audio: float = 0.3
    lyrics: float = 0.2

    def __post_init__(self) -> None:
        if self.collaborative < 0.0 or self.audio < 0.0 or self.lyrics < 0.0:
            raise ValueError("modality weights must be >= 0")
        if (self.collaborative + self.audio + self.lyrics) <= 0.0:
            raise ValueError("sum of modality weights must be > 0")

    def normalized(self) -> ModalityWeights:
        total = self.collaborative + self.audio + self.lyrics
        return ModalityWeights(
            collaborative=self.collaborative / total,
            audio=self.audio / total,
            lyrics=self.lyrics / total,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "collaborative": round(self.collaborative, 6),
            "audio": round(self.audio, 6),
            "lyrics": round(self.lyrics, 6),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModalityWeights:
        return cls(
            collaborative=float(payload.get("collaborative", 0.5)),
            audio=float(payload.get("audio", 0.3)),
            lyrics=float(payload.get("lyrics", 0.2)),
        )


@dataclass(frozen=True)
class MultiModalItem:
    """Indexed artist/track with collaborative, audio, and lyrics vectors."""

    item_id: str
    title: str
    collaborative_vec: tuple[float, ...]
    audio_vec: tuple[float, ...] = ()
    lyrics_vec: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.item_id.strip():
            raise ValueError("item_id must not be empty")
        if not self.title.strip():
            raise ValueError("title must not be empty")
        if not self.collaborative_vec and not self.audio_vec and not self.lyrics_vec:
            raise ValueError("at least one modality vector must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "title": self.title,
            "collaborative_vec": list(self.collaborative_vec),
            "audio_vec": list(self.audio_vec),
            "lyrics_vec": list(self.lyrics_vec),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MultiModalItem:
        return cls(
            item_id=str(payload["item_id"]),
            title=str(payload["title"]),
            collaborative_vec=tuple(
                float(v) for v in payload.get("collaborative_vec", ())
            ),
            audio_vec=tuple(float(v) for v in payload.get("audio_vec", ())),
            lyrics_vec=tuple(float(v) for v in payload.get("lyrics_vec", ())),
        )


@dataclass(frozen=True)
class VectorSearchHit:
    """Nearest-neighbor similarity search result with per-modality breakdown."""

    item_id: str
    title: str
    score: float
    modality_contributions: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "title": self.title,
            "score": round(self.score, 6),
            "modality_contributions": {
                k: round(v, 6) for k, v in self.modality_contributions.items()
            },
        }


@dataclass(frozen=True)
class ANNRecallBenchmark:
    """Evaluation report comparing LSH-ANN retrieval against exact cosine search."""

    top_k: int
    num_queries: int
    recall_at_k: float
    mean_exact_latency_ms: float
    mean_ann_latency_ms: float
    speedup_factor: float
    bucket_count: int
    evaluated_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "num_queries": self.num_queries,
            "recall_at_k": round(self.recall_at_k, 6),
            "mean_exact_latency_ms": round(self.mean_exact_latency_ms, 6),
            "mean_ann_latency_ms": round(self.mean_ann_latency_ms, 6),
            "speedup_factor": round(self.speedup_factor, 4),
            "bucket_count": self.bucket_count,
            "evaluated_at": self.evaluated_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ANNRecallBenchmark:
        return cls(
            top_k=int(payload["top_k"]),
            num_queries=int(payload["num_queries"]),
            recall_at_k=float(payload["recall_at_k"]),
            mean_exact_latency_ms=float(payload["mean_exact_latency_ms"]),
            mean_ann_latency_ms=float(payload["mean_ann_latency_ms"]),
            speedup_factor=float(payload["speedup_factor"]),
            bucket_count=int(payload["bucket_count"]),
            evaluated_at=str(payload.get("evaluated_at", _utc_now_iso())),
        )
