"""Listening graph community detection and collaborative playlist co-authoring."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ConsensusStrategy(StrEnum):
    """Group consensus ranking strategies for collaborative playlist co-authoring."""

    BORDA = "borda"
    WEIGHTED_MEAN = "weighted_mean"
    LEAST_MISERY = "least_misery"
    MOST_PLEASURE = "most_pleasure"
    FAIR_ROUND_ROBIN = "fair_round_robin"


class CommunityRole(StrEnum):
    """Structural role of a user within the listening graph communities."""

    CORE = "core"
    BRIDGE = "bridge"
    PERIPHERAL = "peripheral"


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """Weighted user-to-artist interaction edge in the listening bipartite graph."""

    user_id: str
    artist_id: str
    weight: float = 1.0
    artist_name: str = ""

    def __post_init__(self) -> None:
        if not self.user_id.strip():
            raise ValueError("user_id must not be empty")
        if not self.artist_id.strip():
            raise ValueError("artist_id must not be empty")
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError("weight must be a finite number > 0.0")

    def to_dict(self) -> dict[str, Any]:
        """Serialize edge to a JSON-compatible dictionary."""
        return {
            "user_id": self.user_id,
            "artist_id": self.artist_id,
            "weight": round(self.weight, 6),
            "artist_name": self.artist_name or self.artist_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GraphEdge:
        """Deserialize a GraphEdge from a dictionary."""
        return cls(
            user_id=str(payload["user_id"]),
            artist_id=str(payload["artist_id"]),
            weight=float(payload.get("weight", 1.0)),
            artist_name=str(payload.get("artist_name", "")),
        )
