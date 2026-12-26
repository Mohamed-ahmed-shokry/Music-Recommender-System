"""Listening graph community detection and collaborative playlist co-authoring."""

from __future__ import annotations

import math
import threading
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


@dataclass(frozen=True, slots=True)
class CommunitySummary:
    """Detected listening graph community summary."""

    community_id: str
    member_users: tuple[str, ...]
    top_artists: tuple[str, ...]
    edge_count: int
    total_weight: float
    cohesion_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize community summary to a JSON-compatible dictionary."""
        return {
            "community_id": self.community_id,
            "member_users": list(self.member_users),
            "member_count": len(self.member_users),
            "top_artists": list(self.top_artists),
            "edge_count": self.edge_count,
            "total_weight": round(self.total_weight, 4),
            "cohesion_score": round(self.cohesion_score, 4),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CommunitySummary:
        """Deserialize a CommunitySummary from a dictionary."""
        return cls(
            community_id=str(payload["community_id"]),
            member_users=tuple(str(u) for u in payload.get("member_users", [])),
            top_artists=tuple(str(a) for a in payload.get("top_artists", [])),
            edge_count=int(payload.get("edge_count", 0)),
            total_weight=float(payload.get("total_weight", 0.0)),
            cohesion_score=float(payload.get("cohesion_score", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class TasteClusterOverlap:
    """Pairwise listening taste overlap between two users."""

    user_a: str
    user_b: str
    shared_artists: tuple[str, ...]
    jaccard_similarity: float
    weighted_cosine: float
    shared_community: bool
    community_a: str | None = None
    community_b: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize taste overlap to a JSON-compatible dictionary."""
        return {
            "user_a": self.user_a,
            "user_b": self.user_b,
            "shared_artists": list(self.shared_artists),
            "shared_artist_count": len(self.shared_artists),
            "jaccard_similarity": round(self.jaccard_similarity, 4),
            "weighted_cosine": round(self.weighted_cosine, 4),
            "shared_community": self.shared_community,
            "community_a": self.community_a,
            "community_b": self.community_b,
        }


@dataclass(frozen=True, slots=True)
class PlaylistTrackEntry:
    """Single artist entry inside a co-authored collaborative playlist."""

    artist_id: str
    artist_name: str
    consensus_score: float
    supporter_count: int
    supporter_users: tuple[str, ...]
    min_user_affinity: float
    max_user_affinity: float
    community_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize playlist entry to a JSON-compatible dictionary."""
        return {
            "artist_id": self.artist_id,
            "artist_name": self.artist_name,
            "consensus_score": round(self.consensus_score, 4),
            "supporter_count": self.supporter_count,
            "supporter_users": list(self.supporter_users),
            "min_user_affinity": round(self.min_user_affinity, 4),
            "max_user_affinity": round(self.max_user_affinity, 4),
            "community_id": self.community_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PlaylistTrackEntry:
        """Deserialize a PlaylistTrackEntry from a dictionary."""
        return cls(
            artist_id=str(payload["artist_id"]),
            artist_name=str(payload.get("artist_name", payload["artist_id"])),
            consensus_score=float(payload.get("consensus_score", 0.0)),
            supporter_count=int(payload.get("supporter_count", 0)),
            supporter_users=tuple(str(u) for u in payload.get("supporter_users", [])),
            min_user_affinity=float(payload.get("min_user_affinity", 0.0)),
            max_user_affinity=float(payload.get("max_user_affinity", 0.0)),
            community_id=(
                str(payload["community_id"])
                if payload.get("community_id") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class CollaborativePlaylist:
    """Collaborative playlist co-authored by multiple users via consensus ranking."""

    playlist_id: str
    title: str
    co_authors: tuple[str, ...]
    strategy: ConsensusStrategy
    entries: tuple[PlaylistTrackEntry, ...]
    group_harmony_score: float
    fairness_min_satisfaction: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize collaborative playlist to a JSON-compatible dictionary."""
        return {
            "playlist_id": self.playlist_id,
            "title": self.title,
            "co_authors": list(self.co_authors),
            "strategy": self.strategy.value,
            "entry_count": len(self.entries),
            "entries": [entry.to_dict() for entry in self.entries],
            "group_harmony_score": round(self.group_harmony_score, 4),
            "fairness_min_satisfaction": round(self.fairness_min_satisfaction, 4),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CollaborativePlaylist:
        """Deserialize a CollaborativePlaylist from a dictionary."""
        return cls(
            playlist_id=str(payload["playlist_id"]),
            title=str(payload.get("title", "Collaborative Mix")),
            co_authors=tuple(str(u) for u in payload.get("co_authors", [])),
            strategy=ConsensusStrategy(payload.get("strategy", "borda")),
            entries=tuple(
                PlaylistTrackEntry.from_dict(item)
                for item in payload.get("entries", [])
            ),
            group_harmony_score=float(payload.get("group_harmony_score", 0.0)),
            fairness_min_satisfaction=float(
                payload.get("fairness_min_satisfaction", 0.0)
            ),
            created_at=str(payload.get("created_at", "")),
        )


class ListeningGraphCommunityEngine:
    """Bipartite listening graph community detector and playlist co-authoring engine."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._user_artists: dict[str, dict[str, float]] = {}
        self._artist_users: dict[str, dict[str, float]] = {}
        self._artist_names: dict[str, str] = {}
        self._user_communities: dict[str, str] = {}
        self._artist_communities: dict[str, str] = {}
        self._communities: dict[str, CommunitySummary] = {}
        self._playlists: dict[str, CollaborativePlaylist] = {}
        self._detections_run: int = 0
        self._playlists_generated: int = 0
        self._last_modularity: float = 0.0

    @property
    def user_count(self) -> int:
        """Number of distinct users in the listening graph."""
        with self._lock:
            return len(self._user_artists)

    @property
    def artist_count(self) -> int:
        """Number of distinct artists in the listening graph."""
        with self._lock:
            return len(self._artist_users)

    @property
    def edge_count(self) -> int:
        """Total number of user-artist edges in the listening graph."""
        with self._lock:
            return sum(len(artists) for artists in self._user_artists.values())

    def record_interaction(
        self,
        user_id: str,
        artist_id: str,
        weight: float = 1.0,
        artist_name: str = "",
    ) -> GraphEdge:
        """Add or accumulate a weighted user-artist edge in the bipartite graph."""
        edge = GraphEdge(
            user_id=user_id.strip(),
            artist_id=artist_id.strip(),
            weight=weight,
            artist_name=artist_name.strip(),
        )
        with self._lock:
            user_map = self._user_artists.setdefault(edge.user_id, {})
            new_weight = user_map.get(edge.artist_id, 0.0) + edge.weight
            user_map[edge.artist_id] = new_weight
            artist_map = self._artist_users.setdefault(edge.artist_id, {})
            artist_map[edge.user_id] = new_weight
            if edge.artist_name:
                self._artist_names[edge.artist_id] = edge.artist_name
            elif edge.artist_id not in self._artist_names:
                self._artist_names[edge.artist_id] = edge.artist_id
            return GraphEdge(
                user_id=edge.user_id,
                artist_id=edge.artist_id,
                weight=new_weight,
                artist_name=self._artist_names[edge.artist_id],
            )

    def sync_from_artifact(self, artifact: Any) -> int:
        """Populate bipartite listening edges from a RecommenderArtifact."""
        matrix = getattr(artifact, "user_item_matrix", None)
        mappings = getattr(artifact, "mappings", {}) or {}
        idx_to_user = mappings.get("index_to_user_id", {}) or {}
        idx_to_artist = mappings.get("index_to_artist_id", {}) or {}
        id_to_name = mappings.get("artist_id_to_name", {}) or {}
        if matrix is None or not hasattr(matrix, "tocoo"):
            return 0

        coo = matrix.tocoo()
        synced = 0
        with self._lock:
            for row_idx, col_idx, val in zip(coo.row, coo.col, coo.data, strict=False):
                weight = float(val)
                if not math.isfinite(weight) or weight <= 0.0:
                    continue
                uid = idx_to_user.get(int(row_idx))
                aid = idx_to_artist.get(int(col_idx))
                if uid is None or aid is None:
                    continue
                aid_str = str(aid)
                self.record_interaction(
                    user_id=str(uid),
                    artist_id=aid_str,
                    weight=weight,
                    artist_name=str(id_to_name.get(aid_str, aid_str)),
                )
                synced += 1
        return synced

    def get_status(self) -> dict[str, Any]:
        """Return operational status of the listening graph and playlist engine."""
        with self._lock:
            return {
                "users_tracked": len(self._user_artists),
                "artists_tracked": len(self._artist_users),
                "edges_total": sum(len(a) for a in self._user_artists.values()),
                "communities_detected": len(self._communities),
                "detections_run": self._detections_run,
                "last_modularity": round(self._last_modularity, 4),
                "playlists_generated": self._playlists_generated,
                "playlists_stored": len(self._playlists),
            }
