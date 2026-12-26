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

    def detect_communities(self, max_iterations: int = 20) -> list[CommunitySummary]:
        """Run deterministic weighted bipartite Label Propagation detection."""
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        with self._lock:
            self._detections_run += 1
            if not self._user_artists:
                self._user_communities.clear()
                self._artist_communities.clear()
                self._communities.clear()
                self._last_modularity = 0.0
                return []

            sorted_users = sorted(self._user_artists)
            sorted_artists = sorted(self._artist_users)
            user_labels: dict[str, str] = {u: u for u in sorted_users}
            artist_labels: dict[str, str] = {}

            for _ in range(max_iterations):
                changed = False
                for aid in sorted_artists:
                    scores: dict[str, float] = {}
                    for uid, weight in self._artist_users[aid].items():
                        lbl = user_labels[uid]
                        scores[lbl] = scores.get(lbl, 0.0) + weight
                    best_lbl = min(scores, key=lambda lbl: (-scores[lbl], lbl))
                    if artist_labels.get(aid) != best_lbl:
                        artist_labels[aid] = best_lbl
                        changed = True

                for uid in sorted_users:
                    scores = {}
                    for aid, weight in self._user_artists[uid].items():
                        lbl = artist_labels[aid]
                        scores[lbl] = scores.get(lbl, 0.0) + weight
                    best_lbl = min(scores, key=lambda lbl: (-scores[lbl], lbl))
                    if user_labels[uid] != best_lbl:
                        user_labels[uid] = best_lbl
                        changed = True

                if not changed:
                    break

            grouped_users: dict[str, list[str]] = {}
            for uid, lbl in user_labels.items():
                grouped_users.setdefault(lbl, []).append(uid)

            ordered_raw = sorted(
                grouped_users.keys(),
                key=lambda lbl: (-len(grouped_users[lbl]), min(grouped_users[lbl])),
            )
            canonical_map = {
                raw: f"community-{idx}" for idx, raw in enumerate(ordered_raw, start=1)
            }
            self._user_communities = {
                uid: canonical_map[lbl] for uid, lbl in user_labels.items()
            }
            self._artist_communities = {
                aid: canonical_map.get(lbl, "community-1")
                for aid, lbl in artist_labels.items()
            }

            total_graph_weight = sum(
                w for artists in self._user_artists.values() for w in artists.values()
            )
            summaries: list[CommunitySummary] = []
            self._communities.clear()
            modularity_acc = 0.0

            for raw_lbl in ordered_raw:
                cid = canonical_map[raw_lbl]
                members = tuple(sorted(grouped_users[raw_lbl]))
                artist_weights: dict[str, float] = {}
                intra_weight = 0.0
                incident_weight = 0.0
                edge_cnt = 0
                for uid in members:
                    for aid, w in self._user_artists[uid].items():
                        edge_cnt += 1
                        incident_weight += w
                        artist_weights[aid] = artist_weights.get(aid, 0.0) + w
                        if self._artist_communities.get(aid) == cid:
                            intra_weight += w

                top_artists = tuple(
                    aid
                    for aid, _ in sorted(
                        artist_weights.items(), key=lambda kv: (-kv[1], kv[0])
                    )[:5]
                )
                cohesion = (
                    intra_weight / incident_weight if incident_weight > 0 else 0.0
                )
                if total_graph_weight > 0:
                    e_ii = intra_weight / total_graph_weight
                    a_i = incident_weight / total_graph_weight
                    modularity_acc += e_ii - (a_i * a_i)

                summary = CommunitySummary(
                    community_id=cid,
                    member_users=members,
                    top_artists=top_artists,
                    edge_count=edge_cnt,
                    total_weight=incident_weight,
                    cohesion_score=cohesion,
                )
                self._communities[cid] = summary
                summaries.append(summary)

            self._last_modularity = max(-0.5, min(1.0, modularity_acc))
            return summaries

    def list_communities(self) -> list[CommunitySummary]:
        """Return currently detected communities ordered by canonical ID."""
        with self._lock:
            return list(self._communities.values())

    def get_user_community(self, user_id: str) -> dict[str, Any]:
        """Return community assignment, structural role, and peer users for a user."""
        with self._lock:
            if user_id not in self._user_artists:
                raise KeyError(f"Unknown user_id: {user_id}")
            if not self._communities:
                self.detect_communities()
            cid = self._user_communities[user_id]
            summary = self._communities[cid]
            user_edges = self._user_artists[user_id]
            total_w = sum(user_edges.values())
            touched_comms = {
                self._artist_communities.get(aid, cid) for aid in user_edges
            }
            intra_w = sum(
                w
                for aid, w in user_edges.items()
                if self._artist_communities.get(aid) == cid
            )
            intra_ratio = intra_w / total_w if total_w > 0 else 0.0
            if len(user_edges) <= 1:
                role = CommunityRole.PERIPHERAL
            elif len(touched_comms) >= 2 and intra_ratio < 0.7:
                role = CommunityRole.BRIDGE
            else:
                role = CommunityRole.CORE
            return {
                "user_id": user_id,
                "community_id": cid,
                "role": role.value,
                "intra_community_ratio": round(intra_ratio, 4),
                "peer_users": [u for u in summary.member_users if u != user_id],
                "top_artists": list(summary.top_artists),
            }

    def compute_taste_overlap(self, user_a: str, user_b: str) -> TasteClusterOverlap:
        """Compute Jaccard, weighted cosine, and community overlap for two users."""
        with self._lock:
            if user_a not in self._user_artists:
                raise KeyError(f"Unknown user_id: {user_a}")
            if user_b not in self._user_artists:
                raise KeyError(f"Unknown user_id: {user_b}")
            if not self._communities:
                self.detect_communities()

            edges_a = self._user_artists[user_a]
            edges_b = self._user_artists[user_b]
            keys_a = set(edges_a)
            keys_b = set(edges_b)
            shared = sorted(keys_a & keys_b)
            union = keys_a | keys_b
            jaccard = len(shared) / len(union) if union else 0.0

            dot = sum(edges_a[aid] * edges_b[aid] for aid in shared)
            norm_a = math.sqrt(sum(w * w for w in edges_a.values()))
            norm_b = math.sqrt(sum(w * w for w in edges_b.values()))
            cosine = dot / (norm_a * norm_b) if norm_a > 0.0 and norm_b > 0.0 else 0.0

            comm_a = self._user_communities.get(user_a)
            comm_b = self._user_communities.get(user_b)
            return TasteClusterOverlap(
                user_a=user_a,
                user_b=user_b,
                shared_artists=tuple(shared),
                jaccard_similarity=jaccard,
                weighted_cosine=cosine,
                shared_community=(comm_a is not None and comm_a == comm_b),
                community_a=comm_a,
                community_b=comm_b,
            )

    def find_taste_neighbors(
        self, user_id: str, top_k: int = 5
    ) -> list[TasteClusterOverlap]:
        """Return top-K most similar users ranked by weighted cosine and Jaccard."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        with self._lock:
            if user_id not in self._user_artists:
                raise KeyError(f"Unknown user_id: {user_id}")
            overlaps = [
                self.compute_taste_overlap(user_id, other)
                for other in sorted(self._user_artists)
                if other != user_id
            ]
            overlaps.sort(
                key=lambda item: (
                    -item.weighted_cosine,
                    -item.jaccard_similarity,
                    item.user_b,
                )
            )
            return overlaps[:top_k]
