"""Unit tests for listening graph community detection and playlist co-authoring."""

from __future__ import annotations

import pytest

from music_recommender.graph_community import (
    CollaborativePlaylist,
    CommunityRole,
    CommunitySummary,
    ConsensusStrategy,
    GraphEdge,
    PlaylistTrackEntry,
    TasteClusterOverlap,
)


def test_enums_values() -> None:
    assert ConsensusStrategy.BORDA.value == "borda"
    assert ConsensusStrategy.WEIGHTED_MEAN.value == "weighted_mean"
    assert ConsensusStrategy.LEAST_MISERY.value == "least_misery"
    assert ConsensusStrategy.MOST_PLEASURE.value == "most_pleasure"
    assert ConsensusStrategy.FAIR_ROUND_ROBIN.value == "fair_round_robin"
    assert CommunityRole.CORE.value == "core"
    assert CommunityRole.BRIDGE.value == "bridge"
    assert CommunityRole.PERIPHERAL.value == "peripheral"


def test_graph_edge_validation_and_roundtrip() -> None:
    edge = GraphEdge(user_id="u1", artist_id="a1", weight=3.5, artist_name="Artist 1")
    restored = GraphEdge.from_dict(edge.to_dict())
    assert restored == edge

    with pytest.raises(ValueError, match="user_id"):
        GraphEdge(user_id="  ", artist_id="a1")
    with pytest.raises(ValueError, match="artist_id"):
        GraphEdge(user_id="u1", artist_id="")
    with pytest.raises(ValueError, match="weight"):
        GraphEdge(user_id="u1", artist_id="a1", weight=0.0)
    with pytest.raises(ValueError, match="weight"):
        GraphEdge(user_id="u1", artist_id="a1", weight=float("nan"))


def test_community_summary_and_overlap_serialization() -> None:
    summary = CommunitySummary(
        community_id="community-1",
        member_users=("u1", "u2"),
        top_artists=("a1", "a2"),
        edge_count=4,
        total_weight=12.5,
        cohesion_score=0.85,
    )
    restored = CommunitySummary.from_dict(summary.to_dict())
    assert restored == summary
    assert summary.to_dict()["member_count"] == 2

    overlap = TasteClusterOverlap(
        user_a="u1",
        user_b="u2",
        shared_artists=("a1",),
        jaccard_similarity=0.5,
        weighted_cosine=0.75,
        shared_community=True,
        community_a="community-1",
        community_b="community-1",
    )
    payload = overlap.to_dict()
    assert payload["shared_artist_count"] == 1
    assert payload["shared_community"] is True


def test_collaborative_playlist_roundtrip() -> None:
    entry = PlaylistTrackEntry(
        artist_id="a1",
        artist_name="Radiohead",
        consensus_score=0.91,
        supporter_count=2,
        supporter_users=("u1", "u2"),
        min_user_affinity=0.7,
        max_user_affinity=1.0,
        community_id="community-1",
    )
    playlist = CollaborativePlaylist(
        playlist_id="pl-1",
        title="Roadtrip Mix",
        co_authors=("u1", "u2"),
        strategy=ConsensusStrategy.LEAST_MISERY,
        entries=(entry,),
        group_harmony_score=0.88,
        fairness_min_satisfaction=0.75,
        created_at="2026-12-26T00:00:00+00:00",
    )
    restored = CollaborativePlaylist.from_dict(playlist.to_dict())
    assert restored == playlist
    assert playlist.to_dict()["entry_count"] == 1
