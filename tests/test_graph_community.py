"""Unit tests for listening graph community detection and playlist co-authoring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from scipy.sparse import csr_matrix

from music_recommender.graph_community import (
    CollaborativePlaylist,
    CommunityRole,
    CommunitySummary,
    ConsensusStrategy,
    GraphEdge,
    ListeningGraphCommunityEngine,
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


def _build_two_cluster_engine() -> ListeningGraphCommunityEngine:
    engine = ListeningGraphCommunityEngine()
    # Cluster 1: rock listeners u1, u2
    engine.record_interaction("u1", "rock1", 10.0, "Rock Band 1")
    engine.record_interaction("u1", "rock2", 8.0, "Rock Band 2")
    engine.record_interaction("u2", "rock1", 9.0, "Rock Band 1")
    engine.record_interaction("u2", "rock2", 7.0, "Rock Band 2")
    # Cluster 2: jazz listeners u3, u4
    engine.record_interaction("u3", "jazz1", 10.0, "Jazz Trio 1")
    engine.record_interaction("u3", "jazz2", 8.0, "Jazz Trio 2")
    engine.record_interaction("u4", "jazz1", 9.0, "Jazz Trio 1")
    engine.record_interaction("u4", "jazz2", 7.0, "Jazz Trio 2")
    return engine


def test_engine_ingestion_and_artifact_sync() -> None:
    engine = ListeningGraphCommunityEngine()
    e1 = engine.record_interaction("u1", "a1", 2.0, "Artist 1")
    e2 = engine.record_interaction("u1", "a1", 3.0)
    assert e1.weight == 2.0
    assert e2.weight == 5.0
    assert e2.artist_name == "Artist 1"
    assert engine.user_count == 1
    assert engine.artist_count == 1
    assert engine.edge_count == 1

    matrix = csr_matrix([[4.0, 0.0], [1.0, 2.0]])
    artifact = SimpleNamespace(
        user_item_matrix=matrix,
        mappings={
            "index_to_user_id": {0: "u10", 1: "u11"},
            "index_to_artist_id": {0: "a10", 1: "a11"},
            "artist_id_to_name": {"a10": "Ten", "a11": "Eleven"},
        },
    )
    synced = engine.sync_from_artifact(artifact)
    assert synced == 3
    assert engine.user_count == 3
    assert engine.artist_count == 3
    assert engine.sync_from_artifact(SimpleNamespace()) == 0


def test_community_detection_and_user_roles() -> None:
    empty = ListeningGraphCommunityEngine()
    assert empty.detect_communities() == []
    with pytest.raises(ValueError, match="max_iterations"):
        empty.detect_communities(max_iterations=0)

    engine = _build_two_cluster_engine()
    # Bridge user u5 listens to both rock and jazz
    engine.record_interaction("u5", "rock1", 5.0, "Rock Band 1")
    engine.record_interaction("u5", "jazz1", 4.0, "Jazz Trio 1")
    # Peripheral user u6 listens to a single rock artist
    engine.record_interaction("u6", "rock2", 1.0, "Rock Band 2")

    communities = engine.detect_communities()
    assert len(communities) == 2
    assert len(engine.list_communities()) == 2
    status = engine.get_status()
    assert status["communities_detected"] == 2
    assert status["detections_run"] == 1
    assert status["last_modularity"] > 0.0

    u1_info = engine.get_user_community("u1")
    u3_info = engine.get_user_community("u3")
    u5_info = engine.get_user_community("u5")
    u6_info = engine.get_user_community("u6")
    assert u1_info["community_id"] != u3_info["community_id"]
    assert u1_info["role"] == CommunityRole.CORE.value
    assert u5_info["role"] == CommunityRole.BRIDGE.value
    assert u6_info["role"] == CommunityRole.PERIPHERAL.value

    with pytest.raises(KeyError, match="Unknown user_id"):
        engine.get_user_community("missing-user")


def test_taste_overlap_and_neighbors() -> None:
    engine = _build_two_cluster_engine()
    same_cluster = engine.compute_taste_overlap("u1", "u2")
    assert same_cluster.shared_community is True
    assert same_cluster.jaccard_similarity == 1.0
    assert same_cluster.weighted_cosine > 0.99
    assert set(same_cluster.shared_artists) == {"rock1", "rock2"}

    diff_cluster = engine.compute_taste_overlap("u1", "u3")
    assert diff_cluster.shared_community is False
    assert diff_cluster.jaccard_similarity == 0.0
    assert diff_cluster.weighted_cosine == 0.0

    neighbors = engine.find_taste_neighbors("u1", top_k=2)
    assert len(neighbors) == 2
    assert neighbors[0].user_b == "u2"

    with pytest.raises(ValueError, match="top_k"):
        engine.find_taste_neighbors("u1", top_k=0)
    with pytest.raises(KeyError, match="Unknown user_id"):
        engine.compute_taste_overlap("u1", "ghost")
    with pytest.raises(KeyError, match="Unknown user_id"):
        engine.find_taste_neighbors("ghost")
