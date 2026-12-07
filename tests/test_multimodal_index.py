"""Tests for multi-modal audio/lyrics semantic vector index & ANN evaluator."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from music_recommender.multimodal_index import (
    ANNRecallBenchmark,
    ModalityType,
    ModalityWeights,
    MultiModalItem,
    MultiModalVectorIndex,
    VectorSearchHit,
    get_global_vector_index,
    set_global_vector_index,
)


def test_modality_weights_and_item_validation() -> None:
    w = ModalityWeights(collaborative=2.0, audio=1.0, lyrics=1.0).normalized()
    assert w.collaborative == pytest.approx(0.5)
    assert w.audio == pytest.approx(0.25)
    assert w.lyrics == pytest.approx(0.25)
    assert ModalityWeights.from_dict(w.to_dict()) == w

    with pytest.raises(ValueError, match=">= 0"):
        ModalityWeights(collaborative=-0.1)
    with pytest.raises(ValueError, match="> 0"):
        ModalityWeights(collaborative=0.0, audio=0.0, lyrics=0.0)

    item = MultiModalItem(
        item_id="art_1",
        title="Synth Artist",
        collaborative_vec=(1.0, 0.0),
        audio_vec=(0.0, 1.0),
        lyrics_vec=(0.5, 0.5),
    )
    assert MultiModalItem.from_dict(item.to_dict()) == item

    with pytest.raises(ValueError, match="non-empty"):
        MultiModalItem(item_id="art_empty", title="Empty", collaborative_vec=())


def test_search_hit_and_benchmark_serialization() -> None:
    hit = VectorSearchHit(
        item_id="art_2",
        title="Neighbor",
        score=0.91,
        modality_contributions={ModalityType.COLLABORATIVE.value: 0.6},
    )
    assert hit.to_dict()["item_id"] == "art_2"

    bench = ANNRecallBenchmark(
        top_k=5,
        num_queries=10,
        recall_at_k=0.92,
        mean_exact_latency_ms=0.4,
        mean_ann_latency_ms=0.2,
        speedup_factor=2.0,
        bucket_count=6,
    )
    restored = ANNRecallBenchmark.from_dict(bench.to_dict())
    assert restored.recall_at_k == pytest.approx(0.92)
    assert restored.bucket_count == 6


def test_vector_index_exact_ann_search_and_recall_benchmark() -> None:
    index = MultiModalVectorIndex(num_planes=4, seed=7)
    index.upsert_item(
        MultiModalItem("a1", "Alpha", (1.0, 0.0, 0.0), (1.0, 0.0), (1.0, 0.0))
    )
    index.upsert_item(
        MultiModalItem("a2", "Alpha Twin", (0.95, 0.05, 0.0), (0.9, 0.1), (0.9, 0.1))
    )
    index.upsert_item(
        MultiModalItem("a3", "Beta", (0.0, 1.0, 0.0), (0.0, 1.0), (0.0, 1.0))
    )
    index.upsert_item(
        MultiModalItem("a4", "Gamma", (0.0, 0.0, 1.0), (0.5, 0.5), (0.2, 0.8))
    )

    exact = index.search_exact("a1", top_k=2)
    assert exact[0].item_id == "a2"
    assert exact[0].score > exact[1].score
    assert "collaborative" in exact[0].modality_contributions

    ann = index.search_ann("a1", top_k=2, max_probe_buckets=8)
    assert ann[0].item_id == "a2"

    bench = index.evaluate_ann_recall(top_k=2, max_queries=4, max_probe_buckets=8)
    assert bench.num_queries == 4
    assert 0.0 < bench.recall_at_k <= 1.0
    assert bench.bucket_count >= 1

    with pytest.raises(ValueError, match="not indexed"):
        index.search_exact("missing_item")


def test_vector_index_artifact_sync_and_persistence(tmp_path: Path) -> None:
    artifact = SimpleNamespace(
        model=SimpleNamespace(item_factors=[[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        mappings={
            "artist_id_to_index": {"art_1": 0, "art_2": 1, "art_3": 2},
            "artist_id_to_name": {"art_1": "One", "art_2": "Two", "art_3": "Three"},
        },
        content_artifacts=SimpleNamespace(
            metadata=pd.DataFrame(
                {
                    "artist_id": ["art_1", "art_2", "art_3"],
                    "artist_name": ["One", "Two", "Three"],
                    "genres": ["pop", "pop;dance", "jazz"],
                    "mood_tags": ["bright", "energetic", "calm"],
                    "country": ["US", "US", "JP"],
                    "era": ["2020s", "2020s", "2010s"],
                }
            )
        ),
    )

    index = MultiModalVectorIndex()
    synced = index.sync_from_artifact(artifact)
    assert synced == 3
    bench = index.evaluate_ann_recall(top_k=2, max_queries=3)
    assert bench.recall_at_k > 0.0

    state_file = tmp_path / "vector_index_state.json"
    index.save_state(state_file)
    restored = MultiModalVectorIndex()
    restored.load_state(state_file)
    assert restored.item_count == 3
    assert restored.get_status()["benchmarks_total"] == 1

    original = get_global_vector_index()
    try:
        set_global_vector_index(restored)
        assert get_global_vector_index() is restored
    finally:
        set_global_vector_index(original)
