"""Tests for multi-modal audio/lyrics semantic vector index & ANN evaluator."""

from __future__ import annotations

import pytest

from music_recommender.multimodal_index import (
    ANNRecallBenchmark,
    ModalityType,
    ModalityWeights,
    MultiModalItem,
    VectorSearchHit,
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
