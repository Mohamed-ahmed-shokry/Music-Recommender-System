"""Tests for real-time listening session mood trajectory & playlist sequencing."""

from __future__ import annotations

import pytest

from music_recommender.mood_trajectory import (
    MoodPoint,
    SequencedPlaylist,
    TrajectoryArc,
    infer_mood_point,
)


def test_mood_point_validation_and_roundtrip() -> None:
    pt = MoodPoint(
        item_id="track_1",
        title="Sunrise Pulse",
        energy=0.75,
        valence=0.82,
        tempo_bpm=122.0,
        mood_tags=("energetic", "bright"),
    )
    assert MoodPoint.from_dict(pt.to_dict()) == pt

    with pytest.raises(ValueError, match="item_id"):
        MoodPoint(item_id=" ", title="X", energy=0.5, valence=0.5)
    with pytest.raises(ValueError, match="title"):
        MoodPoint(item_id="t1", title=" ", energy=0.5, valence=0.5)
    with pytest.raises(ValueError, match="energy"):
        MoodPoint(item_id="t1", title="X", energy=1.2, valence=0.5)
    with pytest.raises(ValueError, match="valence"):
        MoodPoint(item_id="t1", title="X", energy=0.5, valence=-0.1)
    with pytest.raises(ValueError, match="tempo_bpm"):
        MoodPoint(item_id="t1", title="X", energy=0.5, valence=0.5, tempo_bpm=0.0)


def test_infer_mood_point_and_sequenced_playlist_roundtrip() -> None:
    inferred = infer_mood_point("a1", "Energetic Song", ["energetic", "bright"])
    assert inferred.energy > 0.7
    assert inferred.valence > 0.7

    fallback = infer_mood_point("a2", "Unknown Mood", ["unmapped_tag"])
    assert fallback.energy == pytest.approx(0.5)
    assert fallback.valence == pytest.approx(0.5)

    playlist = SequencedPlaylist(
        session_id="sess-01",
        arc=TrajectoryArc.WARM_UP,
        items=(fallback, inferred),
        smoothness_score=0.72,
        arc_adherence_score=0.88,
        mean_step_distance=0.28,
    )
    restored = SequencedPlaylist.from_dict(playlist.to_dict())
    assert restored.session_id == "sess-01"
    assert restored.arc == TrajectoryArc.WARM_UP
    assert len(restored.items) == 2
