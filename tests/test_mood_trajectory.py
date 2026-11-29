"""Tests for real-time listening session mood trajectory & playlist sequencing."""

from __future__ import annotations

from pathlib import Path

import pytest

from music_recommender.mood_trajectory import (
    MoodPoint,
    MoodTrajectoryEngine,
    SequencedPlaylist,
    TrajectoryArc,
    get_global_trajectory_engine,
    infer_mood_point,
    set_global_trajectory_engine,
    target_curve,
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


def test_target_curves_and_arc_sequencing() -> None:
    for arc in TrajectoryArc:
        curve = target_curve(arc, 4)
        assert len(curve) == 4
        assert target_curve(arc, 0) == []
        assert len(target_curve(arc, 1)) == 1

    candidates = [
        MoodPoint("high", "Peak Track", energy=0.90, valence=0.85),
        MoodPoint("low", "Calm Intro", energy=0.20, valence=0.45),
        MoodPoint("mid", "Groove Bridge", energy=0.55, valence=0.65),
    ]
    engine = MoodTrajectoryEngine()

    warm = engine.sequence_playlist("sess-warm", candidates, arc=TrajectoryArc.WARM_UP)
    assert [i.item_id for i in warm.items] == ["low", "mid", "high"]
    assert 0.0 <= warm.smoothness_score <= 1.0
    assert warm.arc_adherence_score > 0.8

    cool = engine.sequence_playlist("sess-cool", candidates, arc="cool_down")
    assert [i.item_id for i in cool.items] == ["high", "mid", "low"]
    assert engine.get_session_playlist("sess-cool") == cool
    assert len(engine.list_sessions()) == 2

    with pytest.raises(ValueError, match="candidates"):
        engine.sequence_playlist("sess-empty", [])
    with pytest.raises(ValueError, match="session_id"):
        engine.sequence_playlist(" ", candidates)


def test_trajectory_engine_persistence_and_global_accessor(tmp_path: Path) -> None:
    engine = MoodTrajectoryEngine()
    engine.sequence_playlist(
        "sess-persist",
        [
            MoodPoint("t1", "A", energy=0.3, valence=0.3),
            MoodPoint("t2", "B", energy=0.6, valence=0.8),
        ],
        arc=TrajectoryArc.MOOD_LIFT,
    )
    state_file = tmp_path / "trajectory_state.json"
    engine.save_state(state_file)

    restored = MoodTrajectoryEngine()
    restored.load_state(state_file)
    assert restored.get_session_playlist("sess-persist") is not None
    status = restored.get_status()
    assert status["active_sessions"] == 1
    assert status["playlists_sequenced_total"] == 1

    original = get_global_trajectory_engine()
    try:
        set_global_trajectory_engine(restored)
        assert get_global_trajectory_engine() is restored
    finally:
        set_global_trajectory_engine(original)
