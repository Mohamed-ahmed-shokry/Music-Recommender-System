"""Multi-modal audio/lyrics semantic vector index & hybrid ANN recall evaluator."""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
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


def _l2_normalize(vec: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    if not vec:
        return ()
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return tuple(0.0 for _ in vec)
    return tuple(v / norm for v in vec)


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    length = min(len(a), len(b))
    return sum(a[i] * b[i] for i in range(length))


def _text_to_hashed_vec(text: str, dim: int = 8) -> tuple[float, ...]:
    tokens = [t.strip().lower() for t in text.replace(";", " ").split() if t.strip()]
    if not tokens:
        tokens = ["default"]
    accum = [0.0] * dim
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for i in range(dim):
            val = (digest[i % len(digest)] / 255.0) * 2.0 - 1.0
            accum[i] += val
    return _l2_normalize(accum)


class MultiModalVectorIndex:
    """Thread-safe multi-modal semantic vector index with LSH-ANN evaluation."""

    def __init__(
        self,
        weights: ModalityWeights | None = None,
        *,
        num_planes: int = 6,
        seed: int = 42,
    ) -> None:
        if num_planes <= 0:
            raise ValueError("num_planes must be > 0")
        self._lock = threading.RLock()
        self._weights = (weights or ModalityWeights()).normalized()
        self._num_planes = int(num_planes)
        self._seed = int(seed)
        self._items: dict[str, MultiModalItem] = {}
        self._fused: dict[str, tuple[float, ...]] = {}
        self._planes: list[tuple[float, ...]] = []
        self._buckets: dict[int, list[str]] = {}
        self._queries_total: int = 0
        self._benchmarks_total: int = 0
        self._latest_benchmark: ANNRecallBenchmark | None = None

    @property
    def item_count(self) -> int:
        with self._lock:
            return len(self._items)

    def _fuse_item_locked(self, item: MultiModalItem) -> tuple[float, ...]:
        w = self._weights
        parts: list[float] = []
        for vec, weight in (
            (item.collaborative_vec, w.collaborative),
            (item.audio_vec, w.audio),
            (item.lyrics_vec, w.lyrics),
        ):
            if vec:
                scale = math.sqrt(weight)
                normed = _l2_normalize(vec)
                parts.extend(v * scale for v in normed)
        return _l2_normalize(parts)

    def _ensure_planes_locked(self, dim: int) -> None:
        if self._planes and len(self._planes[0]) == dim:
            return
        rng = random.Random(self._seed)
        self._planes = [
            _l2_normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])
            for _ in range(self._num_planes)
        ]

    def _hash_vec_locked(self, vec: tuple[float, ...]) -> int:
        self._ensure_planes_locked(len(vec))
        sig = 0
        for bit_idx, plane in enumerate(self._planes):
            if _dot(vec, plane) >= 0.0:
                sig |= 1 << bit_idx
        return sig

    def _rebuild_buckets_locked(self) -> None:
        self._buckets.clear()
        self._fused.clear()
        for item_id, item in self._items.items():
            fused = self._fuse_item_locked(item)
            self._fused[item_id] = fused
            bucket_id = self._hash_vec_locked(fused)
            self._buckets.setdefault(bucket_id, []).append(item_id)

    def upsert_item(self, item: MultiModalItem) -> MultiModalItem:
        with self._lock:
            self._items[item.item_id] = item
            fused = self._fuse_item_locked(item)
            if self._planes and len(self._planes[0]) != len(fused):
                self._rebuild_buckets_locked()
            else:
                self._fused[item.item_id] = fused
                bucket_id = self._hash_vec_locked(fused)
                for b_items in self._buckets.values():
                    if item.item_id in b_items:
                        b_items.remove(item.item_id)
                self._buckets.setdefault(bucket_id, []).append(item.item_id)
            return item

    def sync_from_artifact(self, artifact: Any) -> int:
        """Index catalog artists from a RecommenderArtifact across all 3 modalities."""
        model = getattr(artifact, "model", None)
        item_factors = getattr(model, "item_factors", None)
        mappings = getattr(artifact, "mappings", {}) or {}
        id_to_idx = mappings.get("artist_id_to_index", {}) or {}
        id_to_name = mappings.get("artist_id_to_name", {}) or {}
        content = getattr(artifact, "content_artifacts", None)
        metadata_df = getattr(content, "metadata", None)

        meta_lookup: dict[str, dict[str, Any]] = {}
        if metadata_df is not None and hasattr(metadata_df, "to_dict"):
            for row in metadata_df.to_dict("records"):
                aid = str(row.get("artist_id", ""))
                if aid:
                    meta_lookup[aid] = row

        synced = 0
        with self._lock:
            for artist_id, idx in id_to_idx.items():
                aid = str(artist_id)
                if item_factors is not None and 0 <= int(idx) < len(item_factors):
                    collab = _l2_normalize([float(x) for x in item_factors[int(idx)]])
                else:
                    collab = _text_to_hashed_vec(aid, dim=8)
                meta = meta_lookup.get(aid, {})
                title = str(id_to_name.get(aid, meta.get("artist_name", aid)))
                audio_text = f"{meta.get('genres', '')} {meta.get('era', '')}"
                lyrics_text = f"{meta.get('mood_tags', '')} {meta.get('country', '')}"
                item = MultiModalItem(
                    item_id=aid,
                    title=title,
                    collaborative_vec=collab,
                    audio_vec=_text_to_hashed_vec(audio_text, dim=8),
                    lyrics_vec=_text_to_hashed_vec(lyrics_text, dim=8),
                )
                self._items[aid] = item
                synced += 1
            if synced > 0:
                self._rebuild_buckets_locked()
        return synced

    def _modality_breakdown_locked(
        self,
        query_item: MultiModalItem | None,
        cand: MultiModalItem,
    ) -> dict[str, float]:
        if query_item is None:
            return {}
        w = self._weights
        breakdown: dict[str, float] = {}
        if query_item.collaborative_vec and cand.collaborative_vec:
            breakdown[ModalityType.COLLABORATIVE.value] = w.collaborative * _dot(
                _l2_normalize(query_item.collaborative_vec),
                _l2_normalize(cand.collaborative_vec),
            )
        if query_item.audio_vec and cand.audio_vec:
            breakdown[ModalityType.AUDIO.value] = w.audio * _dot(
                _l2_normalize(query_item.audio_vec),
                _l2_normalize(cand.audio_vec),
            )
        if query_item.lyrics_vec and cand.lyrics_vec:
            breakdown[ModalityType.LYRICS.value] = w.lyrics * _dot(
                _l2_normalize(query_item.lyrics_vec),
                _l2_normalize(cand.lyrics_vec),
            )
        return breakdown

    def _resolve_query_locked(
        self,
        query_item_id: str,
    ) -> tuple[MultiModalItem, tuple[float, ...]]:
        if query_item_id not in self._items:
            raise ValueError(f"item_id '{query_item_id}' is not indexed")
        return self._items[query_item_id], self._fused[query_item_id]

    def search_exact(
        self,
        query_item_id: str,
        *,
        top_k: int = 5,
    ) -> list[VectorSearchHit]:
        """Brute-force exact cosine similarity search over all indexed items."""
        with self._lock:
            q_item, q_vec = self._resolve_query_locked(query_item_id)
            self._queries_total += 1
            scored: list[tuple[float, str]] = []
            for iid, vec in self._fused.items():
                if iid == query_item_id:
                    continue
                scored.append((_dot(q_vec, vec), iid))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            hits: list[VectorSearchHit] = []
            for score, iid in scored[: max(1, top_k)]:
                cand = self._items[iid]
                hits.append(
                    VectorSearchHit(
                        item_id=iid,
                        title=cand.title,
                        score=score,
                        modality_contributions=self._modality_breakdown_locked(
                            q_item, cand
                        ),
                    )
                )
            return hits

    def search_ann(
        self,
        query_item_id: str,
        *,
        top_k: int = 5,
        max_probe_buckets: int = 6,
    ) -> list[VectorSearchHit]:
        """Multi-probe LSH approximate nearest neighbor search."""
        with self._lock:
            q_item, q_vec = self._resolve_query_locked(query_item_id)
            self._queries_total += 1
            q_sig = self._hash_vec_locked(q_vec)

            # Rank existing buckets by Hamming distance to query signature
            bucket_order = sorted(
                self._buckets.keys(),
                key=lambda b_sig: ((b_sig ^ q_sig).bit_count(), b_sig),
            )
            candidate_ids: list[str] = []
            for b_sig in bucket_order[: max(1, max_probe_buckets)]:
                for iid in self._buckets.get(b_sig, ()):
                    if iid != query_item_id:
                        candidate_ids.append(iid)

            scored = [(_dot(q_vec, self._fused[iid]), iid) for iid in candidate_ids]
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            hits: list[VectorSearchHit] = []
            for score, iid in scored[: max(1, top_k)]:
                cand = self._items[iid]
                hits.append(
                    VectorSearchHit(
                        item_id=iid,
                        title=cand.title,
                        score=score,
                        modality_contributions=self._modality_breakdown_locked(
                            q_item, cand
                        ),
                    )
                )
            return hits

    def evaluate_ann_recall(
        self,
        *,
        top_k: int = 5,
        max_queries: int = 20,
        max_probe_buckets: int = 6,
    ) -> ANNRecallBenchmark:
        """Benchmark LSH-ANN Recall@K and latency against exact cosine search."""
        if top_k <= 0:
            raise ValueError("top_k must be > 0")
        with self._lock:
            item_ids = list(self._items.keys())[: max(1, max_queries)]
            if len(self._items) < 2:
                raise ValueError("at least 2 indexed items are required to benchmark")

            recalls: list[float] = []
            exact_ms_list: list[float] = []
            ann_ms_list: list[float] = []

            for qid in item_ids:
                t0 = time.perf_counter()
                exact_hits = self.search_exact(qid, top_k=top_k)
                exact_ms_list.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                ann_hits = self.search_ann(
                    qid, top_k=top_k, max_probe_buckets=max_probe_buckets
                )
                ann_ms_list.append((time.perf_counter() - t1) * 1000.0)

                exact_set = {h.item_id for h in exact_hits}
                ann_set = {h.item_id for h in ann_hits}
                if exact_set:
                    recalls.append(len(exact_set & ann_set) / len(exact_set))

            mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
            mean_exact = sum(exact_ms_list) / len(exact_ms_list)
            mean_ann = sum(ann_ms_list) / len(ann_ms_list)
            speedup = mean_exact / max(mean_ann, 1e-6)

            bench = ANNRecallBenchmark(
                top_k=top_k,
                num_queries=len(item_ids),
                recall_at_k=mean_recall,
                mean_exact_latency_ms=mean_exact,
                mean_ann_latency_ms=mean_ann,
                speedup_factor=speedup,
                bucket_count=len(self._buckets),
            )
            self._latest_benchmark = bench
            self._benchmarks_total += 1
            return bench

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "items_indexed": len(self._items),
                "bucket_count": len(self._buckets),
                "num_planes": self._num_planes,
                "queries_total": self._queries_total,
                "benchmarks_total": self._benchmarks_total,
                "latest_recall_at_k": (
                    round(self._latest_benchmark.recall_at_k, 6)
                    if self._latest_benchmark is not None
                    else 0.0
                ),
                "weights": self._weights.to_dict(),
            }

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "weights": self._weights.to_dict(),
                "num_planes": self._num_planes,
                "seed": self._seed,
                "items": [item.to_dict() for item in self._items.values()],
                "queries_total": self._queries_total,
                "benchmarks_total": self._benchmarks_total,
                "latest_benchmark": (
                    self._latest_benchmark.to_dict()
                    if self._latest_benchmark is not None
                    else None
                ),
            }

    def import_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            if "weights" in state:
                self._weights = ModalityWeights.from_dict(state["weights"]).normalized()
            self._num_planes = int(state.get("num_planes", self._num_planes))
            self._seed = int(state.get("seed", self._seed))
            self._items = {
                item.item_id: item
                for item in (
                    MultiModalItem.from_dict(row) for row in state.get("items", ())
                )
            }
            self._queries_total = int(state.get("queries_total", 0))
            self._benchmarks_total = int(state.get("benchmarks_total", 0))
            lb = state.get("latest_benchmark")
            self._latest_benchmark = (
                ANNRecallBenchmark.from_dict(lb) if lb is not None else None
            )
            self._planes = []
            if self._items:
                self._rebuild_buckets_locked()

    def save_state(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.export_state(), indent=2), encoding="utf-8")
        return target

    def load_state(self, path: str | Path) -> None:
        source = Path(path)
        self.import_state(json.loads(source.read_text(encoding="utf-8")))


_GLOBAL_VECTOR_INDEX: MultiModalVectorIndex | None = None
_GLOBAL_LOCK = threading.Lock()


def get_global_vector_index() -> MultiModalVectorIndex:
    global _GLOBAL_VECTOR_INDEX
    with _GLOBAL_LOCK:
        if _GLOBAL_VECTOR_INDEX is None:
            _GLOBAL_VECTOR_INDEX = MultiModalVectorIndex()
        return _GLOBAL_VECTOR_INDEX


def set_global_vector_index(index: MultiModalVectorIndex | None) -> None:
    global _GLOBAL_VECTOR_INDEX
    with _GLOBAL_LOCK:
        _GLOBAL_VECTOR_INDEX = index
