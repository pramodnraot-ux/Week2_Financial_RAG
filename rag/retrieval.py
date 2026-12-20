"""
Hybrid retrieval: dense (FAISS) + sparse (BM25), fused with Reciprocal Rank
Fusion, then optionally re-ranked by an LLM cross-encoder-style scorer.

Why hybrid on financial documents:
  * Dense alone misses exact tokens: "Item 1A", "$215,938", "Mellanox",
    "CHIPS Act", segment names. Embeddings smear these into neighbours.
  * BM25 alone misses intent: "how profitable were they?" shares no terms
    with "gross margin was 71.1%".
  * RRF needs no score normalisation between the two systems, which is what
    makes it robust when BM25 scores are unbounded and cosine is in [-1, 1].

The reranker is an LLM scoring each candidate 0-10 for *usefulness in
answering the question*. Its top score also drives the refusal decision,
so retrieval confidence and answer confidence come from the same signal.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field

import numpy as np

from .chunking import Chunk, build_chunks
from .config import (INDEX_DIR, MIN_RERANK_SCORE, RERANK_MODEL, RRF_K,
                     TOP_K_DENSE, TOP_K_FINAL, TOP_K_FUSED, TOP_K_SPARSE)
from .embeddings import Encoder, get_embeddings
from .llm import chat

TOKEN_RE = re.compile(r"[a-z0-9$%\.\-]+")


def tokenize(text: str) -> list[str]:
    """Lowercase tokeniser that keeps $, %, decimals - critical for filings."""
    return TOKEN_RE.findall(text.lower())


@dataclass
class Hit:
    chunk: Chunk
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float | None = None
    rerank_reason: str = ""

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.fused_score


class HybridIndex:
    """Dense FAISS index + BM25 sparse index over the same chunk set."""

    def __init__(self, strategy: str) -> None:
        self.strategy = strategy
        self.chunks: list[Chunk] = []
        self.encoder: Encoder | None = None
        self.faiss_index = None
        self.bm25 = None
        self.encoder_name = ""

    # ---------------------------------------------------------------- build
    def build(self, force: bool = False) -> "HybridIndex":
        import faiss
        from rank_bm25 import BM25Okapi

        self.chunks = build_chunks(self.strategy, force=force)
        texts = [c.text for c in self.chunks]

        self.encoder = get_embeddings(corpus=texts, strategy_tag=self.strategy)
        self.encoder_name = self.encoder.name
        print(f"[index] {self.strategy}: embedding {len(texts)} chunks "
              f"with {self.encoder_name}")
        vectors = self.encoder.encode(texts)

        index = faiss.IndexFlatIP(vectors.shape[1])   # vectors are L2-normalised
        index.add(vectors)                             # => inner product = cosine
        self.faiss_index = index

        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        print(f"[index] {self.strategy}: FAISS({vectors.shape[1]}d) + BM25 ready")
        return self

    def save(self) -> None:
        import faiss
        faiss.write_index(self.faiss_index, str(INDEX_DIR / f"faiss-{self.strategy}.idx"))
        with (INDEX_DIR / f"meta-{self.strategy}.pkl").open("wb") as fh:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25,
                         "encoder_name": self.encoder_name}, fh)

    @classmethod
    def load(cls, strategy: str) -> "HybridIndex":
        import faiss
        obj = cls(strategy)
        obj.faiss_index = faiss.read_index(str(INDEX_DIR / f"faiss-{strategy}.idx"))
        with (INDEX_DIR / f"meta-{strategy}.pkl").open("rb") as fh:
            st = pickle.load(fh)
        obj.chunks, obj.bm25 = st["chunks"], st["bm25"]
        obj.encoder_name = st["encoder_name"]
        obj.encoder = get_embeddings(corpus=None, strategy_tag=strategy)

        # Queries must be encoded by the same model that built the index.
        # Changing EMBED_PROVIDER between build and query silently swaps a
        # 1536-d API encoder for the 384-d local one; FAISS would then raise an
        # opaque assertion deep in search(). Fail here with the actual fix.
        if obj.encoder.name != obj.encoder_name:
            raise RuntimeError(
                f"Embedding model mismatch for the '{strategy}' index.\n"
                f"  index was built with : {obj.encoder_name}\n"
                f"  currently configured : {obj.encoder.name}\n"
                f"Either restore the original EMBED_PROVIDER/EMBED_MODEL in .env, "
                f"or rebuild the index:  python -m rag.retrieval --rebuild"
            )
        return obj

    # ------------------------------------------------------------- retrieve
    def dense(self, query: str, k: int = TOP_K_DENSE) -> list[tuple[int, float]]:
        vec = self.encoder.encode([query], is_query=True)
        scores, ids = self.faiss_index.search(vec, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def sparse(self, query: str, k: int = TOP_K_SPARSE) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def hybrid(self, query: str, k: int = TOP_K_FUSED,
               mode: str = "hybrid") -> list[Hit]:
        """Run both retrievers and fuse with RRF. mode: hybrid|dense|sparse."""
        dense_hits = self.dense(query) if mode in ("hybrid", "dense") else []
        sparse_hits = self.sparse(query) if mode in ("hybrid", "sparse") else []

        pool: dict[int, Hit] = {}
        for rank, (idx, sc) in enumerate(dense_hits):
            pool[idx] = Hit(self.chunks[idx], dense_rank=rank, dense_score=sc)
        for rank, (idx, sc) in enumerate(sparse_hits):
            hit = pool.get(idx) or Hit(self.chunks[idx])
            hit.sparse_rank, hit.sparse_score = rank, sc
            pool[idx] = hit

        for hit in pool.values():
            s = 0.0
            if hit.dense_rank is not None:
                s += 1.0 / (RRF_K + hit.dense_rank + 1)
            if hit.sparse_rank is not None:
                s += 1.0 / (RRF_K + hit.sparse_rank + 1)
            hit.fused_score = s

        return sorted(pool.values(), key=lambda h: h.fused_score, reverse=True)[:k]

    # -------------------------------------------------------------- rerank
    def rerank(self, query: str, hits: list[Hit],
               k: int = TOP_K_FINAL) -> list[Hit]:
        """LLM relevance scoring (0-10) of each candidate against the query."""
        if not hits:
            return []
        listing = []
        for i, h in enumerate(hits):
            body = h.chunk.raw_text[:1100].replace("\n", " ")
            listing.append(f"[{i}] ({h.chunk.citation()}) {body}")
        prompt = (
            "You score how useful each passage is for answering a question "
            "about SEC 10-K filings.\n\n"
            f"QUESTION: {query}\n\nPASSAGES:\n" + "\n\n".join(listing) +
            "\n\nScore every passage 0-10:\n"
            "10 = directly contains the answer (right company, right fiscal year, right figure)\n"
            "6-9 = strongly related, contains part of the answer\n"
            "3-5 = same topic but wrong company/year, or only background\n"
            "0-2 = irrelevant\n"
            "A passage about the WRONG COMPANY for the question must score <= 3.\n"
            'Return ONLY JSON: {"scores":[{"i":0,"s":8,"why":"short reason"}, ...]}'
        )
        raw = chat([{"role": "user", "content": prompt}],
                   model=RERANK_MODEL, temperature=0, max_tokens=1600)
        scores = _parse_scores(raw, len(hits))
        for i, h in enumerate(hits):
            s, why = scores.get(i, (None, ""))
            if s is None:                 # fall back to fused order if LLM skipped it
                h.rerank_score = max(0.0, 5.0 - 0.3 * i)
                h.rerank_reason = "fallback: not scored by reranker"
            else:
                h.rerank_score, h.rerank_reason = float(s), why
        return sorted(hits, key=lambda h: (h.rerank_score or 0), reverse=True)[:k]

    def search(self, query: str, use_rerank: bool = True,
               mode: str = "hybrid", k: int = TOP_K_FINAL) -> list[Hit]:
        fused = self.hybrid(query, mode=mode)
        if use_rerank:
            return self.rerank(query, fused, k=k)
        return fused[:k]


def _parse_scores(raw: str, n: int) -> dict[int, tuple[float, str]]:
    out: dict[int, tuple[float, str]] = {}
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            for item in data.get("scores", []):
                i = int(item["i"])
                if 0 <= i < n:
                    out[i] = (float(item["s"]), str(item.get("why", ""))[:160])
            return out
        except Exception:                                   # noqa: BLE001
            pass
    for m in re.finditer(r'"?i"?\s*[:=]\s*(\d+)[^0-9]+"?s"?\s*[:=]\s*(\d+(?:\.\d+)?)', raw):
        i, s = int(m.group(1)), float(m.group(2))
        if 0 <= i < n:
            out[i] = (s, "")
    return out


_CACHE: dict[str, HybridIndex] = {}


def get_index(strategy: str, rebuild: bool = False) -> HybridIndex:
    if strategy in _CACHE and not rebuild:
        return _CACHE[strategy]
    path = INDEX_DIR / f"faiss-{strategy}.idx"
    if path.exists() and not rebuild:
        idx = HybridIndex.load(strategy)
    else:
        idx = HybridIndex(strategy).build(force=rebuild)
        idx.save()
    _CACHE[strategy] = idx
    return idx


if __name__ == "__main__":
    import sys
    rebuild = "--rebuild" in sys.argv
    for s in ("fixed", "semantic"):
        get_index(s, rebuild=rebuild)
    print("[index] all indexes ready")
