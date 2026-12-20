"""
Vector store abstraction: FAISS (local) or Pinecone (managed, serverless).

The retriever does not care where vectors live. It needs exactly four things,
so that is the whole interface:

    upsert(ids, vectors, chunks)   write vectors + metadata
    query(vector, k)               -> [(chunk_id, score), ...] ranked
    exists()                       is there a usable index already?
    drop()                         delete everything for this strategy

Why an abstraction instead of swapping FAISS for Pinecone outright:
  * the evaluation numbers in reports/ were produced on FAISS; keeping it
    runnable means those results stay reproducible
  * Pinecone needs an API key and a network round trip. The local path keeps
    the project usable offline and in CI
  * switching is one env var, which makes "where do vectors live" a
    configuration decision rather than a code change

IMPORTANT - what Pinecone does and does not replace.
Pinecone stores the DENSE vectors. It does not replace the BM25 sparse index,
which is an in-process term-frequency model that must see the whole corpus, so
chunks and BM25 remain local in indexes/meta-<strategy>.pkl. The hybrid
retriever is therefore half-remote (dense) and half-local (sparse) - this is
expected, and it is why the local metadata file still exists after migrating.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .chunking import Chunk
from .config import (INDEX_DIR, PINECONE_API_KEY, PINECONE_BATCH,
                     PINECONE_CLOUD, PINECONE_INDEX, PINECONE_METRIC,
                     PINECONE_REGION, VECTOR_STORE)


class VectorStoreError(RuntimeError):
    pass


class VectorStore(Protocol):
    name: str
    strategy: str

    def upsert(self, ids: Sequence[str], vectors: np.ndarray,
               chunks: Sequence[Chunk]) -> None: ...
    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]: ...
    def exists(self) -> bool: ...
    def drop(self) -> None: ...
    def persist(self) -> None: ...
    def connect(self, ids: Sequence[str] | None = None) -> None: ...
    def stats(self) -> dict: ...


# ==========================================================================
# FAISS - local, exact, zero dependencies beyond the wheel
# ==========================================================================
class FaissStore:
    """IndexFlatIP over L2-normalised vectors => inner product == cosine."""

    def __init__(self, strategy: str) -> None:
        self.name = "faiss"
        self.strategy = strategy
        self._index = None
        self._ids: list[str] = []

    @property
    def _path(self) -> Path:
        return INDEX_DIR / f"faiss-{self.strategy}.idx"

    def upsert(self, ids: Sequence[str], vectors: np.ndarray,
               chunks: Sequence[Chunk]) -> None:
        import faiss
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._ids = list(ids)

    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        scores, rows = self._index.search(vector, min(k, len(self._ids)))
        return [(self._ids[int(r)], float(s))
                for r, s in zip(rows[0], scores[0]) if r >= 0]

    def exists(self) -> bool:
        return self._path.exists()

    def drop(self) -> None:
        self._path.unlink(missing_ok=True)

    def persist(self) -> None:
        import faiss
        faiss.write_index(self._index, str(self._path))

    def connect(self, ids: Sequence[str] | None = None) -> None:
        """
        Load the FAISS index and adopt the caller's id ordering.

        FAISS stores vectors by row position, not by id, so the row -> chunk_id
        mapping has to come from somewhere. Rather than writing a second
        sidecar that can drift out of sync, the ids are taken from the same
        meta-<strategy>.pkl that already holds the chunks, in the order they
        were embedded. One source of truth, and it stays backward compatible
        with indexes built before this abstraction existed.
        """
        import faiss
        if not self.exists():
            raise VectorStoreError(
                f"No FAISS index for '{self.strategy}'. Build it with:\n"
                f"  python -m rag.retrieval --rebuild")
        self._index = faiss.read_index(str(self._path))
        self._ids = list(ids or [])
        if self._ids and self._index.ntotal != len(self._ids):
            raise VectorStoreError(
                f"FAISS index for '{self.strategy}' holds {self._index.ntotal} "
                f"vectors but the local chunk sidecar lists {len(self._ids)}.\n"
                f"They were built from different corpora. Rebuild with:\n"
                f"  python -m rag.retrieval --rebuild")

    def stats(self) -> dict:
        return {"store": "faiss", "strategy": self.strategy,
                "vectors": len(self._ids),
                "dim": self._index.d if self._index is not None else None}


# ==========================================================================
# Pinecone - managed serverless vector database
# ==========================================================================
class PineconeStore:
    """
    One Pinecone index, one namespace per chunking strategy.

    Namespaces (rather than two separate indexes) because:
      * the free Starter tier allows a limited number of indexes but unlimited
        namespaces, so `fixed` and `semantic` coexist at no extra cost
      * both strategies share an embedding model and therefore a dimension,
        which is the only hard constraint an index imposes
      * `delete(delete_all=True, namespace=...)` rebuilds one strategy without
        touching the other
    """

    def __init__(self, strategy: str) -> None:
        self.name = "pinecone"
        self.strategy = strategy
        self.namespace = strategy
        self._pc = None
        self._index = None
        self._dim: int | None = None

    # ------------------------------------------------------------ internals
    def _client(self):
        if self._pc is not None:
            return self._pc
        if not PINECONE_API_KEY:
            raise VectorStoreError(
                "VECTOR_STORE=pinecone but PINECONE_API_KEY is not set.\n"
                "Get a key at https://app.pinecone.io -> API Keys, then put it "
                "in .env:\n  PINECONE_API_KEY=pcsk_...")
        try:
            from pinecone import Pinecone
        except ImportError as exc:
            raise VectorStoreError(
                "The pinecone package is not installed. Run:\n"
                "  pip install 'pinecone>=5.0.0'") from exc
        self._pc = Pinecone(api_key=PINECONE_API_KEY)
        return self._pc

    def _ensure_index(self, dim: int) -> None:
        """Create the index if absent; verify the dimension if present."""
        from pinecone import ServerlessSpec

        pc = self._client()
        existing = {i["name"]: i for i in pc.list_indexes()}

        if PINECONE_INDEX not in existing:
            print(f"[pinecone] creating index '{PINECONE_INDEX}' "
                  f"(dim={dim}, metric={PINECONE_METRIC}, "
                  f"{PINECONE_CLOUD}/{PINECONE_REGION})")
            pc.create_index(
                name=PINECONE_INDEX,
                dimension=dim,
                metric=PINECONE_METRIC,
                spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
            )
            # creation is asynchronous - block until the index accepts writes
            for _ in range(60):
                if pc.describe_index(PINECONE_INDEX).status.get("ready"):
                    break
                time.sleep(2)
            else:
                raise VectorStoreError(
                    f"Index '{PINECONE_INDEX}' did not become ready in 120s.")
            print(f"[pinecone] index '{PINECONE_INDEX}' ready")
        else:
            have = existing[PINECONE_INDEX]["dimension"]
            if have != dim:
                # A Pinecone index dimension is immutable. Switching embedding
                # model (1536-d API vs 384-d local) therefore needs a new index,
                # not a re-upsert. Say so explicitly.
                raise VectorStoreError(
                    f"Pinecone index '{PINECONE_INDEX}' has dimension {have}, "
                    f"but the configured encoder produces {dim}-d vectors.\n"
                    f"A Pinecone index dimension cannot be changed. Either:\n"
                    f"  - set PINECONE_INDEX to a new name in .env, or\n"
                    f"  - delete the index at https://app.pinecone.io, or\n"
                    f"  - restore the embedding model that built it "
                    f"(EMBED_PROVIDER / EMBED_MODEL).")

        self._index = pc.Index(PINECONE_INDEX)
        self._dim = dim

    @staticmethod
    def _metadata(chunk: Chunk) -> dict:
        """
        Metadata travels with the vector so a retrieved match is self-describing.

        Pinecone caps metadata at 40 KB per vector. The largest chunk here is
        ~1,400 tokens (~5.6 KB), so the text fits comfortably, but it is capped
        defensively anyway.
        """
        return {
            "doc_id": chunk.doc_id,
            "ticker": chunk.ticker,
            "company": chunk.company,
            "fiscal_year": chunk.fiscal_year,
            "section": chunk.section,
            "kind": chunk.kind,
            "strategy": chunk.strategy,
            "source_url": chunk.source_url,
            "n_tokens": chunk.n_tokens,
            "text": chunk.raw_text[:30000],
        }

    # -------------------------------------------------------------- write
    def upsert(self, ids: Sequence[str], vectors: np.ndarray,
               chunks: Sequence[Chunk]) -> None:
        self._ensure_index(int(vectors.shape[1]))

        # a rebuild must not leave stale vectors from a previous chunking run
        self.drop()

        total = len(ids)
        for start in range(0, total, PINECONE_BATCH):
            end = min(start + PINECONE_BATCH, total)
            batch = [
                {"id": ids[i],
                 "values": vectors[i].tolist(),
                 "metadata": self._metadata(chunks[i])}
                for i in range(start, end)
            ]
            self._index.upsert(vectors=batch, namespace=self.namespace)
            print(f"\r[pinecone] upserted {end}/{total} -> "
                  f"{PINECONE_INDEX}/{self.namespace}", end="", flush=True)
        print()

        # Serverless upserts are eventually consistent: a query issued straight
        # after a write can return an incomplete count. Wait for the vector
        # count to settle so a build followed by an immediate query is correct.
        self._await_count(total)

    def _await_count(self, expected: int, timeout: int = 90) -> None:
        deadline = time.time() + timeout
        last = -1
        while time.time() < deadline:
            got = self._namespace_count()
            if got >= expected:
                print(f"[pinecone] {got} vectors visible in "
                      f"'{self.namespace}' namespace")
                return
            if got != last:
                print(f"\r[pinecone] indexing… {got}/{expected}", end="", flush=True)
                last = got
            time.sleep(2)
        print(f"\n[pinecone] warning: only {self._namespace_count()}/{expected} "
              f"vectors visible after {timeout}s; queries may be incomplete.")

    def _namespace_count(self) -> int:
        try:
            st = self._index.describe_index_stats()
            ns = st.get("namespaces", {}) or {}
            return int(ns.get(self.namespace, {}).get("vector_count", 0))
        except Exception:                                     # noqa: BLE001
            return 0

    # --------------------------------------------------------------- read
    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self._index is None:
            self.connect()
        res = self._index.query(
            vector=vector[0].tolist(),
            top_k=k,
            namespace=self.namespace,
            include_values=False,
            include_metadata=False,   # chunks are rehydrated from the local map
        )
        return [(m["id"], float(m["score"])) for m in res.get("matches", [])]

    # -------------------------------------------------------- lifecycle
    def exists(self) -> bool:
        try:
            pc = self._client()
            if PINECONE_INDEX not in {i["name"] for i in pc.list_indexes()}:
                return False
            self._index = pc.Index(PINECONE_INDEX)
            return self._namespace_count() > 0
        except VectorStoreError:
            raise
        except Exception:                                     # noqa: BLE001
            return False

    def drop(self) -> None:
        if self._index is None:
            try:
                self._index = self._client().Index(PINECONE_INDEX)
            except Exception:                                 # noqa: BLE001
                return
        try:
            self._index.delete(delete_all=True, namespace=self.namespace)
            print(f"[pinecone] cleared namespace '{self.namespace}'")
        except Exception:                                     # noqa: BLE001
            pass      # namespace not existing yet is the normal first-run case

    def persist(self) -> None:
        """No-op: Pinecone is already durable server-side."""

    def connect(self, ids: Sequence[str] | None = None) -> None:
        # `ids` is accepted for interface parity with FaissStore but unused:
        # Pinecone returns ids with every match, so no local mapping is needed.
        pc = self._client()
        if PINECONE_INDEX not in {i["name"] for i in pc.list_indexes()}:
            raise VectorStoreError(
                f"Pinecone index '{PINECONE_INDEX}' does not exist. Build it:\n"
                f"  python -m rag.retrieval --rebuild")
        self._index = pc.Index(PINECONE_INDEX)
        if self._namespace_count() == 0:
            raise VectorStoreError(
                f"Pinecone index '{PINECONE_INDEX}' has no vectors in namespace "
                f"'{self.namespace}'. Build it:\n"
                f"  python -m rag.retrieval --rebuild")

    def stats(self) -> dict:
        try:
            st = self._index.describe_index_stats()
            return {"store": "pinecone", "index": PINECONE_INDEX,
                    "namespace": self.namespace,
                    "vectors": self._namespace_count(),
                    "dim": st.get("dimension"),
                    "total_vectors": st.get("total_vector_count")}
        except Exception as exc:                              # noqa: BLE001
            return {"store": "pinecone", "error": str(exc)[:200]}


# ==========================================================================
STORES = {"faiss": FaissStore, "pinecone": PineconeStore}


def make_store(strategy: str, backend: str | None = None) -> VectorStore:
    backend = (backend or VECTOR_STORE).lower()
    if backend not in STORES:
        raise VectorStoreError(
            f"Unknown VECTOR_STORE={backend!r}. Use one of: {list(STORES)}")
    return STORES[backend](strategy)
