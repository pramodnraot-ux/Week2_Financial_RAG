"""
Embedding backends.

Two interchangeable encoders behind one interface:

  1. ApiEmbeddings  - any OpenAI-compatible /embeddings endpoint
                      (text-embedding-3-small by default, 1536-dim).
                      OpenRouter does NOT expose /embeddings, so this uses a
                      separate EMBED_BASE_URL; the Genspark LLM proxy works.

  2. LocalEmbeddings - TF-IDF (word 1-2 grams + char 3-5 grams) reduced to
                      384 dims with TruncatedSVD, L2-normalised. This is a
                      genuine dense latent-semantic encoder, trained on the
                      corpus itself, requiring no API key, no credits and no
                      model download. It is weaker than a transformer on
                      paraphrase, but strong on financial vocabulary, so the
                      project still runs end-to-end offline.

`get_embeddings()` picks automatically: API if a key is configured and the
endpoint answers, otherwise local. The chosen backend is recorded in the index
so the evaluation report always states which encoder produced the numbers.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Protocol

import numpy as np
import requests

from .config import (EMBED_API_KEY, EMBED_BASE_URL, EMBED_BATCH, EMBED_MODEL,
                     EMBED_PROVIDER, INDEX_DIR)


class Encoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class ApiEmbeddings:
    """OpenAI-compatible embeddings endpoint."""

    def __init__(self, model: str = EMBED_MODEL, base_url: str = EMBED_BASE_URL,
                 api_key: str = EMBED_API_KEY) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.name = f"api:{model}"
        self.dim = 0

    def _post(self, batch: list[str]) -> list[list[float]]:
        resp = requests.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json={"model": self.model, "input": batch},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        data.sort(key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data]

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = [t[:8000] for t in texts[i:i + EMBED_BATCH]]
            vectors.extend(self._post(batch))
            if len(texts) > EMBED_BATCH:
                print(f"\r[embed] {min(i + EMBED_BATCH, len(texts))}/{len(texts)}",
                      end="", flush=True)
        if len(texts) > EMBED_BATCH:
            print()
        arr = np.asarray(vectors, dtype="float32")
        self.dim = arr.shape[1]
        return _l2(arr)

    def healthy(self) -> bool:
        if not self.api_key:
            return False
        try:
            self._post(["health check"])
            return True
        except Exception as exc:                      # noqa: BLE001
            print(f"[embed] API endpoint unavailable ({exc}); falling back to local")
            return False


class LocalEmbeddings:
    """Corpus-fitted TF-IDF + SVD latent semantic encoder (no API needed)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"local:tfidf-svd-{dim}"
        self._word = None
        self._char = None
        self._svd = None

    def fit(self, corpus: list[str]) -> "LocalEmbeddings":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from scipy.sparse import hstack

        self._word = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.6,
            sublinear_tf=True, max_features=200_000, strip_accents="unicode",
        )
        self._char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3,
            sublinear_tf=True, max_features=200_000,
        )
        w = self._word.fit_transform(corpus)
        c = self._char.fit_transform(corpus)
        x = hstack([w, c]).tocsr()
        dim = min(self.dim, x.shape[1] - 1, max(2, x.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=dim, random_state=42, n_iter=7)
        self._svd.fit(x)
        self.dim = dim
        ev = float(self._svd.explained_variance_ratio_.sum())
        print(f"[embed] local encoder fitted: dim={dim}, explained variance={ev:.3f}")
        return self

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        from scipy.sparse import hstack
        if self._svd is None:
            raise RuntimeError("LocalEmbeddings.fit() must be called first")
        w = self._word.transform(texts)
        c = self._char.transform(texts)
        x = hstack([w, c]).tocsr()
        return _l2(self._svd.transform(x).astype("float32"))

    def save(self, path: Path) -> None:
        with path.open("wb") as fh:
            pickle.dump({"word": self._word, "char": self._char,
                         "svd": self._svd, "dim": self.dim}, fh)

    @classmethod
    def load(cls, path: Path) -> "LocalEmbeddings":
        with path.open("rb") as fh:
            st = pickle.load(fh)
        obj = cls(dim=st["dim"])
        obj._word, obj._char, obj._svd = st["word"], st["char"], st["svd"]
        obj.name = f"local:tfidf-svd-{st['dim']}"
        return obj


def get_embeddings(corpus: list[str] | None = None,
                   strategy_tag: str = "default") -> Encoder:
    """Pick the best available encoder; fit/load the local one if needed."""
    local_path = INDEX_DIR / f"local-encoder-{strategy_tag}.pkl"

    if EMBED_PROVIDER in ("auto", "api"):
        api = ApiEmbeddings()
        if api.healthy():
            print(f"[embed] using {api.name}")
            return api
        if EMBED_PROVIDER == "api":
            raise RuntimeError("EMBED_PROVIDER=api but the endpoint is not reachable")

    if local_path.exists() and corpus is None:
        enc = LocalEmbeddings.load(local_path)
        print(f"[embed] using {enc.name} (loaded)")
        return enc
    if corpus is None:
        raise RuntimeError("Local encoder not fitted yet - build the index first.")
    enc = LocalEmbeddings().fit(corpus)
    enc.save(local_path)
    print(f"[embed] using {enc.name} (fitted)")
    return enc
