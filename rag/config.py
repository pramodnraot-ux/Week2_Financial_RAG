"""
Central configuration for the Financial Document Intelligence RAG pipeline.

All model/provider settings are environment-driven so the same code runs
against OpenRouter (default, per the Week 2 handout credits) or any other
OpenAI-compatible endpoint.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "indexes"
REPORT_DIR = ROOT / "reports"
EVAL_DIR = ROOT / "eval"

for _d in (DATA_RAW, DATA_PROCESSED, INDEX_DIR, REPORT_DIR, EVAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env(*names: str, default: str = "") -> str:
    for n in names:
        v = os.getenv(n)
        if v:
            return v.strip()
    return default


# --------------------------------------------------------------------------
# Generation provider (OpenRouter by default)
# --------------------------------------------------------------------------
GEN_API_KEY = _env("OPENROUTER_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY")
GEN_BASE_URL = _env(
    "OPENROUTER_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL",
    default="https://openrouter.ai/api/v1",
)
GEN_MODEL = _env("GEN_MODEL", default="openai/gpt-4o-mini")
RERANK_MODEL = _env("RERANK_MODEL", default=GEN_MODEL)

# --------------------------------------------------------------------------
# Embedding provider.
# OpenRouter does NOT serve an /embeddings endpoint, so embeddings fall back to
# a separate OpenAI-compatible endpoint, or to a local hash-free TF-IDF-SVD
# encoder when no embedding key is configured (keeps the project runnable
# offline / with zero extra credits).
# --------------------------------------------------------------------------
EMBED_PROVIDER = _env("EMBED_PROVIDER", default="auto")  # auto | api | local
EMBED_API_KEY = _env("EMBED_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")
EMBED_BASE_URL = _env("EMBED_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1")
EMBED_MODEL = _env("EMBED_MODEL", default="text-embedding-3-small")
EMBED_BATCH = int(_env("EMBED_BATCH", default="64"))

# --------------------------------------------------------------------------
# Vector store backend.
#   faiss    - local, exact, no key, no network (default; reproduces the
#              numbers already in reports/)
#   pinecone - managed serverless vector DB; survives restarts, shared across
#              machines, scales past memory
# Only the DENSE vectors move to Pinecone. BM25 is an in-process term model and
# always stays local, so hybrid retrieval is half-remote by design.
# --------------------------------------------------------------------------
VECTOR_STORE = _env("VECTOR_STORE", default="faiss").lower()

PINECONE_API_KEY = _env("PINECONE_API_KEY")
PINECONE_INDEX = _env("PINECONE_INDEX", default="financial-rag")
PINECONE_CLOUD = _env("PINECONE_CLOUD", default="aws")
PINECONE_REGION = _env("PINECONE_REGION", default="us-east-1")
# Vectors are L2-normalised before upsert, so cosine and dotproduct rank
# identically; cosine is kept because it is the Pinecone default and makes the
# scores directly comparable to the FAISS IndexFlatIP scores.
PINECONE_METRIC = _env("PINECONE_METRIC", default="cosine")
PINECONE_BATCH = int(_env("PINECONE_BATCH", default="100"))

# --------------------------------------------------------------------------
# Retrieval knobs (the framework's "Retrieve" row)
# --------------------------------------------------------------------------
TOP_K_DENSE = int(_env("TOP_K_DENSE", default="12"))
TOP_K_SPARSE = int(_env("TOP_K_SPARSE", default="12"))
TOP_K_FUSED = int(_env("TOP_K_FUSED", default="12"))
TOP_K_FINAL = int(_env("TOP_K_FINAL", default="5"))
RRF_K = int(_env("RRF_K", default="60"))

# Confidence floor: below this the graph takes the refusal path instead of
# answering. Designed first, per the handout's tip.
MIN_RERANK_SCORE = float(_env("MIN_RERANK_SCORE", default="4.0"))

# --------------------------------------------------------------------------
# Chunking strategies compared in the report
# --------------------------------------------------------------------------
FIXED_CHUNK_TOKENS = int(_env("FIXED_CHUNK_TOKENS", default="400"))
FIXED_CHUNK_OVERLAP = int(_env("FIXED_CHUNK_OVERLAP", default="80"))
SEMANTIC_MAX_TOKENS = int(_env("SEMANTIC_MAX_TOKENS", default="700"))
SEMANTIC_MIN_TOKENS = int(_env("SEMANTIC_MIN_TOKENS", default="120"))

STRATEGIES = ("fixed", "semantic")
DEFAULT_STRATEGY = _env("DEFAULT_STRATEGY", default="semantic")


@dataclass
class FilingSpec:
    """One SEC filing in the corpus."""
    ticker: str
    company: str
    cik: str
    accession: str
    document: str
    fiscal_year: str
    filed: str

    @property
    def doc_id(self) -> str:
        return f"{self.ticker}-FY{self.fiscal_year}"

    @property
    def url(self) -> str:
        acc = self.accession.replace("-", "")
        return (
            f"https://www.sec.gov/Archives/edgar/data/{int(self.cik)}/"
            f"{acc}/{self.document}"
        )


# The corpus: 10-K annual reports from three semiconductor companies.
# Same industry + same fiscal period => queries that genuinely span documents
# and force the retriever to disambiguate between near-identical language.
CORPUS: list[FilingSpec] = [
    FilingSpec("NVDA", "NVIDIA Corporation", "0001045810",
               "0001045810-26-000021", "nvda-20260125.htm", "2026", "2026-02-25"),
    FilingSpec("AMD", "Advanced Micro Devices, Inc.", "0000002488",
               "0000002488-26-000018", "amd-20251227.htm", "2025", "2026-02-04"),
    FilingSpec("INTC", "Intel Corporation", "0000050863",
               "0000050863-26-000011", "intc-20251227.htm", "2025", "2026-01-23"),
]

SEC_USER_AGENT = _env(
    "SEC_USER_AGENT",
    default="GenAcademy Week2 RAG Project contact@example.com",
)

CORPUS_BY_ID = {f.doc_id: f for f in CORPUS}
TICKERS = [f.ticker for f in CORPUS]
