"""
FastAPI server + chat UI for the Financial Document Intelligence RAG.

Endpoints
    GET  /                 chat UI
    GET  /api/health       provider + index status (drives the UI banner)
    GET  /api/corpus       filings in the index, with chunk stats per strategy
    POST /api/ask          run the LangGraph pipeline, return answer + citations
    GET  /api/questions    the 20 evaluation questions (UI quick-pick chips)
    GET  /api/report       latest evaluation results, if run
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.chunking import build_chunks, stats  # noqa: E402
from rag.config import (CORPUS, EVAL_DIR, GEN_MODEL, INDEX_DIR,  # noqa: E402
                        MIN_RERANK_SCORE, REPORT_DIR, TOP_K_FINAL,
                        VECTOR_STORE)
from rag.graph import answer_question  # noqa: E402
from rag.llm import probe, usage_summary  # noqa: E402
from rag.vectorstore import make_store  # noqa: E402

app = FastAPI(title="Financial Document Intelligence RAG", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


class AskRequest(BaseModel):
    question: str
    strategy: str = "semantic"
    rerank: bool = True
    mode: str = "hybrid"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC / "index.html"))


@app.get("/api/health")
def health() -> JSONResponse:
    """
    Index readiness is backend-specific: a FAISS file on disk, or a populated
    Pinecone namespace. Both also need the local BM25/chunk sidecar, since the
    sparse half of hybrid retrieval never moves to the vector DB.
    """
    indexes: dict[str, bool] = {}
    store_detail: dict[str, object] = {}
    for s in ("fixed", "semantic"):
        sidecar = (INDEX_DIR / f"meta-{s}.pkl").exists()
        try:
            dense_ok = make_store(s).exists()
        except Exception as exc:                              # noqa: BLE001
            dense_ok = False
            store_detail[s] = str(exc)[:200]
        indexes[s] = bool(dense_ok and sidecar)

    ok, msg = probe()
    return JSONResponse({
        "llm_ok": ok,
        "llm_detail": msg,
        "model": GEN_MODEL,
        "vector_store": VECTOR_STORE,
        "indexes": indexes,
        "store_detail": store_detail,
        "ready": ok and any(indexes.values()),
        "settings": {"top_k": TOP_K_FINAL, "refusal_threshold": MIN_RERANK_SCORE},
        "usage": usage_summary(),
    })


@app.get("/api/corpus")
def corpus() -> JSONResponse:
    docs = [{
        "doc_id": f.doc_id, "ticker": f.ticker, "company": f.company,
        "fiscal_year": f.fiscal_year, "filed": f.filed, "url": f.url,
    } for f in CORPUS]
    chunking = {}
    for s in ("fixed", "semantic"):
        try:
            chunking[s] = stats(build_chunks(s))
        except Exception:                                    # noqa: BLE001
            chunking[s] = {}
    return JSONResponse({"documents": docs, "chunking": chunking})


@app.get("/api/questions")
def questions() -> JSONResponse:
    data = json.loads((EVAL_DIR / "questions.json").read_text())
    return JSONResponse(data)


@app.get("/api/report")
def report() -> JSONResponse:
    path = REPORT_DIR / "eval_results.json"
    if not path.exists():
        return JSONResponse({"available": False,
                             "hint": "Run: python -m eval.run_eval"})
    data = json.loads(path.read_text())
    return JSONResponse({"available": True,
                         "generated_at": data.get("generated_at"),
                         "summaries": data.get("summaries", []),
                         "llm_usage": data.get("llm_usage", {})})


@app.post("/api/ask")
def ask(req: AskRequest) -> JSONResponse:
    q = (req.question or "").strip()
    if not q:
        return JSONResponse({"error": "Question is required."}, status_code=400)
    t0 = time.time()
    try:
        result = answer_question(q, strategy=req.strategy,
                                 use_rerank=req.rerank, mode=req.mode)
    except Exception as exc:                                  # noqa: BLE001
        return JSONResponse({"error": str(exc)[:500]}, status_code=500)
    result["latency_s"] = round(time.time() - t0, 2)
    return JSONResponse(result)
