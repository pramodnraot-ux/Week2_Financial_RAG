# Financial Document Intelligence RAG

**The Gen Academy · Week 2 Project · Use Case 2 · Track 2 (LangChain + LangGraph)**

A retrieval-augmented question-answering system over SEC 10-K annual reports that
answers financial questions with **inline citations back to the exact section of the
source filing**, and **refuses when it cannot ground the answer** instead of guessing.

---

## The one-liner

> My RAG app helps **financial analysts** answer **quantitative and risk-disclosure questions**
> from **three semiconductor 10-K annual reports (NVDA FY2026, AMD FY2025, INTC FY2025 —
> ~3,300 cleaned blocks from SEC EDGAR)** in a **web chat UI** with **≥95% faithfulness**
> and a **p95 latency under 20 seconds**.

---

## Quick start

```bash
git clone <your-repo-url> && cd webapp

python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                   # then add your OpenRouter key

python -m rag.ingest                   # download + clean 3 filings from EDGAR (~1 min)
python -m rag.retrieval --rebuild      # chunk + embed + build both indexes (~2 min)

uvicorn web.server:app --host 0.0.0.0 --port 3000
# open http://localhost:3000
```

Full step-by-step instructions, including what each command does and how to
troubleshoot, are in **[docs/SETUP.md](docs/SETUP.md)**.

---

## What it does

| Capability | Implementation |
|---|---|
| **Table-aware ingestion** | SEC HTML → pipe-delimited Markdown tables so row/column association survives |
| **Two chunking strategies** | `fixed` (400-token baseline) vs `semantic` (structure/table-aware) — switchable at query time |
| **Hybrid retrieval** | FAISS dense (cosine) + BM25 sparse, merged with Reciprocal Rank Fusion |
| **LLM reranking** | Each of 12 candidates scored 0–10 for usefulness; top-5 reach the generator |
| **Query routing** | Extracts company + fiscal year, fans comparison questions into per-company subqueries |
| **Grounded citations** | Every numeric claim carries `[n]` linking to the passage and the SEC source URL |
| **Refusal path** | Below a confidence floor the generator is never reached |
| **Faithfulness verifier** | Post-generation check that every figure appears in the cited passage |
| **Chat UI** | Live pipeline trace, all retrieved passages, per-answer faithfulness score |

---

## Architecture

```
SEC EDGAR (3 × 10-K HTML)
        │
        ▼
  rag/ingest.py ─────── strip markup · linearise tables · recover Item sections
        │                                    3,321 clean blocks (278 tables)
        ▼
 rag/chunking.py ────── fixed (1,274 chunks)   vs   semantic (950 chunks, 278 intact tables)
        │
        ▼
rag/embeddings.py ──── text-embedding-3-small (1536-d), local TF-IDF+SVD fallback
        │
        ▼
 rag/retrieval.py ──── FAISS dense ─┐
                                     ├─ RRF fusion ── LLM reranker (0–10)
                       BM25 sparse ─┘
        │
        ▼
    rag/graph.py  LangGraph state machine
        │
        │   route ──→ retrieve ──→ rerank ──┬──→ generate ──→ verify ──→ END
        │                                   └──→ refuse ───────────────→ END
        ▼
  web/server.py  FastAPI + chat UI
```

### LangGraph nodes

| Node | Role |
|---|---|
| `route` | Classify intent (`single` / `comparison` / `out_of_scope`), extract companies, emit 1–3 subqueries |
| `retrieve` | Run hybrid retrieval per subquery, dedupe by chunk id |
| `rerank` | LLM relevance scoring; per-company quota so comparisons stay balanced |
| `gate` | Conditional edge — below `MIN_RERANK_SCORE` route to `refuse` |
| `generate` | Answer strictly from passages, citing `[n]` |
| `verify` | Faithfulness check; flags uncited figures and figures absent from context |
| `refuse` | Explain what is missing and show the closest passages found |

---

## Corpus

| Document | Company | FY | Filed | Source |
|---|---|---|---|---|
| `NVDA-FY2026` | NVIDIA Corporation | 2026 | 2026-02-25 | [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm) |
| `AMD-FY2025` | Advanced Micro Devices | 2025 | 2026-02-04 | [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm) |
| `INTC-FY2025` | Intel Corporation | 2025 | 2026-01-23 | [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/50863/000005086326000011/intc-20251227.htm) |

Three competitors in one industry is a deliberate choice: their filings share
near-identical boilerplate, so the retriever must disambiguate rather than
pattern-match. It is what makes the comparison questions genuinely hard.

---

## Evaluation

20 questions across six categories — table lookup, exact token, semantic,
multi-document, ambiguous, and unanswerable.

```bash
python -m eval.run_eval          # full matrix: 6 configurations × 20 questions
python -m eval.run_eval --quick  # 3 configurations
python -m eval.make_report       # render both Markdown reports
```

Outputs:
- **[reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md)** — per-question results, category breakdown, failure analysis
- **[reports/COMPARISON_REPORT.md](reports/COMPARISON_REPORT.md)** — chunking comparison + reranking impact
- `reports/eval_results.json` — raw scored results

### Metrics

| Metric | Definition |
|---|---|
| Recall@5 | Top-5 contained a chunk from the expected filing |
| Precision@5 | Share of cited passages from the expected filing |
| Correctness | Gold figure present in the answer / correct refusal |
| Faithfulness | Every numeric claim cited **and** the figure appears in the cited passage |
| Refusal accuracy | Unanswerable questions correctly declined |
| Over-refusal rate | Answerable questions wrongly declined (lower is better) |

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Chat UI |
| `GET` | `/api/health` | Provider + index status |
| `GET` | `/api/corpus` | Filings and chunk statistics |
| `GET` | `/api/questions` | The 20 evaluation questions |
| `GET` | `/api/report` | Latest evaluation summary |
| `POST` | `/api/ask` | `{question, strategy, rerank, mode}` → answer + citations + trace |

```bash
curl -X POST http://localhost:3000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Compare NVIDIA and AMD revenue","strategy":"semantic","rerank":true,"mode":"hybrid"}'
```

---

## Configuration

All knobs live in `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | — | Generation key |
| `GEN_MODEL` | `openai/gpt-4o-mini` | Routing, reranking, generation |
| `EMBED_PROVIDER` | `auto` | `auto` / `api` / `local` |
| `TOP_K_FINAL` | `5` | Passages given to the generator |
| `MIN_RERANK_SCORE` | `4.0` | Refusal threshold (0–10) |
| `DEFAULT_STRATEGY` | `semantic` | Chunking strategy |

**Embeddings note:** OpenRouter does not serve an `/embeddings` endpoint. Set
`EMBED_BASE_URL`/`EMBED_API_KEY` to any OpenAI-compatible endpoint, or set
`EMBED_PROVIDER=local` to use the built-in corpus-fitted TF-IDF+SVD encoder,
which needs no key and no credits.

---

## Project structure

```
webapp/
├── rag/
│   ├── config.py        env-driven settings, corpus definition
│   ├── ingest.py        EDGAR download, HTML cleaning, table linearisation
│   ├── chunking.py      fixed vs semantic strategies
│   ├── embeddings.py    API encoder + local TF-IDF/SVD fallback
│   ├── retrieval.py     FAISS + BM25 + RRF + LLM reranker
│   ├── llm.py           OpenAI-compatible client with retries
│   └── graph.py         LangGraph state machine
├── eval/
│   ├── questions.json   20 evaluation questions
│   ├── run_eval.py      scoring harness
│   └── make_report.py   Markdown report generator
├── web/
│   ├── server.py        FastAPI app
│   └── static/          chat UI
├── docs/
│   ├── SETUP.md         step-by-step setup guide
│   ├── FRAMEWORK.md     the Week 2 RAG framework, filled in
│   └── DEMO_SCRIPT.md   5-minute video walkthrough
└── reports/             generated evaluation output
```

---

## Deployment status

- **Platform**: runs anywhere Python 3.10+ runs (local, VM, container)
- **Status**: ✅ working locally; public demo URL available while the sandbox is live
- **Stack**: LangChain · LangGraph · FAISS · BM25 · FastAPI · Tailwind
- **Not Cloudflare Pages**: FAISS and the Python RAG stack need a real runtime
