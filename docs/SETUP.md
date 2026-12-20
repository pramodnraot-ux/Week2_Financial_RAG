# Setup Guide — Step by Step

Financial Document Intelligence RAG · Week 2 · Track 2 (LangChain + LangGraph)

This guide takes you from a fresh clone to a running chat UI and a completed
evaluation run. Every command is copy-pasteable. Expect **~10 minutes** total,
most of it waiting on downloads and embeddings.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.10+** | `python3 --version` — 3.12 recommended |
| **~500 MB disk** | filings, indexes, and dependencies |
| **An OpenRouter API key** | free tier works; Gen Academy provides credits |
| **Internet access** | to reach SEC EDGAR and your LLM provider |

No database, no Docker, no GPU.

---

## Step 1 — Get the code

```bash
git clone <your-repo-url>
cd webapp
```

---

## Step 2 — Create a virtual environment

Keeping dependencies isolated avoids version conflicts with anything else on
your machine.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Your prompt should now be prefixed with `(.venv)`.

---

## Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Installs LangChain, LangGraph, FAISS, rank-bm25, FastAPI and the ingestion
libraries. Takes 1–2 minutes.

<details>
<summary><strong>If <code>faiss-cpu</code> fails to install</strong></summary>

FAISS ships prebuilt wheels for most platforms. On an unsupported one:

```bash
pip install faiss-cpu --only-binary :all:
# or with conda:
conda install -c pytorch faiss-cpu
```
</details>

---

## Step 4 — Configure your API key

```bash
cp .env.example .env
```

Open `.env` and set your key:

```bash
OPENROUTER_API_KEY=sk-or-v1-your-actual-key-here
GEN_MODEL=openai/gpt-4o-mini
```

Get a key at **https://openrouter.ai/keys**.

### Choosing a model

`GEN_MODEL` is used for all three LLM steps (routing, reranking, generation).

| Model | Why |
|---|---|
| `openai/gpt-4o-mini` | **recommended** — cheap, reliable JSON, good instruction following |
| `google/gemini-2.0-flash-001` | fastest, very cheap |
| `anthropic/claude-3.5-haiku` | strongest at refusing when grounding is weak |
| `meta-llama/llama-3.3-70b-instruct` | open-weights option |

### Embeddings — important

**OpenRouter does not serve an `/embeddings` endpoint.** You have two options:

**Option A — use any OpenAI-compatible embeddings endpoint** (best retrieval quality):
```bash
EMBED_PROVIDER=auto
EMBED_API_KEY=sk-your-openai-key
EMBED_BASE_URL=https://api.openai.com/v1
EMBED_MODEL=text-embedding-3-small
```
Embedding the whole corpus costs roughly **$0.01** at current prices.

**Option B — no embedding key at all** (zero cost, fully offline):
```bash
EMBED_PROVIDER=local
```
This uses the built-in encoder in `rag/embeddings.py`: TF-IDF over word
1–2-grams and character 3–5-grams, reduced to 384 dimensions with TruncatedSVD
and L2-normalised. It is a genuine dense latent-semantic encoder fitted on the
corpus itself. It is weaker than a transformer on paraphrased questions, but
strong on financial vocabulary, and the pipeline runs end to end without it
costing anything.

With `EMBED_PROVIDER=auto` (the default) the API is tried first and the local
encoder is used automatically if no key is configured or the endpoint is
unreachable.

### Set a contact address for SEC EDGAR

EDGAR requires a descriptive `User-Agent` with a real contact address, and
rate-limits or blocks requests without one:

```bash
SEC_USER_AGENT=GenAcademy Week2 RAG Project your.email@example.com
```

---

## Step 5 — Verify your provider works

```bash
python -m rag.llm
```

Expected:
```
OK    openai/gpt-4o-mini @ https://openrouter.ai/api/v1 -> OK
```

If you see `FAIL`, fix it before continuing — the rest of the pipeline depends
on it. See [Troubleshooting](#troubleshooting).

---

## Step 6 — Ingest the corpus

```bash
python -m rag.ingest
```

Downloads three 10-K filings from SEC EDGAR and cleans them: strips markup and
boilerplate, linearises tables into pipe-delimited Markdown so row/column
association survives, and recovers the `Item N.` section headings used later for
citations.

Expected (~1 minute):
```
[ingest] NVDA-FY2026: downloading https://www.sec.gov/Archives/...
[ingest] NVDA-FY2026: 964 blocks (62 tables)
[ingest] AMD-FY2025: 912 blocks (66 tables)
[ingest] INTC-FY2025: 1445 blocks (150 tables)
```

Raw HTML lands in `data/raw/`, cleaned blocks in `data/processed/`. Re-running
uses the cache; add `--force` to refetch.

---

## Step 7 — Build the indexes

```bash
python -m rag.retrieval --rebuild
```

Chunks the corpus with **both** strategies, embeds every chunk, and builds a
FAISS dense index plus a BM25 sparse index for each.

Expected (~2 minutes with an API encoder, faster locally):
```
[embed] using api:text-embedding-3-small
[index] fixed: embedding 1274 chunks with api:text-embedding-3-small
[index] fixed: FAISS(1536d) + BM25 ready
[index] semantic: embedding 950 chunks with api:text-embedding-3-small
[index] semantic: FAISS(1536d) + BM25 ready
[index] all indexes ready
```

Both indexes are built so you can switch strategies in the UI and reproduce the
comparison report without rebuilding.

---

## Step 8 — Ask a question from the command line

Quickest way to confirm the whole pipeline works:

```bash
python -m rag.graph "What was NVIDIA's total revenue in fiscal 2026?"
```

Expected:
```
NVIDIA's total revenue in fiscal 2026 was $ 215,938 million, an increase of
$ 85,441 million, or 65%, from fiscal 2025. [1]

  [1] NVDA FY2026 10-K - Item 7. Management's Discussion and Analysis (table, score 10.0)

verification: {'faithfulness': 1.0, ..., 'passed': True}
trace: route: single companies=['NVDA'] | retrieve[hybrid]: 12 candidates |
       rerank: top_score=10.0 kept=5 | generate: 1 citations | verify: faithfulness=1.00
```

Try the refusal path too:

```bash
python -m rag.graph "What is Qualcomm's revenue for fiscal 2025?"
```

It should decline rather than answer — Qualcomm is not in the corpus.

---

## Step 9 — Start the web app

```bash
uvicorn web.server:app --host 0.0.0.0 --port 3000
```

Open **http://localhost:3000**.

You get a chat UI with:
- the corpus and chunk statistics in the sidebar
- live switches for chunking strategy, retriever mode and reranking
- all 20 evaluation questions as one-click chips
- per-answer citations, faithfulness score, and the full pipeline trace

Stop with `Ctrl+C`.

<details>
<summary><strong>Running it as a background service (PM2)</strong></summary>

```bash
pm2 start ecosystem.config.cjs
pm2 logs financial-rag --nostream
pm2 restart financial-rag
pm2 delete financial-rag
```
</details>

---

## Step 10 — Run the evaluation

```bash
python -m eval.run_eval
```

Runs 20 questions across 6 configurations (120 questions, ~20 minutes, ~360 LLM
calls). For a faster pass:

```bash
python -m eval.run_eval --quick          # 3 configurations
python -m eval.run_eval --limit 5        # first 5 questions only
python -m eval.run_eval --config semantic:rerank:hybrid   # one configuration
```

Then render the reports:

```bash
python -m eval.make_report
```

Produces:
- `reports/EVALUATION_REPORT.md` — per-question results, category breakdown, failure analysis
- `reports/COMPARISON_REPORT.md` — chunking comparison and reranking impact
- `reports/eval_results.json` — raw scored data

---

## Troubleshooting

**`LLMError: No generation API key configured`**
`.env` is missing or unreadable. Confirm it sits next to `README.md` and
contains `OPENROUTER_API_KEY=`. Copy it from `.env.example` if needed.

**`HTTP 401` from the LLM provider**
The key is wrong or expired. Regenerate it at openrouter.ai/keys. Check for a
trailing space or quote marks in `.env` — the value should be unquoted.

**`HTTP 402` / insufficient credits**
Your OpenRouter balance is empty. Add credits, or switch `GEN_MODEL` to a free
variant such as `meta-llama/llama-3.3-70b-instruct:free`.

**`HTTP 403` from sec.gov**
EDGAR rejected the request because `SEC_USER_AGENT` lacks a real contact
address. Set it to something like `Your Name your.email@example.com`.

**`RuntimeError: No processed blocks found`**
You skipped Step 6. Run `python -m rag.ingest`.

**`Local encoder not fitted yet`**
You skipped Step 7. Run `python -m rag.retrieval --rebuild`.

**Answers cite the wrong company**
Expected with `strategy=fixed` — that is the finding the comparison report
documents. Switch to `semantic` in the sidebar.

**Everything is refused**
`MIN_RERANK_SCORE` is too high for your model, or retrieval is genuinely weak.
Lower it in `.env` (try `3.0`) and rebuild nothing — it is read at query time.

**Port 3000 already in use**
```bash
uvicorn web.server:app --host 0.0.0.0 --port 8080
```

---

## Clean rebuild

```bash
rm -rf data/raw/*.htm data/processed/*.jsonl indexes/*
python -m rag.ingest --force
python -m rag.retrieval --rebuild
```
