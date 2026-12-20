# The Week 2 RAG Framework — Filled In

Financial Document Intelligence RAG · Use Case 2 · Track 2 (LangChain + LangGraph)

---

## The Primer: one-liner

> My RAG app helps **financial analysts and equity researchers** answer
> **quantitative figure lookups and risk-disclosure questions** from
> **three semiconductor 10-K annual reports (NVDA FY2026, AMD FY2025, INTC FY2025 —
> ~3,300 cleaned blocks pulled live from SEC EDGAR)** in a **web chat UI**
> with **≥95% faithfulness** and a **p95 latency under 20 seconds**.

Checked against the handout's three rules:

| Rule | How this one-liner satisfies it |
|---|---|
| **Name the corpus specifically** | Not "financial docs" — three named filings, named fiscal years, a known block count, and an owner (the SEC is the source of truth; filings are immutable once filed) |
| **Faithfulness, not just relevance** | The target metric is faithfulness: every numeric claim must carry a citation **and** that figure must appear in the cited passage. Measured automatically by the `verify` node, not eyeballed |
| **Latency is first-class** | A p95 ceiling of 20s was fixed before building, which is why reranking scores 12 candidates rather than 50, and routing uses a single cheap call |

---

## The Framework

### Use case

Financial analysts need to pull specific figures (revenue, gross margin, segment
breakdowns) and compare disclosure language across competitors without opening
three 200-page PDFs. Questions arrive in a web chat UI; answers must be
auditable, so every claim links back to the exact Item section of the source
filing on SEC.gov. The primary user is an analyst who already knows the domain
and will immediately spot a wrong number — which makes silent hallucination the
worst possible failure mode.

### Corpus

Three 10-K annual reports fetched live from the SEC EDGAR full-text archive:
**NVDA FY2026** (filed 2026-02-25), **AMD FY2025** (filed 2026-02-04), and
**INTC FY2025** (filed 2026-01-23). Format is EDGAR inline-XBRL HTML, ~10–20 MB
each, English, roughly 200 pages apiece — **3,321 cleaned blocks of which 278 are
tables**. The SEC is the source of truth and filings are immutable once filed, so
there is no reconciliation problem — only a freshness one.

Choosing three direct competitors in one industry is deliberate: their filings
share near-identical boilerplate ("we depend on a limited number of suppliers",
"export controls on sales to China"), so the retriever has to disambiguate by
company rather than pattern-match on topic. A corpus of three unrelated companies
would have made the project look easier than it is.

### Ingestion + cleaning

EDGAR HTML is ~20 MB of inline-styled `<span>` elements with no semantic markup,
so `get_text()` produces unusable soup. The pipeline (`rag/ingest.py`):

1. **Drops non-content nodes** — `<script>`, `<style>`, and the `ix:hidden` /
   `ix:references` XBRL blocks that carry machine-readable duplicates of every figure.
2. **Linearises tables instead of flattening them.** This is the single most
   important cleaning decision. SEC tables scatter `$`, the number, and `)` across
   separate `<td>` cells for visual alignment, so naive extraction yields
   `Revenue 130,497 60,922` with no way to tell which year is which. Each table
   becomes pipe-delimited Markdown with symbol-only cells merged into their
   neighbour, rebuilding `$ 130,497` and preserving row/column association.
3. **Recovers `Item N.` section boundaries** by regex over short heading-like
   blocks, then tags every downstream block with its section — this is what makes
   citations say "Item 7. MD&A" rather than "chunk 412".
4. **Drops boilerplate** — page numbers, "Table of Contents", repeated headers and
   footers, and orphan fragments under 40 characters.
5. **De-duplicates consecutive identical blocks**, since page furniture repeats
   on every one of ~200 pages.

### Ingestion + freshness

10-K filings are annual and immutable, so the freshness SLA is **one business day
after a new filing appears** — far looser than most RAG problems. Refresh is a
manual `python -m rag.ingest --force` followed by `python -m rag.retrieval
--rebuild`; raw HTML is cached on disk so re-ingestion costs nothing unless
forced. In production this would be a weekly cron polling the EDGAR submissions
JSON per CIK and rebuilding only when a new accession number appears. Requests
carry a descriptive `User-Agent` with a contact address and a 0.5s delay, per
EDGAR's fair-access policy.

### Chunking + embedding

**Two strategies are implemented and compared head-to-head** (the Project 2
deliverable):

- **`fixed`** — `RecursiveCharacterTextSplitter`, 400-token target with 80-token
  overlap over the flattened text. Tables get cut wherever the budget lands.
  Produces 1,274 chunks averaging 319 tokens and **0 intact tables**.
- **`semantic`** — structure-aware. A table is never split (one atomic chunk with
  its caption prepended); prose is packed up to 700 tokens within `Item` section
  boundaries, breaking only on paragraphs; undersized trailing chunks merge
  backwards. Produces 950 chunks averaging 405 tokens and **278 intact tables**.

Every semantic chunk is prefixed `[NVDA FY2026 10-K | Item 7. MD&A]`. On a
three-competitor corpus this is not cosmetic — without the ticker in the chunk
body, dense retrieval cannot distinguish NVIDIA's risk factors from Intel's,
because the language is nearly identical.

**Embedding model:** `text-embedding-3-small` (1536-d), chosen to match the chunk
size per the handout's capacity tip — a 400–700 token chunk carries enough signal
to justify 1536 dimensions, where a 384-d model would compress away the numeric
detail that these questions depend on. A local TF-IDF + TruncatedSVD encoder
(384-d, fitted on the corpus) is implemented as a fallback so the project runs
with zero embedding credits; the active encoder is recorded in the index and
stated in every report.

### Retrieve

**Store:** FAISS `IndexFlatIP` over L2-normalised vectors (exact cosine search —
at 950–1,274 chunks there is no reason to approximate) plus an in-memory
`BM25Okapi` index over the same chunks.

**Hybrid, not dense-only**, per the handout's tip. Dense retrieval misses exact
tokens that matter enormously here — `CHIPS Act`, `$215,938`, `Mellanox`, segment
names — because embeddings smear rare literals into their neighbours. BM25 misses
intent: "how profitable were they?" shares no vocabulary with "gross margin was
71.1%". The BM25 tokenizer is customised to keep `$`, `%` and decimal points,
which the default word-splitter destroys.

**Fusion:** Reciprocal Rank Fusion (k=60) over the two ranked lists. RRF is used
rather than weighted score blending because BM25 scores are unbounded while
cosine sits in [-1, 1] — fusing on rank sidesteps a normalisation problem that
has no stable solution across query types.

**Top-k:** 12 dense + 12 sparse → RRF → 12 fused candidates → LLM reranker scores
each 0–10 → **top 5 reach the generator**. Comparison questions get a per-company
quota at the rerank stage, otherwise the strongest-matching filing takes all five
slots and the model answers a two-company question with one company's data.

---

## The "I don't know" path — designed first

The handout's sharpest tip is that the refusal path matters more than the happy
path. In a financial setting this is not a style preference: an invented revenue
figure is worse than no answer, because it is silent, specific, and looks
authoritative.

Refusal is enforced at **three independent layers**:

1. **Router** — classifies out-of-scope questions (other companies, market data,
   events after the filing date, investment advice) before any retrieval happens.
2. **Confidence gate** — a LangGraph conditional edge. If the best reranked
   passage scores below `MIN_RERANK_SCORE` (4.0/10), control routes to `refuse`
   and the generator is **never called**. It cannot hallucinate from context it
   never receives.
3. **Post-generation verifier** — every numeric claim must carry a `[n]` citation
   and the figure must actually appear in the cited passage. Figures the model
   computed from cited inputs (e.g. a share-of-total percentage) are tracked
   separately as *derived* rather than hidden behind a clean score.

The refusal message names what was missing and lists the closest passages found
with their scores, so the analyst can judge whether to rephrase or conclude the
filing genuinely does not disclose it.

Both failure directions are measured: **refusal accuracy** (unanswerable
questions correctly declined) and **over-refusal rate** (answerable questions
wrongly declined). Tuning only the first produces a system that refuses
everything and scores perfectly on hallucination.
