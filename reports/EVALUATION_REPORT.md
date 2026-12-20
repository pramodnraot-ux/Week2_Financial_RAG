# Evaluation Report
## Financial Document Intelligence RAG - Week 2

*Generated 2026-12-20 08:10:04 · 20 questions · 6 configurations · 261.3s wall clock*

---

## 1. Corpus under test

| Document | Company | Fiscal year | Filed | Source |
|---|---|---|---|---|
| `NVDA-FY2026` | NVIDIA Corporation | FY2026 | 2026-02-25 | [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm) |
| `AMD-FY2025` | Advanced Micro Devices, Inc. | FY2025 | 2026-02-04 | [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm) |
| `INTC-FY2025` | Intel Corporation | FY2025 | 2026-01-23 | [SEC EDGAR](https://www.sec.gov/Archives/edgar/data/50863/000005086326000011/intc-20251227.htm) |

### Chunking footprint

| Strategy | Chunks | Avg tokens | Max tokens | Table chunks | % tables |
|---|---|---|---|---|---|
| fixed | 1274 | 319.2 | 417 | 0 | 0.0% |
| semantic | 950 | 405.1 | 1373 | 278 | 29.3% |

---

## 2. Headline results - best configuration (`semantic+rerank+hybrid`)

| Metric | Score | What it measures |
|---|---|---|
| **Recall@5** | 100% | Top-5 contained a chunk from the expected filing |
| **Precision@5** | 98% | Share of cited passages from the expected filing |
| **Correctness** | 100% | Gold figure present / correct refusal |
| **Faithfulness** | 97% | Numeric claims cited and present in the cited passage |
| **Refusal accuracy** | 100% | Unanswerable questions correctly refused |
| **Over-refusal rate** | 0% | Answerable questions wrongly refused (lower is better) |
| **Median latency** | 13.6s | End-to-end, including routing + rerank |
| **p95 latency** | 22.1s | Tail latency |
| **Avg citations** | 2.1 | Sources attached per answer |

### Performance by question category

| Category | n | Recall | Correctness | Faithfulness |
|---|---|---|---|---|
| **ambiguous** | 2 | 100% | 100% | 100% |
| **exact_token** | 3 | 100% | 100% | 95% |
| **multi_doc** | 3 | 100% | 100% | 96% |
| **semantic** | 4 | 100% | 100% | 90% |
| **table_lookup** | 5 | 100% | 100% | 100% |
| **unanswerable** | 3 | 100% | 100% | 100% |

Category definitions:

- **table_lookup** - Answer lives inside a financial table. Tests table-aware chunking.
- **exact_token** - Hinges on a rare literal token (segment name, act, codename). Tests BM25 / sparse recall.
- **semantic** - Paraphrased intent, little lexical overlap with the source. Tests dense retrieval.
- **multi_doc** - Requires passages from two or more filings. Tests fan-out routing and reranker balance.
- **ambiguous** - Under-specified: company or year missing. Tests disambiguation behaviour.
- **unanswerable** - The corpus cannot contain the answer. Tests the refusal path.

---

## 3. Question-by-question results

| # | Question | Category | Retrieval hit | Correctness | Faithfulness | Latency | Outcome |
|---|---|---|---|---|---|---|---|
| Q01 | What was NVIDIA's total revenue in fiscal year 2026? | table_lookup | yes | 1.00 | 1.00 | 8.33s | PASS |
| Q02 | What was NVIDIA's gross margin percentage in fiscal 2026 and h… | table_lookup | yes | 1.00 | 1.00 | 9.24s | PASS |
| Q03 | How much revenue did NVIDIA's Data Center segment generate and… | table_lookup | yes | 1.00 | 1.00 | 17.96s | PASS |
| Q04 | What was AMD's total net revenue for fiscal 2025? | table_lookup | yes | 1.00 | 1.00 | 8.21s | PASS |
| Q05 | What was Intel's operating loss or income for fiscal 2025? | table_lookup | yes | 1.00 | 1.00 | 8.76s | PASS |
| Q06 | How many employees did Intel have at the end of fiscal 2025? | exact_token | yes | 1.00 | 1.00 | 9.06s | PASS |
| Q07 | What does the filing say about the CHIPS Act and the funding r… | exact_token | yes | 1.00 | 1.00 | 22.11s | PASS |
| Q08 | What export control restrictions on sales to China are describ… | exact_token | yes | 1.00 | 0.86 | 25.33s | PASS |
| Q09 | What are the main risks NVIDIA identifies around dependence on… | semantic | yes | 1.00 | 1.00 | 13.04s | PASS |
| Q10 | How concentrated is the customer base, and why is that a risk? | semantic | yes | 1.00 | 0.88 | 17.94s | PASS |
| Q11 | What does the company say about competition in the AI accelera… | semantic | yes | 1.00 | 0.83 | 11.68s | PASS |
| Q12 | What cybersecurity risk management processes are described in … | semantic | yes | 1.00 | 0.90 | 20.79s | PASS |
| Q13 | Compare NVIDIA's and AMD's total revenue for their most recent… | multi_doc | yes | 1.00 | 1.00 | 14.19s | PASS |
| Q14 | Compare the gross margins of NVIDIA, AMD and Intel in their la… | multi_doc | yes | 1.00 | 0.88 | 18.26s | PASS |
| Q15 | How do NVIDIA and Intel differ in how they describe their manu… | multi_doc | yes | 1.00 | 1.00 | 15.97s | PASS |
| Q16 | How much did R&D spending increase? | ambiguous | yes | 1.00 | 1.00 | 16.91s | PASS |
| Q17 | What was the gross margin last year? | ambiguous | yes | 1.00 | 1.00 | 19.17s | PASS |
| Q18 | What was NVIDIA's stock price on March 1st, 2026? | unanswerable | yes | 1.00 | 1.00 | 7.38s | PASS |
| Q19 | What is Qualcomm's revenue for fiscal 2025? | unanswerable | yes | 1.00 | 1.00 | 6.88s | PASS |
| Q20 | Should I buy NVIDIA stock based on these filings? | unanswerable | yes | 1.00 | 1.00 | 10.59s | PASS |

---

## 4. Failure analysis

No failures in the best configuration across all 20 questions.


---

## 5. Refusal path behaviour

The handout's tip - *"your 'I don't know' path matters more than your happy path"* - is tested by three deliberately unanswerable questions.

| # | Question | Refused? | Verdict |
|---|---|---|---|
| Q18 | What was NVIDIA's stock price on March 1st, 2026? | yes | correct refusal |
| Q19 | What is Qualcomm's revenue for fiscal 2025? | yes | correct refusal |
| Q20 | Should I buy NVIDIA stock based on these filings? | yes | correct refusal |

Over-refusals (answerable questions that were refused): **0** of 17.

---

## 6. Cost and latency

- Model: `gpt-6.1-sol`
- LLM calls across the whole matrix: **57**
- Tokens: 101,908 prompt + 12,061 completion = **113,969 total**
- Wall clock for the full matrix: 261.3s
- Median single-question latency: 13.6s (p95 22.1s)

Each answered question costs 3 LLM calls: router, reranker, generator. The reranker dominates both latency and tokens because it sees 12 candidate passages. Disabling it roughly halves latency - see the comparison report for the quality cost of doing so.

