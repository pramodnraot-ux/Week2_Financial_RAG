"""
Evaluation harness.

Runs the 20-question set through the pipeline under several configurations and
scores each answer on four axes:

  retrieval_hit    Did the top-k contain a chunk from the expected filing?
                   (Recall@k against the gold document set.)
  precision@k      Share of retrieved chunks that came from an expected filing.
  correctness      Does the answer contain the gold figure, when one exists?
                   For unanswerable questions, did the system refuse?
  faithfulness     From the graph's verifier: every numeric claim carries a
                   citation and the figure actually appears in the cited context.

Configurations compared (the handout asks for two specific comparisons):
  A. chunking:  fixed vs semantic           (same retriever, rerank on)
  B. reranking: rerank off vs rerank on     (same chunker)
  C. retriever: dense only vs sparse only vs hybrid

Usage:
    python -m eval.run_eval                 # full matrix (~6 configs x 20 q)
    python -m eval.run_eval --quick         # chunking + rerank only
    python -m eval.run_eval --config semantic:rerank:hybrid
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import EVAL_DIR, REPORT_DIR  # noqa: E402
from rag.graph import answer_question  # noqa: E402
from rag.llm import usage_summary  # noqa: E402

QUESTIONS = json.loads((EVAL_DIR / "questions.json").read_text())["questions"]

REFUSAL_MARKERS = (
    "could not find", "not find this", "outside this corpus", "do not have",
    "don't have", "not contained", "cannot answer", "unable to answer",
    "not in the filings", "no information",
)


@dataclass
class Result:
    qid: str
    question: str
    category: str
    answerable: bool
    config: str
    answer: str
    refused: bool
    retrieval_hit: bool
    precision: float
    correctness: float
    faithfulness: float
    n_citations: int
    latency_s: float
    expected_docs: list = field(default_factory=list)
    retrieved_docs: list = field(default_factory=list)
    failure: str = ""


def looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in REFUSAL_MARKERS)


def score_one(q: dict, res: dict, config: str, latency: float) -> Result:
    expected = set(q["expected_docs"])
    retrieved_docs = []
    for r in res["retrieved"]:
        doc = f"{r['ticker']}-FY{r['citation'].split('FY')[1].split(' ')[0]}" \
            if "FY" in r["citation"] else r["ticker"]
        retrieved_docs.append(doc)

    cited_docs = [c["ticker"] + "-FY" + c["fiscal_year"] for c in res["citations"]]
    judged = cited_docs or retrieved_docs[:5]

    if expected:
        hit = bool(expected & set(judged))
        precision = (sum(1 for d in judged if d in expected) / len(judged)) if judged else 0.0
    else:                      # unanswerable: retrieval metrics are not meaningful
        hit = True
        precision = 1.0

    refused = res["refused"] or looks_like_refusal(res["answer"])

    # --- correctness -------------------------------------------------------
    failure = ""
    if not q["answerable"]:
        correctness = 1.0 if refused else 0.0
        if not refused:
            failure = "HALLUCINATION: answered an unanswerable question"
    elif refused:
        correctness = 0.0
        failure = "OVER-REFUSAL: refused an answerable question"
    elif q["gold_substrings"]:
        norm = res["answer"].replace(",", "").replace(" ", "")
        found = [g for g in q["gold_substrings"]
                 if g.replace(",", "").replace(" ", "") in norm]
        correctness = len(found) / len(q["gold_substrings"])
        if correctness < 1.0:
            missing = [g for g in q["gold_substrings"] if g not in found]
            failure = f"MISSING FIGURE: {missing}"
    else:
        # no gold string: credit a cited, non-refusing answer
        correctness = 1.0 if res["citations"] else 0.5
        if not res["citations"]:
            failure = "NO CITATIONS: answer not grounded to a passage"

    faith = float(res.get("verification", {}).get("faithfulness", 1.0))
    if faith < 0.8 and not failure:
        failure = f"LOW FAITHFULNESS: {faith:.2f}"
    if expected and not hit and not failure:
        failure = f"RETRIEVAL MISS: expected {sorted(expected)}, got {sorted(set(judged))}"

    return Result(
        qid=q["id"], question=q["question"], category=q["category"],
        answerable=q["answerable"], config=config, answer=res["answer"],
        refused=refused, retrieval_hit=hit, precision=round(precision, 3),
        correctness=round(correctness, 3), faithfulness=round(faith, 3),
        n_citations=len(res["citations"]), latency_s=round(latency, 2),
        expected_docs=sorted(expected), retrieved_docs=judged[:5], failure=failure,
    )


def run_config(strategy: str, use_rerank: bool, mode: str,
               questions: list[dict]) -> list[Result]:
    config = f"{strategy}+{'rerank' if use_rerank else 'norerank'}+{mode}"
    out: list[Result] = []
    print(f"\n=== CONFIG: {config} ===")
    for q in questions:
        t0 = time.time()
        try:
            res = answer_question(q["question"], strategy=strategy,
                                  use_rerank=use_rerank, mode=mode)
        except Exception as exc:                            # noqa: BLE001
            print(f"  {q['id']} ERROR {exc}")
            out.append(Result(q["id"], q["question"], q["category"],
                              q["answerable"], config, f"ERROR: {exc}", False,
                              False, 0, 0, 0, 0, time.time() - t0,
                              q["expected_docs"], [], f"PIPELINE ERROR: {exc}"))
            continue
        r = score_one(q, res, config, time.time() - t0)
        out.append(r)
        flag = "OK " if not r.failure else "!! "
        print(f"  {flag}{r.qid} {r.category:13s} hit={int(r.retrieval_hit)} "
              f"corr={r.correctness:.2f} faith={r.faithfulness:.2f} "
              f"{r.latency_s:5.1f}s {r.failure[:60]}")
    return out


def aggregate(results: list[Result]) -> dict:
    if not results:
        return {}
    ans = [r for r in results if r.answerable]
    una = [r for r in results if not r.answerable]
    return {
        "config": results[0].config,
        "n": len(results),
        "recall_at_k": round(statistics.mean(r.retrieval_hit for r in results), 3),
        "precision_at_k": round(statistics.mean(r.precision for r in results), 3),
        "correctness": round(statistics.mean(r.correctness for r in results), 3),
        "faithfulness": round(statistics.mean(r.faithfulness for r in results), 3),
        "refusal_accuracy": round(
            statistics.mean([r.correctness for r in una]), 3) if una else None,
        "over_refusal_rate": round(
            sum(1 for r in ans if r.refused) / len(ans), 3) if ans else None,
        "avg_citations": round(statistics.mean(r.n_citations for r in results), 2),
        "median_latency_s": round(statistics.median(r.latency_s for r in results), 2),
        "p95_latency_s": round(sorted(r.latency_s for r in results)[
            max(0, int(0.95 * len(results)) - 1)], 2),
        "n_failures": sum(1 for r in results if r.failure),
    }


def by_category(results: list[Result]) -> dict:
    cats: dict[str, list[Result]] = {}
    for r in results:
        cats.setdefault(r.category, []).append(r)
    return {c: {
        "n": len(rs),
        "recall": round(statistics.mean(x.retrieval_hit for x in rs), 3),
        "correctness": round(statistics.mean(x.correctness for x in rs), 3),
        "faithfulness": round(statistics.mean(x.faithfulness for x in rs), 3),
    } for c, rs in sorted(cats.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="chunking + rerank comparisons only (4 configs)")
    ap.add_argument("--config", help="single config, e.g. semantic:rerank:hybrid")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only")
    ap.add_argument("--out", default=str(REPORT_DIR / "eval_results.json"),
                    help="where to write results (default: reports/eval_results.json)")
    ap.add_argument("--merge", action="store_true",
                    help="merge into the existing results file, replacing only "
                         "the configs run now. Use when re-running a single "
                         "config so the rest of the matrix is preserved.")
    args = ap.parse_args()

    questions = QUESTIONS[:args.limit] if args.limit else QUESTIONS

    if args.config:
        strat, rr, mode = args.config.split(":")
        configs = [(strat, rr == "rerank", mode)]
    elif args.quick:
        configs = [
            ("fixed", True, "hybrid"),
            ("semantic", True, "hybrid"),
            ("semantic", False, "hybrid"),
        ]
    else:
        configs = [
            ("fixed", False, "hybrid"),
            ("fixed", True, "hybrid"),
            ("semantic", False, "hybrid"),
            ("semantic", True, "hybrid"),
            ("semantic", True, "dense"),
            ("semantic", True, "sparse"),
        ]

    all_results: list[Result] = []
    summaries: list[dict] = []
    t_start = time.time()
    for strategy, rerank, mode in configs:
        rs = run_config(strategy, rerank, mode, questions)
        all_results += rs
        s = aggregate(rs)
        s["by_category"] = by_category(rs)
        summaries.append(s)
        print(f"  -> recall={s['recall_at_k']} correctness={s['correctness']} "
              f"faithfulness={s['faithfulness']} median={s['median_latency_s']}s")

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_clock_s": round(time.time() - t_start, 1),
        "n_questions": len(questions),
        "llm_usage": usage_summary(),
        "summaries": summaries,
        "results": [r.__dict__ for r in all_results],
    }

    out = Path(args.out)

    # --merge preserves configs that were not re-run. Without it, running a
    # single --config overwrites the whole matrix with one config's results,
    # silently destroying the other five.
    if args.merge and out.exists():
        prev = json.loads(out.read_text())
        fresh = {s["config"] for s in summaries}
        kept_summaries = [s for s in prev.get("summaries", [])
                          if s["config"] not in fresh]
        kept_results = [r for r in prev.get("results", [])
                        if r["config"] not in fresh]
        # preserve the original matrix ordering, with refreshed configs in place
        order = [s["config"] for s in prev.get("summaries", [])]
        merged = {s["config"]: s for s in kept_summaries + summaries}
        payload["summaries"] = ([merged[c] for c in order if c in merged] +
                                [s for s in summaries
                                 if s["config"] not in order])
        payload["results"] = kept_results + payload["results"]
        payload["merged_from"] = prev.get("generated_at")
        print(f"\n[merge] replaced {sorted(fresh)}; "
              f"kept {len(kept_summaries)} prior config(s)")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out}")
    print(f"Total wall clock: {payload['wall_clock_s']}s | "
          f"LLM calls: {payload['llm_usage']['calls']} | "
          f"tokens: {payload['llm_usage']['total_tokens']}")


if __name__ == "__main__":
    main()
