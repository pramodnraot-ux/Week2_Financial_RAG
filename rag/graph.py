"""
LangGraph state machine for the answer flow.

    route -> retrieve -> rerank -> gate -+-> generate -> verify -> END
                                         |
                                         +-> refuse -> END

Design notes (mapping to the handout's framework):

  route     Cheap LLM pass that extracts which company/ies and fiscal year the
            question is about and classifies it (single-doc, comparison,
            unanswerable-by-corpus). On a 3-competitor corpus this is what
            stops "AMD's gross margin" from being answered with NVIDIA's table.
            A comparison question is fanned out into one retrieval per company
            so each gets its own slots in the context instead of competing.

  gate      The refusal path, designed first. If the best reranked passage
            scores below MIN_RERANK_SCORE, or the router already judged the
            question out of scope, we never reach the generator. This is the
            difference between "I could not find this in the filings" and a
            confident hallucination.

  verify    Post-generation faithfulness check. Every sentence containing a
            number must carry a [n] citation, and the cited passage must
            actually contain that figure. Failures are surfaced in the
            response rather than hidden, and they feed the eval report.
"""
from __future__ import annotations

import json
import re
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, StateGraph

from .config import (CORPUS, MIN_RERANK_SCORE, TICKERS, TOP_K_FINAL)
from .llm import chat
from .retrieval import Hit, get_index

CORPUS_DESCRIPTION = "; ".join(
    f"{f.ticker} ({f.company}) FY{f.fiscal_year} 10-K filed {f.filed}" for f in CORPUS
)


class RagState(TypedDict, total=False):
    question: str
    strategy: str
    use_rerank: bool
    mode: str                      # hybrid | dense | sparse
    route: dict
    hits: list
    answer: str
    citations: list
    refused: bool
    refusal_reason: str
    verification: dict
    trace: list


# --------------------------------------------------------------------------
# Node 1: route
# --------------------------------------------------------------------------
ROUTER_PROMPT = """You route questions against a fixed corpus of SEC 10-K filings.

CORPUS: {corpus}

QUESTION: {question}

Decide:
- companies: which tickers from {tickers} the question concerns. [] if none named and it is generic.
- intent: "single" (one company), "comparison" (two or more), or "out_of_scope"
  (the corpus cannot contain this: other companies, events after the filing dates,
   stock prices, personal advice, general knowledge).
- needs_table: true if answering requires a specific financial figure.
- subqueries: 1-3 focused retrieval queries. For a comparison, emit ONE query per
  company, each naming the company explicitly.

Return ONLY JSON:
{{"companies":["NVDA"],"intent":"single","needs_table":true,"subqueries":["NVIDIA FY2026 total revenue"]}}"""


def node_route(state: RagState) -> RagState:
    q = state["question"]
    try:
        raw = chat([{"role": "user", "content": ROUTER_PROMPT.format(
            corpus=CORPUS_DESCRIPTION, question=q, tickers=TICKERS)}],
            temperature=0, max_tokens=400)
        m = re.search(r"\{.*\}", raw, re.S)
        route = json.loads(m.group(0)) if m else {}
    except Exception as exc:                                  # noqa: BLE001
        route = {"error": str(exc)[:200]}

    route.setdefault("companies", [])
    route.setdefault("intent", "single")
    route.setdefault("needs_table", False)
    subs = [s for s in route.get("subqueries", []) if isinstance(s, str) and s.strip()]
    route["subqueries"] = subs[:3] or [q]
    trace = state.get("trace", []) + [f"route: {route.get('intent')} "
                                      f"companies={route.get('companies')} "
                                      f"subqueries={len(route['subqueries'])}"]
    return {"route": route, "trace": trace}


# --------------------------------------------------------------------------
# Node 2: retrieve (fan-out over subqueries, dedupe by chunk_id)
# --------------------------------------------------------------------------
def node_retrieve(state: RagState) -> RagState:
    index = get_index(state.get("strategy", "semantic"))
    mode = state.get("mode", "hybrid")
    pool: dict[str, Hit] = {}
    for sub in state["route"]["subqueries"]:
        for hit in index.hybrid(sub, mode=mode):
            prev = pool.get(hit.chunk.chunk_id)
            if prev is None or hit.fused_score > prev.fused_score:
                pool[hit.chunk.chunk_id] = hit
    hits = sorted(pool.values(), key=lambda h: h.fused_score, reverse=True)[:18]
    trace = state.get("trace", []) + [f"retrieve[{mode}]: {len(hits)} candidates"]
    return {"hits": hits, "trace": trace}


# --------------------------------------------------------------------------
# Node 3: rerank (with per-company quota so comparisons stay balanced)
# --------------------------------------------------------------------------
def node_rerank(state: RagState) -> RagState:
    if not state.get("use_rerank", True):
        hits = state["hits"][:TOP_K_FINAL]
        return {"hits": hits,
                "trace": state.get("trace", []) + ["rerank: skipped"]}

    index = get_index(state.get("strategy", "semantic"))
    ranked = index.rerank(state["question"], state["hits"], k=12)

    companies = state["route"].get("companies") or []
    if state["route"].get("intent") == "comparison" and len(companies) > 1:
        # guarantee each company gets slots, otherwise the stronger-matching
        # filing monopolises the whole context window
        per = max(2, TOP_K_FINAL // len(companies))
        picked: list[Hit] = []
        for tick in companies:
            picked += [h for h in ranked if h.chunk.ticker == tick][:per]
        for h in ranked:
            if h not in picked and len(picked) < TOP_K_FINAL + 1:
                picked.append(h)
        final = sorted(picked, key=lambda h: h.rerank_score or 0,
                       reverse=True)[:TOP_K_FINAL + 1]
    else:
        final = ranked[:TOP_K_FINAL]

    top = max((h.rerank_score or 0) for h in final) if final else 0
    trace = state.get("trace", []) + [f"rerank: top_score={top:.1f} kept={len(final)}"]
    return {"hits": final, "trace": trace}


# --------------------------------------------------------------------------
# Node 4: gate -> generate | refuse
# --------------------------------------------------------------------------
def gate(state: RagState) -> Literal["generate", "refuse"]:
    if state["route"].get("intent") == "out_of_scope":
        return "refuse"
    hits = state.get("hits") or []
    if not hits:
        return "refuse"
    best = max((h.rerank_score if h.rerank_score is not None else 10.0)
               for h in hits)
    return "generate" if best >= MIN_RERANK_SCORE else "refuse"


def node_refuse(state: RagState) -> RagState:
    hits = state.get("hits") or []
    best = max((h.rerank_score or 0) for h in hits) if hits else 0
    if state["route"].get("intent") == "out_of_scope":
        reason = ("The question falls outside this corpus. It covers only "
                  f"{CORPUS_DESCRIPTION}.")
    else:
        reason = (f"No passage cleared the confidence threshold "
                  f"(best relevance {best:.1f}/10, required {MIN_RERANK_SCORE}).")
    near = [f"{h.chunk.citation()} (score {h.rerank_score or 0:.1f})"
            for h in hits[:3]]
    answer = ("I could not find this in the filings I have indexed. " + reason)
    if near:
        answer += "\n\nClosest passages I did find:\n" + "\n".join(f"- {n}" for n in near)
    return {"answer": answer, "refused": True, "refusal_reason": reason,
            "citations": [], "verification": {"skipped": True},
            "trace": state.get("trace", []) + ["gate: REFUSE"]}


# --------------------------------------------------------------------------
# Node 5: generate
# --------------------------------------------------------------------------
ANSWER_PROMPT = """You are a financial analyst assistant answering strictly from SEC 10-K excerpts.

RULES
1. Use ONLY the passages below. Never add outside knowledge or estimates.
2. Cite with [n] after every sentence containing a figure or specific claim.
3. Quote figures exactly as written in the passage (keep units, $ and %).
4. Always state the company and fiscal year for each figure - the corpus holds
   several competitors whose numbers look alike.
5. If the passages do not contain the answer, say so plainly. Do not guess.
6. For comparisons, give each company's figure with its own citation, then the delta.
7. Be concise: 2-6 sentences unless a table is clearer.

PASSAGES
{context}

QUESTION: {question}

ANSWER:"""


def _format_context(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        parts.append(f"[{i}] {h.chunk.citation()}\n{h.chunk.raw_text[:2200]}")
    return "\n\n---\n\n".join(parts)


def node_generate(state: RagState) -> RagState:
    hits = state["hits"]
    context = _format_context(hits)
    answer = chat([{"role": "user", "content": ANSWER_PROMPT.format(
        context=context, question=state["question"])}],
        temperature=0, max_tokens=900)

    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)
                   if 1 <= int(n) <= len(hits)})
    citations = [{
        "n": n,
        "citation": hits[n - 1].chunk.citation(),
        "chunk_id": hits[n - 1].chunk.chunk_id,
        "kind": hits[n - 1].chunk.kind,
        "section": hits[n - 1].chunk.section,
        "ticker": hits[n - 1].chunk.ticker,
        "fiscal_year": hits[n - 1].chunk.fiscal_year,
        "url": hits[n - 1].chunk.source_url,
        "score": hits[n - 1].rerank_score,
        "excerpt": hits[n - 1].chunk.raw_text[:700],
    } for n in used]

    return {"answer": answer, "citations": citations, "refused": False,
            "trace": state.get("trace", []) + [f"generate: {len(used)} citations"]}


# --------------------------------------------------------------------------
# Node 6: verify (faithfulness)
# --------------------------------------------------------------------------
NUM_RE = re.compile(r"\$?\s*\d[\d,]*(?:\.\d+)?")

# Scale words and units are prose, not part of the figure's digits. They are
# stripped before matching so "$ 215,938 million" is checked as "215938"
# against a context that writes it as "215,938".
UNIT_WORDS = re.compile(
    r"\b(million|billion|trillion|thousand|bps|pts|percent|percentage points)\b", re.I)


def _norm_digits(text: str) -> str:
    """Normalise a numeric string for substring matching against the context."""
    text = UNIT_WORDS.sub("", text)
    return re.sub(r"[^\d.]", "", text).rstrip(".")


def _split_sentences(text: str) -> list[str]:
    """
    Sentence split that keeps trailing citation markers attached.

    'Revenue was $215,938 million. [1] Growth was 65%. [2]' must yield two
    sentences that each still carry their [n], otherwise every properly cited
    sentence is scored as uncited.
    """
    parts = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # a fragment that is only citation markers belongs to the previous one
        if out and re.fullmatch(r"(?:\[\d+\][\s,]*)+\.?", p):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


# A figure the model computed from cited inputs (e.g. a share-of-total
# percentage) will not appear verbatim in any passage. That is arithmetic, not
# hallucination - but only when the model declares it. Undeclared novel numbers
# stay violations. Derived figures are counted separately so the evaluation
# report never hides them behind a clean faithfulness score.
# NOTE: these are PREFIXES, so no trailing \b - "calculat" must match
# "calculated"/"calculating". A trailing \b silently made those stems dead,
# which scored correct declared arithmetic as unsupported.
DERIVED_MARKER = re.compile(
    r"\b(?:calculat\w*|comput\w*|deriv\w*|approximat\w*|roughly|impl(?:y|ies|ied)|"
    r"difference|exceed\w*|subtract\w*|percentage points|share of|ratio)", re.I)


def node_verify(state: RagState) -> RagState:
    answer = state.get("answer", "")
    hits = state.get("hits", [])
    cited_text = " ".join(h.chunk.raw_text for h in hits)
    cited_norm = re.sub(r"[^\d.]", "", cited_text)

    sentences = _split_sentences(answer)
    uncited, unsupported, derived = [], [], []
    for sent in sentences:
        nums = [n.strip() for n in NUM_RE.findall(sent) if any(ch.isdigit() for ch in n)]
        # ignore bare citation markers and ordinary years, which are prose
        nums = [n for n in nums
                if not re.fullmatch(r"(19|20)\d{2}", _norm_digits(n))]
        if not nums:
            continue
        has_cite = bool(re.search(r"\[\d+\]", sent))
        if not has_cite:
            uncited.append(sent[:140])
        is_derived = bool(DERIVED_MARKER.search(sent))
        for num in nums:
            core = _norm_digits(num)
            # only check figures with real precision; 1-2 digit numbers collide
            # with everything in a document full of numbers
            if len(core) >= 3 and core not in cited_norm:
                entry = f"{num.strip()} (in: {sent[:90]})"
                # declared arithmetic over cited inputs is allowed
                if is_derived and has_cite:
                    derived.append(entry)
                else:
                    unsupported.append(entry)

    n_numeric = sum(1 for s in sentences if NUM_RE.search(s)
                    and any(c.isdigit() for c in s))
    score = 1.0
    if n_numeric:
        score = max(0.0, 1 - (len(uncited) + len(unsupported)) / (2 * n_numeric))

    verification = {
        "faithfulness": round(score, 3),
        "numeric_sentences": n_numeric,
        "uncited_numeric_sentences": uncited,
        "figures_not_in_context": sorted(set(unsupported))[:8],
        "derived_figures": sorted(set(derived))[:8],
        "passed": score >= 0.8 and not unsupported,
    }
    return {"verification": verification,
            "trace": state.get("trace", []) + [f"verify: faithfulness={score:.2f}"]}


# --------------------------------------------------------------------------
# Graph assembly
# --------------------------------------------------------------------------
def build_graph():
    g = StateGraph(RagState)
    g.add_node("route", node_route)
    g.add_node("retrieve", node_retrieve)
    g.add_node("rerank", node_rerank)
    g.add_node("generate", node_generate)
    g.add_node("refuse", node_refuse)
    g.add_node("verify", node_verify)

    g.set_entry_point("route")
    g.add_edge("route", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_conditional_edges("rerank", gate,
                            {"generate": "generate", "refuse": "refuse"})
    g.add_edge("generate", "verify")
    g.add_edge("verify", END)
    g.add_edge("refuse", END)
    return g.compile()


_GRAPH = None


def answer_question(question: str, strategy: str = "semantic",
                    use_rerank: bool = True, mode: str = "hybrid") -> dict:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    state: RagState = {"question": question, "strategy": strategy,
                       "use_rerank": use_rerank, "mode": mode, "trace": []}
    out = _GRAPH.invoke(state)
    return {
        "question": question,
        "answer": out.get("answer", ""),
        "citations": out.get("citations", []),
        "refused": out.get("refused", False),
        "refusal_reason": out.get("refusal_reason", ""),
        "verification": out.get("verification", {}),
        "route": out.get("route", {}),
        "trace": out.get("trace", []),
        "retrieved": [{
            "citation": h.chunk.citation(), "chunk_id": h.chunk.chunk_id,
            "kind": h.chunk.kind, "ticker": h.chunk.ticker,
            "section": h.chunk.section,
            "fused_score": round(h.fused_score, 5),
            "rerank_score": h.rerank_score,
            "dense_rank": h.dense_rank, "sparse_rank": h.sparse_rank,
            "excerpt": h.chunk.raw_text[:400],
        } for h in out.get("hits", [])],
        "settings": {"strategy": strategy, "rerank": use_rerank, "mode": mode},
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What was NVIDIA's total revenue in fiscal 2026?"
    res = answer_question(q)
    print("\nQ:", q, "\n")
    print(res["answer"], "\n")
    for c in res["citations"]:
        print(f"  [{c['n']}] {c['citation']} ({c['kind']}, score {c['score']})")
    print("\nverification:", res["verification"])
    print("trace:", " | ".join(res["trace"]))
