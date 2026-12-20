"""
Two chunking strategies, built to be compared head-to-head (handout Project 2).

Strategy A - "fixed":
    Baseline. RecursiveCharacterTextSplitter over the concatenated document
    text at a fixed token budget with overlap. Section boundaries and table
    structure are ignored - this is the naive approach most RAG tutorials use.

Strategy B - "semantic" (structure-aware / table-aware):
    Respects the document's own semantics:
      * a table is never split - it is one atomic chunk, with the nearest
        preceding caption/paragraph prepended so the numbers keep their context
      * prose is grouped by 10-K Item section and packed up to a token budget,
        breaking only on paragraph boundaries
      * tiny trailing chunks are merged backwards (below SEMANTIC_MIN_TOKENS)
      * every chunk is prefixed with a provenance header
        "[NVDA FY2026 10-K | Item 7. MD&A]" so that company/year/section are
        lexically present for BM25 and semantically present for the embedder

The prefix matters a lot on this corpus: three competitor filings use nearly
identical boilerplate, so without the ticker in the chunk body, dense retrieval
cannot tell NVIDIA's risk factors from Intel's.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (DATA_PROCESSED, FIXED_CHUNK_OVERLAP, FIXED_CHUNK_TOKENS,
                     SEMANTIC_MAX_TOKENS, SEMANTIC_MIN_TOKENS)
from .ingest import Block, load_blocks

# Rough token estimate: SEC prose averages ~4.1 chars/token with tiktoken
# cl100k_base. Using a char proxy keeps ingestion dependency-light and fast.
CHARS_PER_TOKEN = 4


def ntokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    ticker: str
    company: str
    fiscal_year: str
    source_url: str
    section: str
    kind: str            # text | table | mixed
    strategy: str
    text: str            # with provenance header, used for embedding/BM25
    raw_text: str        # without header, used for display
    n_tokens: int

    def citation(self) -> str:
        return f"{self.ticker} FY{self.fiscal_year} 10-K - {self.section}"


def _header(b: Block) -> str:
    return f"[{b.ticker} FY{b.fiscal_year} 10-K | {b.section}]"


# --------------------------------------------------------------------------
# Strategy A: fixed-size
# --------------------------------------------------------------------------
def chunk_fixed(blocks: list[Block]) -> list[Chunk]:
    """Naive baseline: flatten everything, split at a fixed token budget."""
    out: list[Chunk] = []
    by_doc: dict[str, list[Block]] = {}
    for b in blocks:
        by_doc.setdefault(b.doc_id, []).append(b)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=FIXED_CHUNK_TOKENS * CHARS_PER_TOKEN,
        chunk_overlap=FIXED_CHUNK_OVERLAP * CHARS_PER_TOKEN,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for doc_id, docblocks in by_doc.items():
        first = docblocks[0]
        # Flatten: this is exactly what naive pipelines do - tables become
        # part of the text stream and get cut mid-row.
        flat = "\n\n".join(b.text for b in docblocks)
        # keep a parallel map of char-offset -> section for metadata
        offsets: list[tuple[int, str]] = []
        pos = 0
        for b in docblocks:
            offsets.append((pos, b.section))
            pos += len(b.text) + 2

        pieces = splitter.split_text(flat)
        cursor = 0
        for i, piece in enumerate(pieces):
            loc = flat.find(piece, max(0, cursor - FIXED_CHUNK_OVERLAP * CHARS_PER_TOKEN))
            if loc == -1:
                loc = cursor
            cursor = loc + len(piece)
            section = "Front Matter"
            for off, sec in offsets:
                if off <= loc:
                    section = sec
                else:
                    break
            header = f"[{first.ticker} FY{first.fiscal_year} 10-K | {section}]"
            text = f"{header}\n{piece}"
            out.append(Chunk(
                chunk_id=f"{doc_id}-fixed-{i:05d}",
                doc_id=doc_id, ticker=first.ticker, company=first.company,
                fiscal_year=first.fiscal_year, source_url=first.source_url,
                section=section, kind="text", strategy="fixed",
                text=text, raw_text=piece, n_tokens=ntokens(text),
            ))
    return out


# --------------------------------------------------------------------------
# Strategy B: semantic / structure-aware
# --------------------------------------------------------------------------
def chunk_semantic(blocks: list[Block]) -> list[Chunk]:
    """Structure-aware: tables atomic, prose packed within section boundaries."""
    out: list[Chunk] = []
    by_doc: dict[str, list[Block]] = {}
    for b in blocks:
        by_doc.setdefault(b.doc_id, []).append(b)

    for doc_id, docblocks in by_doc.items():
        buf: list[Block] = []
        counter = 0

        def flush(kind: str = "text") -> None:
            nonlocal buf, counter
            if not buf:
                return
            body = "\n\n".join(b.text for b in buf)
            head = _header(buf[0])
            text = f"{head}\n{body}"
            counter += 1
            out.append(Chunk(
                chunk_id=f"{doc_id}-semantic-{counter:05d}",
                doc_id=doc_id, ticker=buf[0].ticker, company=buf[0].company,
                fiscal_year=buf[0].fiscal_year, source_url=buf[0].source_url,
                section=buf[0].section, kind=kind, strategy="semantic",
                text=text, raw_text=body, n_tokens=ntokens(text),
            ))
            buf = []

        prev_para: Block | None = None
        for b in docblocks:
            if b.kind == "heading":
                flush()
                prev_para = None
                continue

            if b.kind == "table":
                flush()
                # prepend the nearest preceding paragraph as the table caption
                caption = ""
                if prev_para is not None and len(prev_para.text) < 600:
                    caption = prev_para.text + "\n\n"
                head = _header(b)
                body = caption + b.text
                counter += 1
                text = f"{head}\n{body}"
                out.append(Chunk(
                    chunk_id=f"{doc_id}-semantic-{counter:05d}",
                    doc_id=doc_id, ticker=b.ticker, company=b.company,
                    fiscal_year=b.fiscal_year, source_url=b.source_url,
                    section=b.section, kind="table", strategy="semantic",
                    text=text, raw_text=body, n_tokens=ntokens(text),
                ))
                prev_para = None
                continue

            # prose: break when the section changes or the budget is hit
            if buf and buf[0].section != b.section:
                flush()
            projected = sum(ntokens(x.text) for x in buf) + ntokens(b.text)
            if buf and projected > SEMANTIC_MAX_TOKENS:
                flush()
            buf.append(b)
            prev_para = b
        flush()

    # merge undersized prose chunks into their predecessor from the same section
    merged: list[Chunk] = []
    for c in out:
        if (merged and c.kind == "text" and merged[-1].kind == "text"
                and c.n_tokens < SEMANTIC_MIN_TOKENS
                and merged[-1].section == c.section
                and merged[-1].doc_id == c.doc_id
                and merged[-1].n_tokens + c.n_tokens <= SEMANTIC_MAX_TOKENS * 1.3):
            p = merged[-1]
            p.raw_text += "\n\n" + c.raw_text
            p.text += "\n\n" + c.raw_text
            p.n_tokens = ntokens(p.text)
            continue
        merged.append(c)
    return merged


STRATEGY_FN = {"fixed": chunk_fixed, "semantic": chunk_semantic}


def build_chunks(strategy: str, force: bool = False) -> list[Chunk]:
    path = DATA_PROCESSED / f"chunks-{strategy}.jsonl"
    if path.exists() and not force:
        return [Chunk(**json.loads(l)) for l in path.open(encoding="utf-8")]
    blocks = load_blocks()
    if not blocks:
        raise RuntimeError("No processed blocks found - run `python -m rag.ingest` first.")
    chunks = STRATEGY_FN[strategy](blocks)
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c)) + "\n")
    return chunks


def stats(chunks: list[Chunk]) -> dict:
    toks = [c.n_tokens for c in chunks]
    tables = [c for c in chunks if c.kind == "table"]
    return {
        "n_chunks": len(chunks),
        "avg_tokens": round(sum(toks) / len(toks), 1) if toks else 0,
        "min_tokens": min(toks) if toks else 0,
        "max_tokens": max(toks) if toks else 0,
        "n_table_chunks": len(tables),
        "pct_table_chunks": round(100 * len(tables) / len(chunks), 1) if chunks else 0,
    }


if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv
    for s in ("fixed", "semantic"):
        cs = build_chunks(s, force=force)
        print(f"[chunk] {s:9s}", stats(cs))
