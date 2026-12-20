"""
Ingestion + cleaning for SEC 10-K filings (EDGAR HTML -> clean structured text).

Why this is not just `BeautifulSoup.get_text()`:
  * 10-K HTML is ~10-20 MB of inline-styled spans with no semantic markup.
  * The numbers that matter live in <table> elements. Flattening them to text
    destroys the row/column association ("Revenue  130,497  60,922" becomes
    meaningless), so tables are linearised into pipe-delimited Markdown with
    the header row repeated, which both BM25 and embeddings can handle.
  * Page furniture (page numbers, "Table of Contents", XBRL hidden blocks)
    is boilerplate that pollutes retrieval, so it is dropped.
  * Item boundaries ("Item 7. Management's Discussion...") are recovered and
    attached to every chunk as metadata, which later powers citations.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

from .config import CORPUS, DATA_PROCESSED, DATA_RAW, SEC_USER_AGENT, FilingSpec

# --------------------------------------------------------------------------
# 10-K item headings we care about. Used to tag each block with its section.
# --------------------------------------------------------------------------
ITEM_PATTERNS = [
    (r"item\s*1a\b", "Item 1A. Risk Factors"),
    (r"item\s*1b\b", "Item 1B. Unresolved Staff Comments"),
    (r"item\s*1c\b", "Item 1C. Cybersecurity"),
    (r"item\s*1\b", "Item 1. Business"),
    (r"item\s*2\b", "Item 2. Properties"),
    (r"item\s*3\b", "Item 3. Legal Proceedings"),
    (r"item\s*4\b", "Item 4. Mine Safety Disclosures"),
    (r"item\s*5\b", "Item 5. Market for Registrant's Common Equity"),
    (r"item\s*6\b", "Item 6. Selected Financial Data"),
    (r"item\s*7a\b", "Item 7A. Quantitative and Qualitative Disclosures About Market Risk"),
    (r"item\s*7\b", "Item 7. Management's Discussion and Analysis"),
    (r"item\s*8\b", "Item 8. Financial Statements and Supplementary Data"),
    (r"item\s*9a\b", "Item 9A. Controls and Procedures"),
    (r"item\s*9\b", "Item 9. Changes in and Disagreements with Accountants"),
    (r"item\s*10\b", "Item 10. Directors and Executive Officers"),
    (r"item\s*11\b", "Item 11. Executive Compensation"),
    (r"item\s*12\b", "Item 12. Security Ownership"),
    (r"item\s*13\b", "Item 13. Certain Relationships and Related Transactions"),
    (r"item\s*14\b", "Item 14. Principal Accountant Fees and Services"),
    (r"item\s*15\b", "Item 15. Exhibits and Financial Statement Schedules"),
]

BOILERPLATE = re.compile(
    r"^(table of contents|index|\d{1,3}|page \d+|"
    r"form 10-k|part [ivx]+|see accompanying notes.*)$",
    re.I,
)

WS = re.compile(r"[\u00a0\u2007\u202f\s]+")


def _norm(text: str) -> str:
    """Collapse whitespace, decode stray entities, normalise dashes/quotes."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    text = text.replace("\u00a0", " ")
    return WS.sub(" ", text).strip()


@dataclass
class Block:
    """One cleaned unit of a filing: a paragraph, a heading, or a table."""
    doc_id: str
    ticker: str
    company: str
    fiscal_year: str
    source_url: str
    block_index: int
    kind: str          # "text" | "table" | "heading"
    section: str       # recovered Item heading
    text: str


def download_filing(spec: FilingSpec, force: bool = False) -> str:
    """Fetch the primary 10-K HTML document from EDGAR (cached on disk)."""
    dest = DATA_RAW / f"{spec.doc_id}.htm"
    if dest.exists() and not force:
        return dest.read_text(encoding="utf-8", errors="ignore")
    headers = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
    resp = requests.get(spec.url, headers=headers, timeout=120)
    resp.raise_for_status()
    dest.write_text(resp.text, encoding="utf-8")
    time.sleep(0.5)  # EDGAR fair-access rate limit
    return resp.text


def _table_to_markdown(table: Tag, max_rows: int = 60) -> str:
    """
    Linearise an HTML table into pipe-delimited rows.

    SEC tables scatter '$', numbers and ')' across separate <td> cells for
    alignment, so empty/symbol-only cells are merged into their neighbour to
    rebuild readable values like "$ 130,497".
    """
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = []
        for td in tr.find_all(["td", "th"]):
            cells.append(_norm(td.get_text(" ", strip=True)))
        # merge symbol-only cells into the following cell
        merged: list[str] = []
        carry = ""
        for c in cells:
            if c in {"$", "(", "%", ""} and c != "":
                carry = (carry + " " + c).strip()
                continue
            if c == "":
                continue
            merged.append((carry + " " + c).strip() if carry else c)
            carry = ""
        if merged:
            rows.append(merged)
        if len(rows) >= max_rows:
            break

    if not rows:
        return ""
    width = max(len(r) for r in rows)
    if width < 2:                       # single-column "table" = layout artifact
        return " ".join(r[0] for r in rows if r)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header, *body = rows
    out = [" | ".join(header), " | ".join(["---"] * width)]
    out += [" | ".join(r) for r in body]
    return "\n".join(out)


def _match_section(text: str) -> str | None:
    low = text.lower().strip()
    if len(low) > 120 or not low.startswith("item"):
        return None
    for pattern, label in ITEM_PATTERNS:
        if re.match(pattern, low):
            return label
    return None


def parse_filing(spec: FilingSpec, html: str) -> list[Block]:
    """HTML -> ordered list of cleaned Blocks with section metadata."""
    soup = BeautifulSoup(html, "lxml")

    # strip non-content nodes entirely
    for tag in soup(["script", "style", "ix:header", "ix:references",
                     "ix:resources", "ix:hidden"]):
        tag.decompose()

    body = soup.body or soup
    blocks: list[Block] = []
    section = "Front Matter"
    idx = 0
    seen_tables: set[int] = set()

    # Walk top-level content in document order. Tables are emitted whole;
    # everything else is emitted paragraph-by-paragraph.
    for el in body.find_all(["p", "div", "table", "span", "li"], recursive=True):
        if isinstance(el, NavigableString):
            continue
        if el.name == "table":
            if id(el) in seen_tables:
                continue
            # skip nested tables already captured by a parent
            if el.find_parent("table") is not None:
                continue
            seen_tables.add(id(el))
            md = _table_to_markdown(el)
            if len(md) > 80 and re.search(r"\d", md):
                idx += 1
                blocks.append(Block(spec.doc_id, spec.ticker, spec.company,
                                    spec.fiscal_year, spec.url, idx,
                                    "table", section, md))
            continue

        # only emit leaf-ish nodes to avoid duplicating nested text
        if el.find(["p", "div", "table", "li"]) is not None:
            continue
        if el.find_parent("table") is not None:
            continue

        text = _norm(el.get_text(" ", strip=True))
        if not text or BOILERPLATE.match(text):
            continue

        label = _match_section(text)
        if label:
            section = label
            idx += 1
            blocks.append(Block(spec.doc_id, spec.ticker, spec.company,
                                spec.fiscal_year, spec.url, idx,
                                "heading", section, text))
            continue

        if len(text) < 40:   # drop orphan fragments / stray labels
            continue
        idx += 1
        blocks.append(Block(spec.doc_id, spec.ticker, spec.company,
                            spec.fiscal_year, spec.url, idx,
                            "text", section, text))

    # de-duplicate consecutive identical blocks (headers/footers repeat per page)
    deduped: list[Block] = []
    last = None
    for b in blocks:
        if last is not None and b.text == last:
            continue
        deduped.append(b)
        last = b.text
    return deduped


def ingest_all(force: bool = False) -> dict[str, int]:
    """Download + clean every filing in the corpus; write JSONL per document."""
    stats: dict[str, int] = {}
    for spec in CORPUS:
        out = DATA_PROCESSED / f"{spec.doc_id}.jsonl"
        if out.exists() and not force:
            stats[spec.doc_id] = sum(1 for _ in out.open())
            print(f"[ingest] {spec.doc_id}: cached ({stats[spec.doc_id]} blocks)")
            continue
        print(f"[ingest] {spec.doc_id}: downloading {spec.url}")
        html = download_filing(spec, force=force)
        blocks = parse_filing(spec, html)
        with out.open("w", encoding="utf-8") as fh:
            for b in blocks:
                fh.write(json.dumps(asdict(b)) + "\n")
        n_tab = sum(1 for b in blocks if b.kind == "table")
        stats[spec.doc_id] = len(blocks)
        print(f"[ingest] {spec.doc_id}: {len(blocks)} blocks ({n_tab} tables)")
    return stats


def load_blocks(doc_id: str | None = None) -> list[Block]:
    out: list[Block] = []
    for spec in CORPUS:
        if doc_id and spec.doc_id != doc_id:
            continue
        path = DATA_PROCESSED / f"{spec.doc_id}.jsonl"
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            out.append(Block(**json.loads(line)))
    return out


if __name__ == "__main__":
    import sys
    ingest_all(force="--force" in sys.argv)
