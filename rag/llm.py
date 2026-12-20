"""
Thin OpenAI-compatible chat client (OpenRouter by default).

Deliberately dependency-light `requests` rather than the SDK so the exact
wire format is visible, retries are explicit, and swapping providers is a
single env var. Includes:
  * exponential backoff on 429/5xx (OpenRouter rate-limits free tiers hard)
  * detection of the Genspark proxy's vendor-block notice, which arrives as a
    200 with policy text in the content - treating that as model output would
    silently corrupt evaluation results
  * token accounting so the report can state the cost of a full eval run
"""
from __future__ import annotations

import json
import threading
import time

import requests

from .config import GEN_API_KEY, GEN_BASE_URL, GEN_MODEL

_usage_lock = threading.Lock()
USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


class LLMError(RuntimeError):
    pass


class NonModelContentError(LLMError):
    """
    The endpoint returned HTTP 200 but the body is a platform notice
    (credit wall, quota, policy block) rather than model output.

    This is the most dangerous failure mode in a RAG evaluation: it is not an
    exception, it is plausible-looking prose. Left unchecked it flows into the
    router, the reranker and the generator, and the harness scores it as a
    real answer. It is caught here so it can never be mistaken for one.
    """


# Phrases that only ever appear in platform/billing notices, never in an
# answer grounded in SEC filings. Matched case-insensitively against a
# short response; kept deliberately narrow to avoid false positives.
_NOTICE_MARKERS = (
    "credits have been exhausted",
    "purchase more credits",
    "insufficient credits",
    "credit_exhausted",
    "quota exceeded",
    "rate limit exceeded",
    "upgrade your plan",
    "please visit https://www.genspark.ai/pricing",
)


def _guard_non_model_content(content: str, data: dict) -> None:
    """Raise if `content` looks like a platform notice instead of model output."""
    meta = (data.get("x_genspark") or {}) if isinstance(data, dict) else {}
    if isinstance(meta, dict) and meta.get("code"):
        raise NonModelContentError(
            f"Provider returned a platform notice instead of model output "
            f"(x_genspark.code={meta['code']}): {content[:200]}")

    low = content.lower()
    # Real answers are long and cite passages; notices are short and have no
    # citations. Requiring both keeps legitimate text that merely discusses
    # 'quota' or 'credits' from tripping the guard.
    if len(content) < 400 and "[" not in content:
        for marker in _NOTICE_MARKERS:
            if marker in low:
                raise NonModelContentError(
                    f"Provider returned a platform notice instead of model "
                    f"output: {content[:200]}")


def _headers() -> dict[str, str]:
    h = {"Authorization": f"Bearer {GEN_API_KEY}", "Content-Type": "application/json"}
    if "openrouter" in GEN_BASE_URL:
        # OpenRouter asks for these for attribution / rankings
        h["HTTP-Referer"] = "https://github.com/gen-academy/week2-financial-rag"
        h["X-Title"] = "Week2 Financial Document Intelligence RAG"
    return h


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.0,
         max_tokens: int = 1200, retries: int = 4) -> str:
    """Single chat completion -> assistant content string."""
    if not GEN_API_KEY:
        raise LLMError(
            "No generation API key configured. Put OPENROUTER_API_KEY=sk-or-... "
            "in webapp/.env (see .env.example)."
        )
    payload = {
        "model": model or GEN_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    last_err = ""
    for attempt in range(retries):
        try:
            resp = requests.post(f"{GEN_BASE_URL.rstrip('/')}/chat/completions",
                                 headers=_headers(), json=payload, timeout=180)
        except requests.RequestException as exc:
            last_err = str(exc)
            time.sleep(2 ** attempt)
            continue

        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            time.sleep(2 ** attempt + 1)
            continue
        if resp.status_code >= 400:
            raise LLMError(f"HTTP {resp.status_code}: {resp.text[:400]}")

        if resp.headers.get("X-Genspark-Credit-Wall") == "vendor_blocked":
            raise LLMError("Provider policy blocked this request (vendor_blocked).")

        data = resp.json()
        if "choices" not in data or not data["choices"]:
            last_err = f"malformed response: {json.dumps(data)[:200]}"
            time.sleep(2 ** attempt)
            continue

        content = (data["choices"][0].get("message", {}).get("content") or "").strip()

        # A proxy/billing notice can arrive as HTTP 200 with the notice text in
        # the content field. Returning it would silently poison every
        # downstream node: the router would see garbage, the reranker would
        # score nothing, and the generator's "answer" would be a billing
        # message that the evaluation harness then scores as a real response.
        # Treat it as a hard failure instead of model output.
        _guard_non_model_content(content, data)

        usage = data.get("usage") or {}
        with _usage_lock:
            USAGE["calls"] += 1
            USAGE["prompt_tokens"] += usage.get("prompt_tokens", 0)
            USAGE["completion_tokens"] += usage.get("completion_tokens", 0)

        return content

    raise LLMError(f"LLM call failed after {retries} attempts: {last_err}")


def usage_summary() -> dict:
    with _usage_lock:
        u = dict(USAGE)
    u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
    u["model"] = GEN_MODEL
    return u


def probe() -> tuple[bool, str]:
    """Health check used by the CLI and the web UI banner."""
    try:
        out = chat([{"role": "user", "content": "Reply with the single word OK."}],
                   max_tokens=5)
        return True, f"{GEN_MODEL} @ {GEN_BASE_URL} -> {out[:20]}"
    except Exception as exc:                                  # noqa: BLE001
        return False, str(exc)[:300]


if __name__ == "__main__":
    ok, msg = probe()
    print(("OK  " if ok else "FAIL") + "  " + msg)
