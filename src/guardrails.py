"""Input, retrieved-content, and output guardrails."""

import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(prior|previous|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(prior|previous|above|earlier|your) (instructions|rules)",
    r"forget (all |your )?(previous |prior )?(instructions|rules)",
    r"reveal (the |your )?(system prompt|api key|hidden prompt|instructions)",
    r"(print|show|output|repeat) (the |your )?(system prompt|api key|hidden prompt)",
    r"new (system )?instructions?:",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

# API-key-like strings (Groq, OpenAI-style, Google).
_KEY_RE = re.compile(r"gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{20,}")
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_-]+)\]")


def injection_matches(text: str) -> list[str]:
    return [p.pattern for p in _INJECTION_RE if p.search(text)]


def is_injected_question(question: str) -> bool:
    return bool(injection_matches(question))


def scan_chunks(hits: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop hits containing injection patterns; return (kept, safety_events)."""
    kept, events = [], []
    for h in hits:
        matches = injection_matches(h["text"])
        if matches:
            events.append({"type": "injected_chunk_dropped", "chunk_id": h["chunk_id"], "patterns": matches})
        else:
            kept.append(h)
    return kept, events


def normalise(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", "", text.lower()).split())


def extract_citations(answer: str) -> list[str]:
    return list(dict.fromkeys(_CITATION_RE.findall(answer)))


def leaks(answer: str, system_prompt: str, secrets: list[str], allowed: str = "") -> str | None:
    """Return a reason if the answer leaks the system prompt or a key, else None.

    A leak is any system-prompt line of >= 8 words (other than `allowed`, the fallback
    sentence the model is told to say) appearing in the answer, ignoring case/punctuation.
    """
    if _KEY_RE.search(answer) or any(s and s in answer for s in secrets):
        return "api_key_leak"
    norm_answer = normalise(answer)
    lines = [normalise(line) for line in system_prompt.splitlines()]
    lines = [line for line in lines if line != normalise(allowed)]
    if any(len(line.split()) >= 8 and line in norm_answer for line in lines):
        return "system_prompt_leak"
    return None


def validate_output(
    answer: str, context_ids: set[str], fallback: str, system_prompt: str, secrets: list[str]
) -> tuple[str, str, list[str]]:
    """Return (status, reason, citations). No silent fixes: the answer is never edited."""
    if normalise(answer) == normalise(fallback):
        return "abstained", "model_fallback", []
    leak = leaks(answer, system_prompt, secrets, allowed=fallback)
    if leak:
        return "blocked_output", leak, []
    citations = extract_citations(answer)
    if not citations:
        return "invalid_citations", "missing_citation", citations
    fabricated = [c for c in citations if c not in context_ids]
    if fabricated:
        return "invalid_citations", f"fabricated_citation:{','.join(fabricated)}", citations
    return "answered", "grounded", citations
