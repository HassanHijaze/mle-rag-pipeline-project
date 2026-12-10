"""Retrieval pipeline (cosine candidates -> cross-encoder rerank -> rule B decision).

Rules A and C are kept only as calibration evidence (scripts/compare_abstention_rules.py);
the pipeline, retrieve_evidence(), uses rule B with the settings frozen in src/config.py.
"""

import re
from functools import cache

from src.config import CANDIDATE_K, FINAL_K, RERANK_MODEL, RERANK_REVISION, RERANK_THRESHOLD
from src.indexing import load_embedder, open_client, search
from src.ingestion import load_chunks

STOPWORDS = set(
    """a an the and or but if of to in on at for from by with about as into over under
    is are was were be been being am do does did have has had can could should would will
    shall may might must i me my we our you your it its this that these those there here
    what which who whom whose where when why how any some all no not yes than then so
    because get""".split()
)


@cache
def _resources():
    return open_client(), load_embedder()


def close() -> None:
    """Release the local Qdrant storage lock held by the cached client."""
    if _resources.cache_info().currsize:
        _resources()[0].close()
        _resources.cache_clear()


def retrieve(question: str, k: int, client=None, embedder=None) -> list[dict]:
    """Return ranked hits: chunk_id, document_id, score, text (highest score first)."""
    if client is None or embedder is None:
        client, embedder = _resources()
    return [
        {key: hit[key] for key in ("chunk_id", "document_id", "score", "text")}
        for hit in search(question, k, client, embedder)
    ]


# --- Rule A: top-1 cosine score -------------------------------------------------------


def rule_top_score(hits: list[dict], threshold: float) -> tuple[str, str]:
    top = hits[0]["score"] if hits else 0.0
    if top >= threshold:
        return "answer", f"top-1 cosine {top:.3f} >= {threshold:.3f}"
    return "abstain", f"top-1 cosine {top:.3f} < {threshold:.3f}"


# --- Rule B: cross-encoder rerank -----------------------------------------------------


@cache
def load_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL, revision=RERANK_REVISION)


def rerank(question: str, hits: list[dict], reranker=None) -> list[dict]:
    """Return hits re-sorted by cross-encoder score (added as 'rerank_score')."""
    if not hits:
        return []
    reranker = reranker or load_reranker()
    scores = reranker.predict([(question, h["text"]) for h in hits])
    scored = [{**h, "rerank_score": float(s)} for h, s in zip(hits, scores)]
    return sorted(scored, key=lambda h: h["rerank_score"], reverse=True)


def rule_rerank(reranked: list[dict], threshold: float = RERANK_THRESHOLD) -> tuple[str, str]:
    best = reranked[0]["rerank_score"] if reranked else float("-inf")
    if best >= threshold:
        return "answer", "rerank_score_ok"
    return "abstain", "low_rerank_score"


def retrieve_evidence(question: str, client=None, embedder=None, reranker=None) -> dict:
    """Frozen pipeline: top CANDIDATE_K by cosine -> rerank -> keep FINAL_K -> rule B."""
    candidates = retrieve(question, CANDIDATE_K, client, embedder)
    hits = rerank(question, candidates, reranker)[:FINAL_K]
    decision, reason = rule_rerank(hits)
    return {"decision": decision, "reason": reason, "hits": hits}


# --- Rule C: cosine floor + lexical subject check -------------------------------------


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


@cache
def kb_vocabulary() -> frozenset[str]:
    return frozenset(w for c in load_chunks() for w in content_words(f"{c.title} {c.text}"))


def unknown_words(question: str, vocabulary: frozenset[str] | None = None) -> list[str]:
    vocabulary = vocabulary if vocabulary is not None else kb_vocabulary()
    return [w for w in content_words(question) if w not in vocabulary]


def rule_lexical(
    question: str, hits: list[dict], floor: float, vocabulary: frozenset[str] | None = None
) -> tuple[str, str]:
    missing = unknown_words(question, vocabulary)
    if missing:
        return "abstain", f"question words not in knowledge base: {missing}"
    return rule_top_score(hits, floor)
