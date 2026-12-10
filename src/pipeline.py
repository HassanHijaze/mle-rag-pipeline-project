"""End-to-end answer(question): guardrails -> retrieval -> generation -> output checks.

Run: uv run python -m src.pipeline ask "your question"
"""

import json
import os
from dataclasses import asdict, dataclass, field

import click
from dotenv import load_dotenv

from src.config import RERANK_THRESHOLD
from src.generation import FALLBACK, SYSTEM_PROMPT, select_generator
from src.guardrails import is_injected_question, scan_chunks, validate_output
from src.retrieval import close, retrieve_evidence


@dataclass
class Result:
    question: str
    status: str  # answered | abstained | blocked_input | blocked_output | invalid_citations | generation_error
    reason: str
    answer: str | None
    citations: list[str] = field(default_factory=list)
    context: list[dict] = field(default_factory=list)  # chunk_id + rerank_score
    safety_events: list[dict] = field(default_factory=list)
    generation_mode: str | None = None
    retrieved: list[dict] = field(default_factory=list)  # all final reranked hits, even on abstain
    excluded: list[dict] = field(default_factory=list)  # safe final hits left out of the context


def select_context(safe_hits: list[dict]) -> tuple[list[dict], list[dict]]:
    """R accepts documents, not chunks: a document qualifies if any of its safe final hits
    has rerank >= R; then ALL its safe final hits go to the generator. Returns (context, excluded)."""
    accepted = {h["document_id"] for h in safe_hits if h["rerank_score"] >= RERANK_THRESHOLD}
    context = [h for h in safe_hits if h["document_id"] in accepted]
    excluded = [h for h in safe_hits if h["document_id"] not in accepted]
    return context, excluded


def _scores(hits: list[dict]) -> list[dict]:
    return [{"chunk_id": h["chunk_id"], "rerank_score": round(h["rerank_score"], 3)} for h in hits]


def answer(question: str, generator=None, retriever=retrieve_evidence) -> Result:
    if generator is None:
        load_dotenv()
        generator = select_generator()
    mode = generator.mode

    if is_injected_question(question):
        return Result(question, "blocked_input", "injection_pattern_in_question", None, generation_mode=mode)

    evidence = retriever(question)
    retrieved = _scores(evidence["hits"])
    if evidence["decision"] == "abstain":
        return Result(question, "abstained", evidence["reason"], None, generation_mode=mode, retrieved=retrieved)

    # Scan every final hit (before the score filter) so dropped chunks are always recorded.
    safe_hits, events = scan_chunks(evidence["hits"])
    context, excluded = select_context(safe_hits)
    context_info, excluded_info = _scores(context), _scores(excluded)
    if not context:
        return Result(question, "abstained", "no_safe_evidence", None, [], [], events, mode, retrieved,
                      excluded_info)

    try:
        text = generator.generate(question, context)
    except Exception as exc:  # live provider failure: report it, no fallback
        reason = f"{type(exc).__name__}: {exc}"
        return Result(question, "generation_error", reason, None, [], context_info, events, mode, retrieved,
                      excluded_info)

    secrets = [os.environ.get("GROQ_API_KEY", "")]
    status, reason, citations = validate_output(
        text, {h["document_id"] for h in context}, FALLBACK, SYSTEM_PROMPT, secrets
    )
    shown = None if status == "blocked_output" else text
    return Result(question, status, reason, shown, citations, context_info, events, mode, retrieved, excluded_info)


@click.group()
def cli():
    pass


@cli.command()
@click.argument("question")
def ask(question):
    """Answer QUESTION from the knowledge base and print the full result as JSON."""
    load_dotenv()
    generator = select_generator()  # fails fast on an unsupported provider
    try:
        click.echo(json.dumps(asdict(answer(question, generator)), indent=2, ensure_ascii=False))
    finally:
        close()


if __name__ == "__main__":
    cli()
