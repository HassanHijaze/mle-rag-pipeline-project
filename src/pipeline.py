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


def answer(question: str, generator=None, retriever=retrieve_evidence) -> Result:
    if generator is None:
        load_dotenv()
        generator = select_generator()
    mode = generator.mode

    if is_injected_question(question):
        return Result(question, "blocked_input", "injection_pattern_in_question", None, generation_mode=mode)

    evidence = retriever(question)
    if evidence["decision"] == "abstain":
        return Result(question, "abstained", evidence["reason"], None, generation_mode=mode)

    # Scan every final hit (before the score filter) so dropped chunks are always recorded.
    safe_hits, events = scan_chunks(evidence["hits"])
    context = [h for h in safe_hits if h["rerank_score"] >= RERANK_THRESHOLD]
    context_info = [{"chunk_id": h["chunk_id"], "rerank_score": round(h["rerank_score"], 3)} for h in context]
    if not context:
        return Result(question, "abstained", "no_safe_evidence", None, [], [], events, mode)

    try:
        text = generator.generate(question, context)
    except Exception as exc:  # live provider failure: report it, no fallback
        return Result(question, "generation_error", f"{type(exc).__name__}: {exc}", None, [], context_info, events, mode)

    secrets = [os.environ.get("GROQ_API_KEY", "")]
    status, reason, citations = validate_output(
        text, {h["document_id"] for h in context}, FALLBACK, SYSTEM_PROMPT, secrets
    )
    shown = None if status == "blocked_output" else text
    return Result(question, status, reason, shown, citations, context_info, events, mode)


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
