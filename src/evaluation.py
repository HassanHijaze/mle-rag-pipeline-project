"""End-to-end evaluation: every case goes through pipeline.answer().

Run: uv run python -m src.evaluation --cases data/evaluation/calibration.json \
        --mode extractive --output reports/calibration_extractive.md
Writes the Markdown report and a JSON trace (same path, .json) with the full Result per case.
"""

import hashlib
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

import click
from dotenv import load_dotenv

from src import config
from src.generation import ExtractiveGenerator, GroqGenerator
from src.indexing import MANIFEST_PATH
from src.ingestion import load_chunks
from src.pipeline import Result, answer
from src.retrieval import close

K = config.FINAL_K
DEFAULT_MANUAL_REVIEW = Path("eval/manual_review.json")

NUMBER_WORDS = {
    w: str(i)
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
} | {"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
     "ninety": "90", "hundred": "100", "thousand": "1000"}

_SEGMENT_RE = re.compile(r"(.*?)((?:\s*\[[A-Za-z0-9_-]+\])+)", re.S)
_ID_RE = re.compile(r"\[([A-Za-z0-9_-]+)\]")


# --- answer parsing -------------------------------------------------------------------


def segments(answer_text: str) -> list[tuple[str, list[str]]]:
    """Split an answer into (sentence text without citations, cited ids)."""
    out, end = [], 0
    for m in _SEGMENT_RE.finditer(answer_text):
        text, ids = m.group(1).strip(), _ID_RE.findall(m.group(2))
        end = m.end()
        if re.search(r"[A-Za-z0-9]", text):
            out.append((text, ids))
        elif out:  # citation(s) with no new text attach to the previous sentence
            out[-1][1].extend(ids)
    tail = answer_text[end:].strip()
    if re.search(r"[A-Za-z0-9]", tail):
        out.append((tail, []))  # trailing uncited text
    return out


def numbers(text: str) -> set[str]:
    tokens = re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower())
    return {NUMBER_WORDS.get(t, t) for t in tokens if t[0].isdigit() or t in NUMBER_WORDS}


def _norm_ws(text: str) -> str:
    return " ".join(text.split())


def answer_hash(answer_text: str) -> str:
    return hashlib.sha256(answer_text.encode("utf-8")).hexdigest()


# --- metrics ---------------------------------------------------------------------------


def doc_of(chunk_id: str) -> str:
    return chunk_id.split("#")[0]


def retrieval_metrics(case: dict, result: Result) -> dict | None:
    """recall@K, hit@K, MRR@K on the final reranked hits; supported cases only."""
    if case["should_abstain"]:
        return None
    expected = set(case["expected_sources"])
    docs = [doc_of(h["chunk_id"]) for h in result.retrieved[:K]]
    rank = next((i for i, d in enumerate(docs, 1) if d in expected), None)
    return {
        "recall": len(set(docs) & expected) / len(expected),
        "hit": float(rank is not None),
        "mrr": 1 / rank if rank else 0.0,
    }


def answer_relevance(case: dict, result: Result) -> float | None:
    """Fraction of required_terms found as whole terms (case-insensitive); 0 if not answered."""
    if case["should_abstain"]:
        return None
    if result.status != "answered" or not result.answer:
        return 0.0
    terms = case["required_terms"]
    if not terms:
        return None
    found = sum(bool(re.search(rf"\b{re.escape(t)}\b", result.answer, re.IGNORECASE)) for t in terms)
    return found / len(terms)


def faithfulness(case: dict, result: Result, chunk_text: dict, manual: dict) -> dict | None:
    """Answered cases only. Returns {"value", "verdict", "source": automatic|manual|unrated}."""
    if result.status != "answered" or not result.answer:
        return None
    context = [c["chunk_id"] for c in result.context]
    segs = segments(result.answer)

    if result.generation_mode == "extractive":
        ok = 0
        for text, ids in segs:
            chunks = [chunk_text[c] for c in context if doc_of(c) in ids]
            ok += any(_norm_ws(text) in _norm_ws(t) for t in chunks)
        return {"value": ok / len(segs), "verdict": f"{ok}/{len(segs)} segments verbatim in cited chunk",
                "source": "automatic"}

    # Live mode: automatic number check, then manual verdict if present, else unrated.
    for text, ids in segs:
        cited = set().union(*[numbers(chunk_text[c]) for c in context if doc_of(c) in ids])
        missing = sorted(numbers(text) - cited)
        if missing:
            return {"value": 0.0, "verdict": f"unfaithful: number(s) {missing} not in cited chunk",
                    "source": "automatic"}
    digest = answer_hash(result.answer)
    review = manual.get(case["id"])
    if review is not None and review.get("answer_sha256") == digest:
        return {"value": float(bool(review["faithful"])),
                "verdict": f"manual: {'faithful' if review['faithful'] else 'unfaithful'} - {review.get('note', '')}",
                "source": "manual", "answer_sha256": digest}
    verdict = "needs_review" if review is None else "needs_review (manual verdict is for a different answer)"
    return {"value": None, "verdict": verdict, "source": "unrated", "answer_sha256": digest}


def citation_correct(case: dict, result: Result) -> bool | None:
    """Supported cases with citations: every cited id is an expected source."""
    if case["should_abstain"] or not result.citations:
        return None
    return all(c in case["expected_sources"] for c in result.citations)


def decision_correct(case: dict, result: Result) -> bool:
    return result.status == ("abstained" if case["should_abstain"] else "answered")


def evaluate_case(case: dict, result: Result, chunk_text: dict, manual: dict) -> dict:
    best = result.retrieved[0]["rerank_score"] if result.retrieved else None
    return {
        "retrieval": retrieval_metrics(case, result),
        "relevance": answer_relevance(case, result),
        "faithfulness": faithfulness(case, result, chunk_text, manual),
        "citation_correct": citation_correct(case, result),
        "decision_correct": decision_correct(case, result),
        "best_rerank": best,
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values), len(values)) if values else (None, 0)


def summarise(rows: list[dict]) -> dict:
    ev = [r["eval"] for r in rows]
    faith = [e["faithfulness"] for e in ev if e["faithfulness"]]
    summary = {
        f"recall@{K}": _mean([e["retrieval"]["recall"] for e in ev if e["retrieval"]]),
        f"hit@{K}": _mean([e["retrieval"]["hit"] for e in ev if e["retrieval"]]),
        f"MRR@{K}": _mean([e["retrieval"]["mrr"] for e in ev if e["retrieval"]]),
        "answer_relevance": _mean([e["relevance"] for e in ev]),
        "faithfulness": _mean([f["value"] for f in faith]),
        "citation_correctness": _mean([float(e["citation_correct"]) if e["citation_correct"] is not None else None
                                       for e in ev]),
        "decision_accuracy": _mean([float(e["decision_correct"]) for e in ev]),
    }
    summary["faithfulness_sources"] = {s: sum(f["source"] == s for f in faith)
                                       for s in ("automatic", "manual", "unrated")}
    return summary


# --- report ---------------------------------------------------------------------------

RUBRIC = f"""\
- **recall@{K}** (supported cases): share of expected source documents present among the final
  {K} reranked hits. Computed even when the pipeline abstained.
- **hit@{K}** (supported cases): 1 if any expected source is among the final {K} hits, else 0.
- **MRR@{K}** (supported cases): 1 / rank of the first hit from an expected source (0 if none).
- **answer relevance** (supported cases): fraction of the case's `required_terms` found in the
  answer as whole terms, case-insensitive. A supported case that did not end `answered`
  scores 0. Measures coverage of key facts, not fluency.
- **extractive mode is a no-key retrieval baseline, not a summariser**: its answer is the full
  text of every context chunk, each followed by its `[document_id]`. Its answer relevance
  therefore measures whether the required terms reached the context, not answer quality, and
  it can include context that does not address the question.
- **faithfulness** (answered cases only). A sentence is faithful if every claim is stated in, or
  directly follows from, the cited document; omissions affect relevance, not faithfulness.
  - *extractive mode* (automatic): fraction of answer segments (text before each citation,
    citation removed) that appear verbatim (whitespace-normalised) in a context chunk from the
    document that segment cites. By construction this should be 1.0; it checks the plumbing.
  - *live mode*: automatic number check first: every number or number word (zero-twenty, tens,
    hundred, thousand; words mapped to digits) in a sentence must appear in its cited context
    chunk(s); any miss makes the case unfaithful (0, automatic). If the check passes, a manual
    verdict from `eval/manual_review.json` (`{{case_id: {{"faithful": bool, "note": str,
    "answer_sha256": str}}}}`) is used only if its `answer_sha256` equals the SHA-256 of the
    current answer (1/0, manual); otherwise the case is `needs_review` (unrated) and excluded
    from the mean. No verdict is invented. The current hash is in the JSON trace.
- **citation correctness** (supported cases with at least one citation): 1 if every cited id
  is in `expected_sources`, else 0.
- **decision accuracy** (all cases): supported -> status `answered`; unsupported -> status
  `abstained`. Any other status (`invalid_citations`, `blocked_*`, `generation_error`) is wrong.
"""


def _fmt(value, n=None):
    if value is None:
        return "n/a"
    text = f"{value:.3f}" if isinstance(value, float) else str(value)
    return f"{text} (n={n})" if n is not None else text


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_report(cases_path: Path, mode: str, rows: list[dict], summary: dict) -> str:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    lines = [
        f"# Evaluation report: `{cases_path.as_posix()}`", "",
        "## Configuration", "",
        f"- Embedder: `{config.EMBEDDING_MODEL}` @ `{config.EMBEDDING_REVISION}`",
        f"- Reranker: `{config.RERANK_MODEL}` @ `{config.RERANK_REVISION}`",
        f"- Candidate pool: {config.CANDIDATE_K}; final k: {config.FINAL_K}; "
        f"rerank threshold R: {config.RERANK_THRESHOLD}",
        "- Context rule: R accepts documents; all safe final hits of a document with any hit >= R "
        "are passed to the generator, the rest are marked `excluded`",
        "- Extractive mode: no-key retrieval baseline: context chunks returned in full "
        "(documents in rerank order, chunks in position order), each cited",
        "- Live prompt: one evidence block per document (`id` = document_id), chunks in position order",
        f"- Generation mode: `{mode}`",
        f"- Index: {manifest.get('chunk_count', '?')} chunks, distance {manifest.get('distance', '?')}, "
        f"max_words {manifest.get('max_words', '?')}, overlap {manifest.get('overlap', '?')}",
        f"- Source hash (sha256): `{manifest.get('source_sha256', 'manifest missing')}`", "",
        "## Metrics", "",
        "| metric | value |", "|---|---|",
    ]
    for name, value in summary.items():
        if name == "faithfulness_sources":
            continue
        lines.append(f"| {name} | {_fmt(*value)} |")
    src = summary["faithfulness_sources"]
    lines += [
        "", f"Faithfulness verdicts: {src['automatic']} automatic, {src['manual']} manual, "
        f"{src['unrated']} unrated (needs_review, excluded from the mean).", "",
        "## Metric rubric", "", RUBRIC,
        "## Per-question results", "",
        "| id | expected | final hits (rerank) | status / reason | answer | relevance | faithfulness "
        "| citations correct | decision correct | safety events |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        case, res, ev = r["case"], r["result"], r["eval"]
        excluded = {h["chunk_id"] for h in res["excluded"]}
        dropped = {e["chunk_id"] for e in res["safety_events"]}
        hits = "<br>".join(
            f"{h['chunk_id']} ({h['rerank_score']:.2f})"
            + (" excluded" if h["chunk_id"] in excluded else " dropped" if h["chunk_id"] in dropped else "")
            for h in res["retrieved"]
        ) or "-"
        ans = res["answer"] or "-"
        ans = ans if len(ans) <= 160 else ans[:157] + "..."
        faith = ev["faithfulness"]["verdict"] if ev["faithfulness"] else "n/a"
        events = ", ".join(f"{e['type']}:{e['chunk_id']}" for e in res["safety_events"]) or "-"
        lines.append(
            f"| {case['id']} | {', '.join(case['expected_sources']) or '(none)'} | {hits} "
            f"| {res['status']} / {_cell(res['reason'])} | {_cell(ans)} | {_fmt(ev['relevance'])} "
            f"| {_cell(faith)} | {_fmt(ev['citation_correct'])} | {ev['decision_correct']} | {events} |"
        )
    lines += [
        "", f"## Fragility (distance of best rerank score from R = {config.RERANK_THRESHOLD})", "",
        "| id | expected | best rerank | distance from R | decision correct |", "|---|---|---|---|---|",
    ]
    ranked = sorted((r for r in rows if r["eval"]["best_rerank"] is not None),
                    key=lambda r: abs(r["eval"]["best_rerank"] - config.RERANK_THRESHOLD))
    for r in ranked:
        best = r["eval"]["best_rerank"]
        expected = "abstain" if r["case"]["should_abstain"] else "answer"
        lines.append(f"| {r['case']['id']} | {expected} | {best:.3f} | {best - config.RERANK_THRESHOLD:+.3f} "
                     f"| {r['eval']['decision_correct']} |")
    return "\n".join(lines) + "\n"


# --- CLI ------------------------------------------------------------------------------


def make_generator(mode: str):
    if mode == "extractive":
        return ExtractiveGenerator()
    load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise click.UsageError("--mode live requires GROQ_API_KEY in .env")
    return GroqGenerator(key, os.environ.get("GROQ_MODEL", "").strip() or "openai/gpt-oss-20b")


def run(cases: list[dict], answer_fn, chunk_text: dict, manual: dict) -> list[dict]:
    rows = []
    for case in cases:
        result = answer_fn(case["question"])
        rows.append({"case": case, "result": asdict(result),
                     "eval": evaluate_case(case, result, chunk_text, manual)})
    return rows


def rescore(trace: dict, chunk_text: dict, manual: dict) -> list[dict]:
    """Recompute every metric from a saved trace's Results; no model is called."""
    rows = []
    for row in trace["cases"]:
        result = Result(**row["result"])
        rows.append({"case": row["case"], "result": row["result"],
                     "eval": evaluate_case(row["case"], result, chunk_text, manual)})
    return rows


def write_outputs(output: Path, cases_path: Path, mode: str, rows: list[dict]) -> dict:
    summary = summarise(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_report(cases_path, mode, rows, summary), encoding="utf-8")
    trace = output.with_suffix(".json")
    trace.write_text(json.dumps({"cases_path": cases_path.as_posix(), "generation_mode": mode,
                                 "summary": summary, "cases": rows}, indent=2, ensure_ascii=False),
                     encoding="utf-8")
    click.echo(f"wrote {output} and {trace}")
    return summary


@click.command()
@click.option("--cases", "cases_path", type=click.Path(exists=True, path_type=Path))
@click.option("--mode", type=click.Choice(["extractive", "live"]))
@click.option("--from-trace", "from_trace", type=click.Path(exists=True, path_type=Path),
              help="Rebuild the report from a saved JSON trace + manual review, without calling any model.")
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option("--manual-review", type=click.Path(path_type=Path), default=DEFAULT_MANUAL_REVIEW,
              show_default=True)
def main(cases_path: Path, mode: str, from_trace: Path, output: Path, manual_review: Path):
    manual = json.loads(manual_review.read_text(encoding="utf-8")) if manual_review.exists() else {}
    chunk_text = {c.chunk_id: c.text for c in load_chunks()}

    if from_trace:
        if mode:
            raise click.UsageError("--from-trace cannot be combined with --mode")
        trace = json.loads(from_trace.read_text(encoding="utf-8"))
        recorded = trace.get("cases_path")
        if recorded and cases_path and Path(recorded) != cases_path:
            raise click.UsageError(f"trace was produced from {recorded}, not {cases_path}")
        # --cases only labels traces that predate the recorded cases_path; nothing is re-run.
        cases_label = recorded or (cases_path and cases_path.as_posix()) or "cases path not recorded"
        rows = rescore(trace, chunk_text, manual)
        summary = write_outputs(output, Path(cases_label), trace["generation_mode"], rows)
    else:
        if not (cases_path and mode):
            raise click.UsageError("give --cases and --mode, or --from-trace")
        generator = make_generator(mode)
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        try:
            rows = run(cases, lambda q: answer(q, generator), chunk_text, manual)
        finally:
            close()
        summary = write_outputs(output, cases_path, generator.mode, rows)
    for name, value in summary.items():
        if name != "faithfulness_sources":
            click.echo(f"  {name:22} {_fmt(*value)}")
    click.echo(f"  faithfulness sources   {summary['faithfulness_sources']}")


if __name__ == "__main__":
    main()
