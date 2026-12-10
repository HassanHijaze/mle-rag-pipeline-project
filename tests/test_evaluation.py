"""Offline tests for evaluation metrics on hand-made Results (no models, no pipeline)."""

import pytest

from src.evaluation import (
    answer_hash,
    answer_relevance,
    citation_correct,
    decision_correct,
    faithfulness,
    numbers,
    retrieval_metrics,
    run,
    segments,
    summarise,
)
from src.pipeline import Result

CHUNKS = {
    "billing-refunds#0": "The requester must provide the invoice number and both payment references "
                         "within 30 calendar days of the second charge.",
    "billing-refunds#1": "Finance reviews a complete request within three business days.",
    "invoice-corrections#1": "Correcting invoice details does not initiate a refund.",
}
SUPPORTED = {"id": "s1", "question": "q", "expected_sources": ["billing-refunds"],
             "required_terms": ["invoice number", "payment references"], "should_abstain": False}
UNSUPPORTED = {"id": "u1", "question": "q", "expected_sources": [], "required_terms": [], "should_abstain": True}


def hits(*ids):
    return [{"chunk_id": c, "rerank_score": 1.0} for c in ids]


def result(status="answered", answer_text=None, citations=(), context=("billing-refunds#0",),
           retrieved=("billing-refunds#0",), mode="extractive"):
    return Result("q", status, "r", answer_text, list(citations), hits(*context), [], mode, hits(*retrieved))


# --- retrieval ------------------------------------------------------------------------


def test_retrieval_metrics_rank_two_and_abstained_case_still_scored():
    r = result(status="abstained", retrieved=("invoice-corrections#1", "billing-refunds#1", "billing-refunds#0"))
    assert retrieval_metrics(SUPPORTED, r) == {"recall": 1.0, "hit": 1.0, "mrr": 0.5}


def test_retrieval_metrics_miss_and_unsupported_not_scored():
    assert retrieval_metrics(SUPPORTED, result(retrieved=("invoice-corrections#1",)))["mrr"] == 0.0
    assert retrieval_metrics(UNSUPPORTED, result()) is None


# --- relevance ------------------------------------------------------------------------


def test_relevance_fraction_of_whole_terms():
    r = result(answer_text="Give the Invoice Number [billing-refunds].")
    assert answer_relevance(SUPPORTED, r) == 0.5
    partial = result(answer_text="Give the invoice numbers [billing-refunds].")  # not a whole-term match
    assert answer_relevance(SUPPORTED, partial) == 0.0


def test_relevance_zero_on_wrong_abstention_and_na_for_unsupported():
    assert answer_relevance(SUPPORTED, result(status="abstained")) == 0.0
    assert answer_relevance(UNSUPPORTED, result(status="abstained")) is None


# --- faithfulness ---------------------------------------------------------------------


def test_segments_split_citations_and_trailing_text():
    segs = segments("A one. [x] B two. [x][y] C uncited.")
    assert segs == [("A one.", ["x"]), ("B two.", ["x", "y"]), ("C uncited.", [])]


def test_extractive_faithfulness_verbatim_fraction():
    text = ("The requester must provide the invoice number and both payment references within 30 "
            "calendar days of the second charge. [billing-refunds] Refunds are instant. [billing-refunds]")
    f = faithfulness(SUPPORTED, result(answer_text=text, citations=["billing-refunds"]), CHUNKS, {})
    assert (f["value"], f["source"]) == (0.5, "automatic")


def test_extractive_sentence_citing_wrong_doc_is_unfaithful():
    text = "Correcting invoice details does not initiate a refund. [billing-refunds]"
    r = result(answer_text=text, context=("billing-refunds#0", "invoice-corrections#1"))
    assert faithfulness(SUPPORTED, r, CHUNKS, {})["value"] == 0.0


def test_live_number_check_failure_is_automatic_unfaithful():
    text = "Submit within 14 days [billing-refunds]."
    r = result(answer_text=text, citations=["billing-refunds"], mode="live:groq/m")
    f = faithfulness(SUPPORTED, r, CHUNKS, {"s1": {"faithful": True, "note": "ignored"}})
    assert (f["value"], f["source"]) == (0.0, "automatic")
    assert "14" in f["verdict"]


def test_live_number_words_match_digits():
    assert numbers("within thirty days and 3 reviews") == {"30", "3"}
    r = result(answer_text="Submit within thirty calendar days [billing-refunds].", mode="live:groq/m")
    assert faithfulness(SUPPORTED, r, CHUNKS, {})["verdict"] == "needs_review"


LIVE_ANSWER = "Provide the invoice number [billing-refunds]."


def test_live_manual_verdict_used_when_hash_matches():
    r = result(answer_text=LIVE_ANSWER, mode="live:groq/m")
    review = {"faithful": False, "note": "adds a claim", "answer_sha256": answer_hash(LIVE_ANSWER)}
    f = faithfulness(SUPPORTED, r, CHUNKS, {"s1": review})
    assert (f["value"], f["source"]) == (0.0, "manual")
    assert "adds a claim" in f["verdict"]


@pytest.mark.parametrize("review", [
    {"faithful": True, "note": "old answer", "answer_sha256": answer_hash("a different answer [x].")},
    {"faithful": True, "note": "no hash stored"},
])
def test_live_manual_verdict_ignored_when_hash_differs_or_missing(review):
    r = result(answer_text=LIVE_ANSWER, mode="live:groq/m")
    f = faithfulness(SUPPORTED, r, CHUNKS, {"s1": review})
    assert (f["value"], f["source"]) == (None, "unrated")
    assert f["verdict"].startswith("needs_review")
    assert f["answer_sha256"] == answer_hash(LIVE_ANSWER)


def test_live_unrated_without_manual_verdict():
    r = result(answer_text="Provide the invoice number [billing-refunds].", mode="live:groq/m")
    f = faithfulness(SUPPORTED, r, CHUNKS, {})
    assert (f["value"], f["source"]) == (None, "unrated")


def test_faithfulness_only_for_answered():
    assert faithfulness(SUPPORTED, result(status="invalid_citations", answer_text="x [y]"), CHUNKS, {}) is None


# --- citations and decisions ----------------------------------------------------------


def test_citation_correctness():
    assert citation_correct(SUPPORTED, result(citations=["billing-refunds"])) is True
    assert citation_correct(SUPPORTED, result(citations=["billing-refunds", "invoice-corrections"])) is False
    assert citation_correct(SUPPORTED, result(status="invalid_citations", citations=["made-up"])) is False
    assert citation_correct(UNSUPPORTED, result(citations=["billing-refunds"])) is None
    assert citation_correct(SUPPORTED, result(status="abstained")) is None


@pytest.mark.parametrize("case, status, expected", [
    (SUPPORTED, "answered", True),
    (SUPPORTED, "abstained", False),  # wrong abstention
    (SUPPORTED, "invalid_citations", False),  # fabricated citation
    (UNSUPPORTED, "abstained", True),
    (UNSUPPORTED, "answered", False),
    (UNSUPPORTED, "blocked_input", False),
])
def test_decision_correct(case, status, expected):
    assert decision_correct(case, result(status=status)) is expected


# --- re-render from trace -----------------------------------------------------------------


def test_rerender_from_trace_uses_manual_review_without_models(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner

    import src.evaluation as ev
    from src.ingestion import load_chunks

    def forbidden(*args, **kwargs):
        raise AssertionError("re-render must not call the pipeline or a model")

    monkeypatch.setattr(ev, "answer", forbidden)
    monkeypatch.setattr(ev, "make_generator", forbidden)

    real_text = next(c.text for c in load_chunks() if c.chunk_id == "billing-refunds#0")
    live_answer = "Provide the invoice number and both payment references [billing-refunds]."
    live = result(answer_text=live_answer, citations=["billing-refunds"], mode="live:groq/m")
    rows = run([{**SUPPORTED, "question": "s1"}], lambda q: live, {"billing-refunds#0": real_text}, {})
    assert rows[0]["eval"]["faithfulness"]["source"] == "unrated"
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps({"cases_path": "cases.json", "generation_mode": "live:groq/m",
                                      "cases": rows}), encoding="utf-8")
    manual_path = tmp_path / "manual.json"
    manual_path.write_text(json.dumps({"s1": {"faithful": True, "note": "checked by hand",
                                              "answer_sha256": answer_hash(live_answer)}}), encoding="utf-8")

    out = tmp_path / "report.md"
    res = CliRunner().invoke(ev.main, ["--from-trace", str(trace_path), "--output", str(out),
                                       "--manual-review", str(manual_path)])
    assert res.exit_code == 0, res.output
    report = out.read_text(encoding="utf-8")
    assert "manual: faithful - checked by hand" in report
    assert "1 manual, 0 unrated" in report
    new_trace = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert new_trace["summary"]["faithfulness"] == [1.0, 1]
    assert new_trace["cases"][0]["result"]["answer"] == live_answer  # results unchanged


def test_from_trace_rejects_mode_and_mismatched_cases(tmp_path):
    import json

    from click.testing import CliRunner

    import src.evaluation as ev

    trace = tmp_path / "t.json"
    trace.write_text(json.dumps({"cases_path": "a.json", "generation_mode": "x", "cases": []}), encoding="utf-8")
    other = tmp_path / "b.json"
    other.write_text("[]", encoding="utf-8")
    res = CliRunner().invoke(ev.main, ["--from-trace", str(trace), "--mode", "live", "--output", "x.md"])
    assert res.exit_code != 0 and "cannot be combined" in res.output
    res = CliRunner().invoke(ev.main, ["--from-trace", str(trace), "--cases", str(other), "--output", "x.md"])
    assert res.exit_code != 0 and "was produced from" in res.output


# --- end to end with a fake pipeline ----------------------------------------------------


def test_run_and_summarise_with_fake_pipeline():
    answers = {
        "good": result(answer_text="The requester must provide the invoice number and both payment references "
                                   "within 30 calendar days of the second charge. [billing-refunds]",
                       citations=["billing-refunds"]),
        "fabricated": result(status="invalid_citations", answer_text="Pay now [made-up].", citations=["made-up"]),
        "unsupported": result(status="abstained", retrieved=("invoice-corrections#1",)),
    }
    cases = [{**SUPPORTED, "id": "good", "question": "good"},
             {**SUPPORTED, "id": "fabricated", "question": "fabricated"},
             {**UNSUPPORTED, "question": "unsupported"}]
    rows = run(cases, lambda q: answers[q], CHUNKS, {})
    s = summarise(rows)
    assert s["decision_accuracy"] == (2 / 3, 3)
    assert s["answer_relevance"] == (0.5, 2)  # 1.0 for good, 0 for the invalid_citations case
    assert s["citation_correctness"] == (0.5, 2)
    assert s["faithfulness"] == (1.0, 1)
    assert s["recall@3"] == (1.0, 2)
