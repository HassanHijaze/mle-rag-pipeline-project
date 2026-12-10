from src.config import FINAL_K, RERANK_THRESHOLD
from src.retrieval import rerank, retrieve_evidence, rule_rerank


class FakeReranker:
    """Scores each (question, text) pair from a lookup table; unknown texts get `default`."""

    def __init__(self, scores=None, default=-5.0):
        self.scores, self.default = scores or {}, default

    def predict(self, pairs):
        return [self.scores.get(text, self.default) for _, text in pairs]


def hit(chunk_id, score):
    return {"chunk_id": chunk_id, "document_id": chunk_id.split("#")[0], "score": score, "text": chunk_id}


def test_abstains_below_threshold():
    hits = [{**hit("a#0", 0.9), "rerank_score": RERANK_THRESHOLD - 0.01}]
    assert rule_rerank(hits) == ("abstain", "low_rerank_score")


def test_answers_at_and_above_threshold():
    for score in (RERANK_THRESHOLD, RERANK_THRESHOLD + 3.0):
        assert rule_rerank([{**hit("a#0", 0.9), "rerank_score": score}])[0] == "answer"


def test_abstains_with_no_hits():
    assert rule_rerank([]) == ("abstain", "low_rerank_score")


def test_rerank_reorders_by_rerank_score():
    hits = [hit("a#0", 0.9), hit("b#0", 0.8), hit("c#0", 0.7)]
    reranker = FakeReranker({"a#0": -2.0, "b#0": 1.0, "c#0": 4.0})
    reranked = rerank("q", hits, reranker)
    assert [h["chunk_id"] for h in reranked] == ["c#0", "b#0", "a#0"]
    assert [h["rerank_score"] for h in reranked] == [4.0, 1.0, -2.0]
    assert reranked[0]["score"] == 0.7  # cosine score is kept alongside


def test_pipeline_keeps_exactly_final_k_hits(client, fake_embedder):
    result = retrieve_evidence("refund for a duplicate payment", client, fake_embedder, FakeReranker(default=1.0))
    assert len(result["hits"]) == FINAL_K
    assert result["decision"] == "answer"

    result = retrieve_evidence("refund for a duplicate payment", client, fake_embedder, FakeReranker(default=-1.0))
    assert len(result["hits"]) == FINAL_K
    assert result == {**result, "decision": "abstain", "reason": "low_rerank_score"}
