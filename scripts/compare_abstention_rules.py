"""Compare abstention rules A/B/C on data/evaluation/calibration.json (k=3).

Run: uv run python -m scripts.compare_abstention_rules
"""

import json
from pathlib import Path

import numpy as np

from src.retrieval import (
    close,
    rerank,
    retrieve,
    rule_lexical,
    rule_rerank,
    rule_top_score,
    unknown_words,
)

CALIBRATION = Path(__file__).resolve().parent.parent / "data" / "evaluation" / "calibration.json"
K = 3


def mrr(cases, ranked_lists):
    total = 0.0
    supported = [(c, r) for c, r in zip(cases, ranked_lists) if not c["should_abstain"]]
    for case, hits in supported:
        rank = next((i for i, h in enumerate(hits, 1) if h["document_id"] in case["expected_sources"]), None)
        total += 1 / rank if rank else 0
    return total / len(supported)


def errors(cases, decide, threshold):
    fa = fr = 0
    for case in cases:
        decision, _ = decide(case, threshold)
        fa += case["should_abstain"] and decision == "answer"
        fr += (not case["should_abstain"]) and decision == "abstain"
    return fa, fr


def zero_error_range(cases, score_of, eligible):
    """Thresholds T where 'answer iff eligible and score >= T' makes no error: (low, high]."""
    if not all(eligible(c) for c in cases if not c["should_abstain"]):
        return None
    high = min(score_of(c) for c in cases if not c["should_abstain"])
    unsupported = [score_of(c) for c in cases if c["should_abstain"] and eligible(c)]
    low = max(unsupported) if unsupported else float("-inf")
    return (low, high) if low < high else None


def report(name, cases, decide, score_of, eligible, grid):
    print(f"\n=== Rule {name}: sweep ===")
    print(f"{'threshold':>10} {'false_acc':>10} {'false_rej':>10}")
    for t in grid:
        fa, fr = errors(cases, decide, t)
        print(f"{t:>10.3f} {fa:>10} {fr:>10}")
    rng = zero_error_range(cases, score_of, eligible)
    scores = [score_of(c) for c in cases]
    spread = max(scores) - min(scores)
    if rng is None:
        print("zero-error range: NONE")
        best = min(grid, key=lambda t: sum(errors(cases, decide, t)))
    else:
        low, high = rng
        width = high - low if low != float("-inf") else float("inf")
        print(f"zero-error range: ({low:.3f}, {high:.3f}]  width={width:.3f}  "
              f"width/score-spread={width / spread:.2f}")
        best = (low + high) / 2 if low != float("-inf") else high
    print(f"best setting: {best:.3f}")
    return best


def main():
    cases = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    for c in cases:
        c["hits"] = retrieve(c["question"], K)
        c["reranked"] = rerank(c["question"], c["hits"])
        c["unknown"] = unknown_words(c["question"])

    print(f"MRR@{K} cosine order:   {mrr(cases, [c['hits'] for c in cases]):.3f}")
    print(f"MRR@{K} after rerank:   {mrr(cases, [c['reranked'] for c in cases]):.3f}")
    for c in cases:
        print(f"  {c['id']}: cosine={[h['chunk_id'] for h in c['hits']]}")
        print(f"         rerank={[(h['chunk_id'], round(h['rerank_score'], 2)) for h in c['reranked']]}")

    cos = lambda c: c["hits"][0]["score"]  # noqa: E731
    rr = lambda c: c["reranked"][0]["rerank_score"]  # noqa: E731
    rules = {
        "A (top-1 cosine)": (
            lambda c, t: rule_top_score(c["hits"], t), cos, lambda c: True,
            np.round(np.arange(0.25, 0.751, 0.05), 3)),
        "B (rerank)": (
            lambda c, t: rule_rerank(c["reranked"], t), rr, lambda c: True,
            np.round(np.linspace(min(map(rr, cases)) - 1, max(map(rr, cases)) + 1, 12), 3)),
        "C (cosine floor + lexical)": (
            lambda c, t: rule_lexical(c["question"], c["hits"], t), cos, lambda c: not c["unknown"],
            np.round(np.arange(0.0, 0.751, 0.05), 3)),
    }
    best = {name: report(name, cases, *spec) for name, spec in rules.items()}

    print("\n=== Per-case decisions at best setting ===")
    for c in cases:
        expected = "abstain" if c["should_abstain"] else "answer"
        print(f"\n{c['id']} (expected {expected}): {c['question']}")
        for name, (decide, score_of, *_ ) in rules.items():
            decision, reason = decide(c, best[name])
            ok = "ok " if decision == expected else "ERR"
            print(f"  {ok} {name:28} {decision:7}  score={score_of(c):.3f}  {reason}")


if __name__ == "__main__":
    try:
        main()
    finally:
        close()
