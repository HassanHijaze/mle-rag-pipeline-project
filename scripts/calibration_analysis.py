"""Retrieval analysis on data/evaluation/calibration.json (analysis only, no abstention rule).

Run: uv run python -m scripts.calibration_analysis
"""

import json
from pathlib import Path

from src.retrieval import close, retrieve

CALIBRATION = Path(__file__).resolve().parent.parent / "data" / "evaluation" / "calibration.json"
KS = (1, 3, 5)


def first_expected_rank(hits, expected):
    return next((i for i, h in enumerate(hits, 1) if h["document_id"] in expected), None)


def terms_found(hits, terms):
    text = " ".join(h["text"] for h in hits).lower()
    return all(t.lower() in text for t in terms)


def main():
    cases = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        hits = retrieve(case["question"], max(KS))
        expected = set(case["expected_sources"])
        rank = first_expected_rank(hits, expected)
        rows.append((case, hits, rank))

        print(f"\n{case['id']}  should_abstain={case['should_abstain']}  expected={case['expected_sources']}")
        print(f"  Q: {case['question']}")
        for i, h in enumerate(hits, 1):
            mark = "*" if h["document_id"] in expected else " "
            print(f"  {i}. {mark} {h['chunk_id']:28} {h['score']:.4f}")
        if not case["should_abstain"]:
            print(f"  first expected rank: {rank or 'miss'}")
            print("  all required_terms in top-k: "
                  + "  ".join(f"k={k}:{terms_found(hits[:k], case['required_terms'])}" for k in KS))

    supported = [r for r in rows if not r[0]["should_abstain"]]
    print(f"\n=== Retrieval metrics over {len(supported)} supported cases ===")
    print(f"{'k':>3} {'recall@k':>9} {'hit@k':>7} {'MRR@k':>7}")
    for k in KS:
        recall = hit = rr = 0.0
        for case, hits, rank in supported:
            expected = set(case["expected_sources"])
            found = {h["document_id"] for h in hits[:k]} & expected
            recall += len(found) / len(expected)
            hit += bool(found)
            rr += 1 / rank if rank and rank <= k else 0
        n = len(supported)
        print(f"{k:>3} {recall / n:>9.3f} {hit / n:>7.3f} {rr / n:>7.3f}")

    print("\n=== Top-1 score per case (sorted) ===")
    for case, hits, _ in sorted(rows, key=lambda r: r[1][0]["score"], reverse=True):
        label = "unsupported" if case["should_abstain"] else "supported"
        print(f"  {hits[0]['score']:.4f}  {case['id']}  {label:11}  {hits[0]['chunk_id']}")

    low_sup = min(r[1][0]["score"] for r in rows if not r[0]["should_abstain"])
    high_uns = max(r[1][0]["score"] for r in rows if r[0]["should_abstain"])
    gap = low_sup - high_uns
    print(f"\nlowest supported top-1:    {low_sup:.4f}")
    print(f"highest unsupported top-1: {high_uns:.4f}")
    print(f"gap: {gap:.4f}" + ("  (separable)" if gap > 0 else "  (OVERLAP: not separable by top-1 score)"))


if __name__ == "__main__":
    try:
        main()
    finally:
        close()
