"""Confirm the frozen retrieval pipeline (src/config.py) on calibration.json, and compare it
with reranking only the cosine top-3 (the setup used in compare_abstention_rules.py).

Run: uv run python -m scripts.confirm_frozen_retrieval
"""

import json
from pathlib import Path

from src.config import CANDIDATE_K, FINAL_K, RERANK_THRESHOLD
from src.retrieval import close, rerank, retrieve, retrieve_evidence, rule_rerank

CALIBRATION = Path(__file__).resolve().parent.parent / "data" / "evaluation" / "calibration.json"


def first_rank(hits, expected):
    return next((i for i, h in enumerate(hits, 1) if h["document_id"] in expected), None)


def summarise(label, cases, results):
    supported = [(c, r) for c, r in zip(cases, results) if not c["should_abstain"]]
    recall = sum(
        len({h["document_id"] for h in r["hits"]} & set(c["expected_sources"])) / len(c["expected_sources"])
        for c, r in supported
    ) / len(supported)
    mrr = sum(1 / rk if (rk := first_rank(r["hits"], c["expected_sources"])) else 0 for c, r in supported) / len(supported)
    correct = sum((r["decision"] == "abstain") == c["should_abstain"] for c, r in zip(cases, results))
    print(f"{label:34} decisions correct {correct}/{len(cases)}  recall@{FINAL_K}={recall:.3f}  MRR@{FINAL_K}={mrr:.3f}")


def main():
    cases = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    frozen, top3 = [], []
    for c in cases:
        frozen.append(retrieve_evidence(c["question"]))
        hits = rerank(c["question"], retrieve(c["question"], FINAL_K))
        decision, reason = rule_rerank(hits)
        top3.append({"decision": decision, "reason": reason, "hits": hits})

    print(f"Frozen: cosine top-{CANDIDATE_K} -> rerank -> keep {FINAL_K}; answer if best rerank >= {RERANK_THRESHOLD}\n")
    print(f"{'case':6} {'expected':8} {'decision':8} {'reason':17} {'best':>7} {'1st exp':>7}  final hits")
    for c, r in zip(cases, frozen):
        expected = "abstain" if c["should_abstain"] else "answer"
        ok = "ok " if r["decision"] == expected else "ERR"
        rank = first_rank(r["hits"], c["expected_sources"]) or "-"
        hits = ", ".join(f"{h['chunk_id']}({h['rerank_score']:.2f})" for h in r["hits"])
        print(f"{c['id']:6} {expected:8} {r['decision']:8} {r['reason']:17} "
              f"{r['hits'][0]['rerank_score']:>7.3f} {rank!s:>7}  {ok} {hits}")

    print()
    summarise(f"frozen (pool {CANDIDATE_K})", cases, frozen)
    summarise(f"rerank of cosine top-{FINAL_K} only", cases, top3)

    print("\nDifferences vs top-3-only rerank:")
    diffs = 0
    for c, f, t in zip(cases, frozen, top3):
        f_ids = [h["chunk_id"] for h in f["hits"]]
        t_ids = [h["chunk_id"] for h in t["hits"]]
        if f_ids != t_ids or f["decision"] != t["decision"]:
            diffs += 1
            print(f"  {c['id']}: decision {t['decision']} -> {f['decision']}; "
                  f"best {t['hits'][0]['rerank_score']:.3f} -> {f['hits'][0]['rerank_score']:.3f}")
            print(f"         hits {t_ids}\n           -> {f_ids}")
    if not diffs:
        print("  none")


if __name__ == "__main__":
    try:
        main()
    finally:
        close()
