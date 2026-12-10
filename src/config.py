"""Frozen retrieval settings, selected on data/evaluation/calibration.json only (step 3c)."""

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

CANDIDATE_K = 10  # cosine candidates passed to the reranker
FINAL_K = 3  # reranked hits kept as evidence
# Answer only if the best rerank logit >= this; 0.0 == sigmoid 0.5 (relevant more likely than not).
RERANK_THRESHOLD = 0.0
