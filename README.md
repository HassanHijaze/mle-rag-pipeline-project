# RAG Pipeline Project: Northstar Support Assistant

A local retrieval-augmented assistant for the fictional Northstar learning platform's support
team. It searches the approved knowledge base, answers only when the evidence supports an answer,
cites every answer as `[document_id]`, abstains otherwise, and treats retrieved text as untrusted
data, never as instructions.

**Evaluation report:** [reports/evaluation_report.md](reports/evaluation_report.md)

| Final set (`questions.json`, 16 cases) | extractive (no key) | live (Groq) |
|---|---|---|
| decision accuracy | 0.938 | 0.938 |
| recall@3 / hit@3 / MRR@3 | 0.962 / 1.000 / 1.000 | 0.962 / 1.000 / 1.000 |
| answer relevance | 0.885 | 0.769 |
| faithfulness | 1.000 (automatic) | 1.000 (12 manual verdicts) |

The brief is in [project-description.md](project-description.md).

## How it works

```mermaid
flowchart TD
    A["Knowledge base<br>(Markdown)"] --> B["One chunk per paragraph<br>+ metadata"]
    B --> C["Embed (MiniLM)<br>Qdrant local, cosine"]
    D["Support question"] --> X{"Injection in<br>question?"}
    X -->|yes| BI["blocked_input"]
    X -->|no| E["Cosine top-10"]
    C --> E
    E --> F["Cross-encoder rerank<br>keep top 3"]
    F --> G{"Best rerank<br>score >= 0?"}
    G -->|no| J["Abstain"]
    G -->|yes| H["Drop injected chunks,<br>document-level context"]
    H --> K["Generate cited answer<br>(extractive or Groq)"]
    K --> L["Validate citations,<br>leaks, fallback"]
```

The frozen settings live in [src/config.py](src/config.py): the pinned embedder and reranker
revisions, candidate pool 10, final k 3 and rerank threshold R = 0.0. They were chosen on
`calibration.json` only and frozen as git tag `frozen-v1`. The report explains every choice.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the
> `< >` brackets, with your own value.

### 1. Clone the repository and install dependencies

```bash
git clone <copied-ssh-url>
cd <repo-name>
uv sync
```

`uv sync` creates the virtual environment in `.venv/`. The project and `solution/` share this
environment. Do not create another environment inside `solution/`.

### 2. Create the environment file

```bash
cp .env.example .env
```

- **No key (default):** leave the keys empty. The pipeline uses the deterministic **extractive**
  mode, a no-key retrieval baseline that returns the cited context chunks verbatim.
- **Live generation:** set `LLM_PROVIDER=groq` and `GROQ_API_KEY=<your key>`. `GROQ_MODEL` defaults
  to `openai/gpt-oss-20b`. Groq is the only live provider this implementation supports. If
  `LLM_PROVIDER` names another provider *and* that provider's key is set, the pipeline stops
  with a clear error instead of silently falling back.
- The `EMBEDDING_*`, `TOP_K`, `MIN_SCORE` and `VECTOR_STORAGE_PATH` entries in `.env.example`
  belong to the reference solution. This pipeline ignores them and reads `src/config.py`.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only
> `.env.example`, with placeholder or default values, belongs in the repository.

### 3. Models

The first run downloads `sentence-transformers/all-MiniLM-L6-v2` and
`cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face, at the exact revisions pinned in
`src/config.py`. Both run on CPU. Later runs reuse the Hugging Face cache; set `HF_HUB_OFFLINE=1`
to make sure nothing is downloaded. Qdrant runs in local mode and needs neither Docker nor an
account.

### 4. Open in VS Code (optional)

```bash
code .
```

Open VS Code from the project root so it detects the environment created by `uv sync`.

## Commands

| task | command |
|---|---|
| Build or rebuild the index from `data/knowledge_base/` (run this first) | `uv run python -m src.indexing rebuild` |
| Ask a question (prints the full result as JSON) | `uv run python -m src.pipeline ask "How quickly does a password reset link expire?"` |
| Evaluate, extractive mode | `uv run python -m src.evaluation --cases data/evaluation/calibration.json --mode extractive --output reports/calibration_extractive.md` |
| Evaluate, live mode (needs `GROQ_API_KEY`) | `uv run python -m src.evaluation --cases data/evaluation/calibration.json --mode live --output reports/calibration_live.md` |
| Re-render a report from a saved trace and `eval/manual_review.json`, **without calling any model** | `uv run python -m src.evaluation --from-trace reports/final_live.json --output reports/final_live.md` |
| Run the tests (offline, fake models) | `uv run pytest tests` |
| Calibration analyses behind the threshold choice | `uv run python -m scripts.calibration_analysis`<br>`uv run python -m scripts.compare_abstention_rules`<br>`uv run python -m scripts.confirm_frozen_retrieval` |

**How the evaluation works:**
- **Outputs.** Each evaluation writes a Markdown report and a JSON trace with the same name. The
  trace holds the full result per case.
- **Manual faithfulness verdicts.** Live verdicts are read from `eval/manual_review.json` and are
  only used when their stored `answer_sha256` matches the current answer. Re-running live mode
  produces new answers, so they would need review again. Use `--from-trace` to rebuild a report
  instead.
- **Calibration vs final set.** `questions.json` is the final, held-out set. Tune on
  `calibration.json` only.

## Repository layout

| path | contents |
|---|---|
| [src/config.py](src/config.py) | Frozen retrieval settings (models + revisions, pool, k, R) |
| [src/ingestion.py](src/ingestion.py) | Load Markdown, paragraph chunking, chunk metadata |
| [src/indexing.py](src/indexing.py) | Embeddings, Qdrant collection, `search()`, `rebuild` command, manifest |
| [src/retrieval.py](src/retrieval.py) | Cosine candidates → rerank → top 3 → abstention rule B (rules A/C kept as calibration evidence) |
| [src/guardrails.py](src/guardrails.py) | Injection patterns (question + retrieved chunks), citation, leak and fallback checks |
| [src/generation.py](src/generation.py) | Prompts, extractive baseline, Groq generator, mode selection |
| [src/pipeline.py](src/pipeline.py) | `answer(question)` → one `Result`; `ask` command |
| [src/evaluation.py](src/evaluation.py) | Metrics, rubrics, report rendering, `--from-trace` |
| [scripts/](scripts/) | Calibration analyses used to choose k and the abstention rule |
| [tests/](tests/) | Offline tests for every stage (fake embedder, reranker and generator) |
| [reports/](reports/) | [evaluation_report.md](reports/evaluation_report.md), calibration and final reports with JSON traces, [notes/](reports/notes/) |
| [eval/manual_review.json](eval/manual_review.json) | Manual faithfulness verdicts with answer hashes |
| [data/knowledge_base/](data/knowledge_base/) | Approved source documents (unchanged) |
| [data/evaluation/](data/evaluation/) | `calibration.json` (tuning) and `questions.json` (final, unchanged) |
| `storage/` | Generated Qdrant index and `manifest.json` (git-ignored; rebuild with the command above) |
| [solution/](solution/README.md) | solution/ is the reference implementation provided with the course template. This project does not use or import it; our implementation is in src/. |

## References & further reading

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) - Lewis et al., 2020
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084) - Reimers and Gurevych, 2019
- [OWASP LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [Sentence Transformers Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/)
- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) and [TruLens RAG triad](https://www.trulens.org/getting_started/core_concepts/rag_triad/) for extending evaluation beyond the supplied baseline.
