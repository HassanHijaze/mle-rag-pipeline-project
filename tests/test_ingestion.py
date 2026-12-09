import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

from src.ingestion import KNOWLEDGE_BASE_DIR, MAX_WORDS, OVERLAP, load_chunks, window_split

CALIBRATION = Path(__file__).resolve().parent.parent / "data" / "evaluation" / "calibration.json"
DOC_PATHS = sorted(KNOWLEDGE_BASE_DIR.glob("*.md"))


@pytest.fixture(scope="module")
def chunks():
    return load_chunks()


@pytest.fixture(scope="module")
def by_doc(chunks):
    grouped = defaultdict(list)
    for c in chunks:
        grouped[c.document_id].append(c)
    return grouped


def test_every_document_loaded(by_doc):
    assert DOC_PATHS
    assert set(by_doc) == {p.stem for p in DOC_PATHS}


def test_chunk_metadata(by_doc):
    for path in DOC_PATHS:
        heading = path.read_text(encoding="utf-8").splitlines()[0]
        doc_chunks = by_doc[path.stem]
        assert [c.position for c in doc_chunks] == list(range(len(doc_chunks)))
        for c in doc_chunks:
            assert c.document_id == path.stem
            assert c.title == heading.removeprefix("# ").strip()
            assert c.chunk_id == f"{path.stem}#{c.position}"
            assert c.text.strip()


def test_chunk_ids_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_real_chunks_match_normalised_paragraphs(by_doc):
    for path in DOC_PATHS:
        blocks = [b for b in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")) if b.strip()]
        paragraphs = [" ".join(b.split()) for b in blocks[1:]]  # drop the "# " heading
        assert " ".join(c.text for c in by_doc[path.stem]) == " ".join(paragraphs)


def test_window_split_long_paragraph():
    words = [f"w{i}" for i in range(300)]
    windows = [w.split() for w in window_split(" ".join(words), MAX_WORDS, OVERLAP)]
    assert len(windows) > 1
    assert {w for win in windows for w in win} == set(words)
    assert all(len(win) <= MAX_WORDS for win in windows)
    for prev, nxt in zip(windows, windows[1:]):
        assert prev[-OVERLAP:] == nxt[:OVERLAP]
        assert len(set(prev) & set(nxt)) == OVERLAP


def test_required_terms_preserved_in_one_chunk(by_doc):
    cases = [c for c in json.loads(CALIBRATION.read_text(encoding="utf-8")) if not c["should_abstain"]]
    assert cases
    for case in cases:
        terms = [t.lower() for t in case["required_terms"]]
        texts = [c.text.lower() for doc in case["expected_sources"] for c in by_doc[doc]]
        assert any(all(t in text for t in terms) for text in texts), case["id"]
