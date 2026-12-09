import hashlib

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.indexing import COLLECTION, build_index, search
from src.ingestion import load_chunks


class FakeEmbedder:
    """Deterministic 8-dim vectors from a hash of the text; no model download."""

    def encode(self, texts, normalize_embeddings=True):
        vectors = np.array(
            [np.frombuffer(hashlib.sha256(t.encode()).digest()[:8], dtype=np.uint8) for t in texts],
            dtype=float,
        ) + 1.0
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def chunks():
    return load_chunks()


@pytest.fixture
def client(chunks):
    client = QdrantClient(":memory:")
    build_index(client, FakeEmbedder(), chunks)
    return client


def test_index_size_equals_chunk_count(client, chunks):
    assert client.count(COLLECTION).count == len(chunks)


def test_payload_has_all_metadata(client):
    points, _ = client.scroll(COLLECTION, limit=100, with_payload=True)
    for p in points:
        assert set(p.payload) == {"chunk_id", "document_id", "title", "position", "text"}


def test_rebuild_twice_no_duplicates(client, chunks):
    build_index(client, FakeEmbedder(), chunks)
    assert client.count(COLLECTION).count == len(chunks)


def test_search_returns_k_sorted(client):
    results = search("How do I get a refund for a duplicate payment?", 3, client, FakeEmbedder())
    assert len(results) == 3
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all("chunk_id" in r for r in results)
