import hashlib

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.indexing import build_index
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
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def client(chunks, fake_embedder):
    client = QdrantClient(":memory:")
    build_index(client, fake_embedder, chunks)
    return client
