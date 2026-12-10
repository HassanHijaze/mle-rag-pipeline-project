from src.indexing import COLLECTION, build_index, search


def test_index_size_equals_chunk_count(client, chunks):
    assert client.count(COLLECTION).count == len(chunks)


def test_payload_has_all_metadata(client):
    points, _ = client.scroll(COLLECTION, limit=100, with_payload=True)
    for p in points:
        assert set(p.payload) == {"chunk_id", "document_id", "title", "position", "text"}


def test_rebuild_twice_no_duplicates(client, chunks, fake_embedder):
    build_index(client, fake_embedder, chunks)
    assert client.count(COLLECTION).count == len(chunks)


def test_search_returns_k_sorted(client, fake_embedder):
    results = search("How do I get a refund for a duplicate payment?", 3, client, fake_embedder)
    assert len(results) == 3
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all("chunk_id" in r for r in results)
