"""Embed knowledge-base chunks into a local Qdrant collection and search it."""

import hashlib
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import click
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.ingestion import KNOWLEDGE_BASE_DIR, MAX_WORDS, OVERLAP, Chunk, load_chunks

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
COLLECTION = "knowledge_base"
DISTANCE = Distance.COSINE
STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
QDRANT_PATH = STORAGE_DIR / "qdrant"
MANIFEST_PATH = STORAGE_DIR / "manifest.json"


def load_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)


def open_client(path: Path = QDRANT_PATH) -> QdrantClient:
    return QdrantClient(path=str(path))


def embed(embedder, texts: list[str]) -> list[list[float]]:
    return embedder.encode(texts, normalize_embeddings=True).tolist()


def embedding_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.text}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_index(client: QdrantClient, embedder, chunks: list[Chunk]) -> int:
    """Delete and recreate the collection, then upsert every chunk. Returns the vector dimension."""
    vectors = embed(embedder, [embedding_text(c) for c in chunks])
    dimension = len(vectors[0])
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=dimension, distance=DISTANCE))
    client.upsert(
        COLLECTION,
        points=[
            PointStruct(id=point_id(c.chunk_id), vector=v, payload=asdict(c))
            for c, v in zip(chunks, vectors)
        ],
    )
    return dimension


def search(question: str, k: int, client: QdrantClient, embedder) -> list[dict]:
    """Return the top-k chunk payloads with their cosine score, highest first."""
    [vector] = embed(embedder, [question])
    hits = client.query_points(COLLECTION, query=vector, limit=k, with_payload=True).points
    return [{**hit.payload, "score": hit.score} for hit in hits]


def source_hash(directory: Path = KNOWLEDGE_BASE_DIR) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@click.group()
def cli():
    pass


@cli.command()
def rebuild():
    """Delete and recreate the index from data/knowledge_base/."""
    chunks = load_chunks()
    STORAGE_DIR.mkdir(exist_ok=True)
    client = open_client()
    dimension = build_index(client, load_embedder(), chunks)
    manifest = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_revision": EMBEDDING_REVISION,
        "dimension": dimension,
        "distance": DISTANCE.value,
        "max_words": MAX_WORDS,
        "overlap": OVERLAP,
        "chunk_count": client.count(COLLECTION).count,
        "source_sha256": source_hash(),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    [sample] = client.retrieve(COLLECTION, ids=[point_id(chunks[0].chunk_id)])
    client.close()  # release the local-mode storage lock
    click.echo(f"model:      {EMBEDDING_MODEL} @ {EMBEDDING_REVISION}")
    click.echo(f"dimension:  {dimension}")
    click.echo(f"distance:   {DISTANCE.value}")
    click.echo(f"chunks:     {manifest['chunk_count']}")
    click.echo(f"manifest:   {MANIFEST_PATH}")
    click.echo(f"sample point: id={sample.id}\n{json.dumps(sample.payload, indent=2)}")


if __name__ == "__main__":
    cli()
