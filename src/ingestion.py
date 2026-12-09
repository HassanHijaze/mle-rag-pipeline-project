"""Load Markdown knowledge-base documents and split them into retrieval chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"

# Chosen to stay under MiniLM's ~256-token input limit even with the title prepended.
MAX_WORDS = 120
OVERLAP = 20


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    position: int
    text: str


def split_paragraphs(markdown: str) -> tuple[str, list[str]]:
    """Return (title, body paragraphs) with whitespace inside each paragraph normalised."""
    blocks = [" ".join(b.split()) for b in re.split(r"\n\s*\n", markdown) if b.strip()]
    if not blocks or not blocks[0].startswith("# "):
        raise ValueError("document must start with a '# ' heading")
    return blocks[0][2:].strip(), blocks[1:]


def window_split(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP) -> list[str]:
    """Split text into windows of at most max_words; consecutive windows share `overlap` words."""
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be >= 0 and smaller than max_words")
    words = text.split()
    if len(words) <= max_words:
        return [text]
    windows, start = [], 0
    while True:
        windows.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            return windows
        start += max_words - overlap


def chunk_document(
    document_id: str, markdown: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP
) -> list[Chunk]:
    title, paragraphs = split_paragraphs(markdown)
    texts = [w for p in paragraphs for w in window_split(p, max_words, overlap)]
    return [
        Chunk(f"{document_id}#{i}", document_id, title, i, text) for i, text in enumerate(texts)
    ]


def load_chunks(
    directory: Path = KNOWLEDGE_BASE_DIR, max_words: int = MAX_WORDS, overlap: int = OVERLAP
) -> list[Chunk]:
    """Chunk every .md file in directory; document_id is the filename stem."""
    chunks = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_document(path.stem, path.read_text(encoding="utf-8"), max_words, overlap))
    return chunks
