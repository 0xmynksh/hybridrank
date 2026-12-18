from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


def chunk_text(text: str, source: str, chunk_size: int = 60, overlap: int = 15) -> List[Chunk]:
    """Split text into overlapping word chunks."""
    words = text.split()
    if not words:
        return []

    chunks: List[Chunk] = []
    step = max(1, chunk_size - overlap)
    for idx, start in enumerate(range(0, len(words), step)):
        slice_words = words[start : start + chunk_size]
        if not slice_words:
            break
        chunks.append(
            Chunk(
                chunk_id=f"{source}::chunk_{idx}",
                source=source,
                text=" ".join(slice_words),
            )
        )
        if start + chunk_size >= len(words):
            break
    return chunks


def load_directory(docs_dir: str, chunk_size: int = 60, overlap: int = 15) -> List[Chunk]:
    """Load and chunk all .md and .txt files in a directory."""
    root = Path(docs_dir)
    all_chunks: List[Chunk] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8")
            all_chunks.extend(chunk_text(content, path.name, chunk_size, overlap))
    return all_chunks
