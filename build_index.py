"""Chunk extracted PDFs, embed chunks, and save a FAISS index plus metadata."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).parent
DEFAULT_INPUT_DIR = ROOT / "data" / "extracted"
DEFAULT_INDEX_PATH = ROOT / "rag_index.faiss"
DEFAULT_CHUNKS_PATH = ROOT / "chunks.json"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PAGE_MARKER_RE = re.compile(r"^--- Page (\d+) ---\s*$", re.MULTILINE)


def split_into_chunks(
    text: str, chunk_size: int = 220, chunk_overlap: int = 40
) -> list[str]:
    """Split page text into word-bounded chunks, preferring sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be nonnegative and smaller than chunk_size")

    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        if end < len(words):
            earliest_break = max(start + 1, end - max(1, chunk_size // 4))
            sentence_ends = [
                index + 1
                for index in range(earliest_break, end)
                if words[index].endswith((".", "!", "?"))
            ]
            if sentence_ends:
                end = sentence_ends[-1]
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def read_pages(text_path: Path) -> list[tuple[int, str]]:
    """Read page-number markers written by extract_text.py."""
    text = text_path.read_text(encoding="utf-8")
    markers = list(PAGE_MARKER_RE.finditer(text))
    if not markers:
        raise ValueError(f"No page markers found in {text_path}; run extract_text.py first.")
    pages: list[tuple[int, str]] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        page_text = text[marker.end() : end].strip()
        if page_text:
            pages.append((int(marker.group(1)), page_text))
    return pages


def collect_chunks(
    input_dir: Path, chunk_size: int, chunk_overlap: int
) -> list[dict[str, Any]]:
    files = sorted(input_dir.glob("*.txt"), key=lambda path: path.name.casefold())
    if not files:
        raise ValueError(f"No extracted TXT files found in {input_dir}; run extract_text.py first.")

    chunks: list[dict[str, Any]] = []
    for text_path in files:
        source = f"{text_path.stem}.pdf"
        for page_number, page_text in read_pages(text_path):
            for chunk_text in split_into_chunks(page_text, chunk_size, chunk_overlap):
                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "source": source,
                        "page": page_number,
                        "text": chunk_text,
                    }
                )
    if not chunks:
        raise ValueError(f"No text chunks could be created from files in {input_dir}.")
    return chunks


def build_index(
    chunks: list[dict[str, Any]],
    model_name: str,
    batch_size: int,
    index_path: Path,
    chunks_path: Path,
) -> None:
    """Encode chunks in order and persist a matching FAISS index and JSON file."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    model = SentenceTransformer(model_name)
    index = faiss.IndexFlatIP(model.get_embedding_dimension())
    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    if vectors.shape != (len(chunks), index.d):
        raise ValueError("The embedding model returned vectors with an unexpected shape.")
    index.add(vectors)

    if index.ntotal != len(chunks):
        raise RuntimeError(f"Index has {index.ntotal} vectors for {len(chunks)} chunks.")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    index_temp = index_path.with_suffix(index_path.suffix + ".tmp")
    chunks_temp = chunks_path.with_suffix(chunks_path.suffix + ".tmp")
    try:
        faiss.write_index(index, str(index_temp))
        chunks_temp.write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        index_temp.replace(index_path)
        chunks_temp.replace(chunks_path)
    except OSError:
        index_temp.unlink(missing_ok=True)
        chunks_temp.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--chunk-size", type=int, default=220, help="Maximum words per chunk.")
    parser.add_argument("--chunk-overlap", type=int, default=40, help="Overlapping words.")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be greater than zero")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        parser.error("--chunk-overlap must be nonnegative and smaller than --chunk-size")
    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero")
    if args.index.resolve() == args.chunks.resolve():
        parser.error("--index and --chunks must refer to different files")

    try:
        chunks = collect_chunks(args.input_dir, args.chunk_size, args.chunk_overlap)
        print(f"Created {len(chunks)} chunks. Loading embedding model: {DEFAULT_MODEL}")
        build_index(chunks, DEFAULT_MODEL, args.batch_size, args.index, args.chunks)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Saved {len(chunks)} aligned vectors and metadata to:")
    print(f"  Index:  {args.index}")
    print(f"  Chunks: {args.chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
