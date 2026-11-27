"""Search the local RAG index and answer with cited, extractive passages."""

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

from build_index import DEFAULT_CHUNKS_PATH, DEFAULT_INDEX_PATH, DEFAULT_MODEL


WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
LOCAL_FALLBACK_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
NO_DOCUMENT_ANSWER = "The indexed documents do not provide enough relevant information to answer."
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "does", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "what", "when", "where", "which", "who", "why", "with",
}


def content_words(text: str) -> set[str]:
    words = set()
    for word in WORD_RE.findall(text):
        word = word.casefold()
        if word.endswith("'s"):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        if word in {"response", "responds", "responded"}:
            word = "respond"
        if word not in STOP_WORDS:
            words.add(word)
    return words


def load_store(
    index_path: Path, chunks_path: Path, model_name: str
) -> tuple[faiss.Index, list[dict[str, Any]], SentenceTransformer]:
    if not index_path.is_file() or not chunks_path.is_file():
        raise FileNotFoundError("Index files are missing; run `python build_index.py` first.")
    index = faiss.read_index(str(index_path))
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or index.ntotal != len(chunks):
        raise ValueError("The FAISS index and chunks.json are not aligned; rebuild the index.")
    model = SentenceTransformer(model_name)
    if model.get_embedding_dimension() != index.d:
        raise ValueError("Embedding model dimension does not match the saved index.")
    return index, chunks, model


def retrieve(
    question: str,
    index: faiss.Index,
    chunks: list[dict[str, Any]],
    model: SentenceTransformer,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not question.strip():
        raise ValueError("Question must not be empty.")
    query_vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )
    scores, indices = index.search(np.ascontiguousarray(query_vector, dtype=np.float32), top_k)
    results = []
    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index < 0:
            continue
        result = dict(chunks[int(chunk_index)])
        result["score"] = float(score)
        results.append(result)
    return results


def generate_answer(
    hits: list[dict[str, Any]], min_score: float = 0.25, max_sentences: int = 1
) -> str:
    """Return verbatim context sentences, or abstain when matches are weak."""
    if not hits or hits[0]["score"] < min_score:
        return NO_DOCUMENT_ANSWER

    candidates: list[tuple[float, str, dict[str, Any]]] = []
    for hit in hits:
        if hit["score"] < min_score:
            continue
        query_words = set(hit.get("_query_words", ()))
        sentences = re.split(r"(?<=[.!?])\s+", hit["text"].strip())
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            sentence_words = content_words(sentence)
            overlap = len(query_words & sentence_words) / max(len(query_words), 1)
            if overlap < 0.5:
                continue
            candidates.append((overlap * 2 + hit["score"] * 0.1, sentence, hit))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for _, sentence, hit in candidates:
        key = sentence.casefold()
        if key in seen:
            continue
        selected.append((sentence, hit))
        seen.add(key)
        if len(selected) == max_sentences:
            break
    if not selected:
        return NO_DOCUMENT_ANSWER

    answer_lines = []
    for sentence, hit in selected:
        answer_lines.append(f"{sentence} [{hit['source']}, p. {hit['page']}]")
    return "\n".join(answer_lines)


def load_fallback_generator(model_name: str) -> Any:
    """Load a text-generation model for local-only fallback answers."""
    from transformers import pipeline

    return pipeline("text-generation", model=model_name)


def generate_fallback_answer(question: str, generator: Any) -> str:
    """Answer from the local model without implying the documents support it."""
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the user's question using your general knowledge. "
                "The indexed documents did not contain an answer. Do not claim "
                "to have read or cite those documents. If you are unsure, say so."
            ),
        },
        {"role": "user", "content": question},
    ]
    prompt = generator.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    results = generator(
        prompt, max_new_tokens=160, do_sample=False, return_full_text=False
    )
    answer = results[0]["generated_text"].strip()
    if not answer:
        raise ValueError("The local language model returned an empty answer.")
    return answer


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Question to ask; omit for interactive mode.")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument(
        "--fallback-model",
        default=LOCAL_FALLBACK_MODEL,
        help="Local Hugging Face text-generation model used when documents cannot answer.",
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")

    try:
        index, chunks, model = load_store(args.index, args.chunks, DEFAULT_MODEL)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    question = args.question
    fallback_generator = None
    while True:
        if question is None:
            try:
                question = input("\nAsk a question (or type 'quit'): ").strip()
            except EOFError:
                print()
                break
            if question.casefold() in {"quit", "exit"}:
                break
        if not question:
            question = None
            continue

        try:
            hits = retrieve(question, index, chunks, model, args.top_k)
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1

        query_words = content_words(question)
        for hit in hits:
            hit["_query_words"] = query_words
        answer = generate_answer(hits, args.min_score)
        if answer == NO_DOCUMENT_ANSWER:
            if fallback_generator is None:
                try:
                    fallback_generator = load_fallback_generator(args.fallback_model)
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    print(f"ERROR: Could not load the local fallback model: {error}", file=sys.stderr)
                    return 1
            try:
                answer = generate_fallback_answer(question, fallback_generator)
            except (IndexError, KeyError, TypeError, ValueError, RuntimeError) as error:
                print(f"ERROR: Could not generate a local fallback answer: {error}", file=sys.stderr)
                return 1
            print("\nAnswer (generated locally; not found in the indexed documents):")
        else:
            print("\nAnswer (verbatim excerpts from the retrieved documents):")
        print(answer)
        print("\nRetrieved passages:")
        for rank, hit in enumerate(hits, start=1):
            print(
                f"\n[{rank}] {hit['source']}, p. {hit['page']} "
                f"(cosine similarity {hit['score']:.3f})\n{hit['text']}"
            )
        if args.question is not None:
            break
        question = None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
