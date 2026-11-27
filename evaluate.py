"""Measure retrieval and extractive-answer quality against an editable gold set."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from ask import (
    STOP_WORDS,
    content_words,
    generate_answer,
    load_store,
    retrieve,
)
from build_index import DEFAULT_CHUNKS_PATH, DEFAULT_INDEX_PATH, DEFAULT_MODEL


ROOT = Path(__file__).parent
DEFAULT_DATASET = ROOT / "evaluation_data.json"
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def normalize_answer(text: str) -> list[str]:
    return [
        token.casefold()
        for token in TOKEN_RE.findall(text)
        if token.casefold() not in STOP_WORDS
    ]


def token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = normalize_answer(prediction)
    reference_tokens = normalize_answer(reference)
    if not predicted_tokens or not reference_tokens:
        return float(not predicted_tokens and not reference_tokens)
    common: dict[str, int] = {}
    for token in predicted_tokens:
        common[token] = common.get(token, 0) + 1
    overlap = 0
    for token in reference_tokens:
        if common.get(token, 0):
            overlap += 1
            common[token] -= 1
    if not overlap:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate(
    cases: list[dict[str, Any]],
    index: Any,
    chunks: list[dict[str, Any]],
    model: Any,
    top_k: int,
    min_score: float,
) -> dict[str, Any]:
    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    answer_scores: list[float] = []
    rows = []

    for case in cases:
        question = case["question"]
        relevant_sources = set(case.get("relevant_sources", []))
        relevant_pages = {
            (item["source"], int(item["page"]))
            for item in case.get("relevant_pages", [])
        }
        if not relevant_sources and not relevant_pages:
            raise ValueError(
                f"Evaluation case {case.get('id', question)!r} needs relevant_sources "
                "or relevant_pages."
            )

        hits = retrieve(question, index, chunks, model, top_k)
        relevant_hits = [
            hit
            for hit in hits
            if (hit["source"], int(hit["page"])) in relevant_pages
            or hit["source"] in relevant_sources
        ]
        relevant_count = sum(
            1
            for chunk in chunks
            if (chunk["source"], int(chunk["page"])) in relevant_pages
            or chunk["source"] in relevant_sources
        )
        if not relevant_count:
            raise ValueError(
                f"Evaluation case {case.get('id', question)!r} labels no indexed chunks "
                "as relevant; check its source names and page numbers."
            )
        retrieved_count = max(len(hits), 1)
        retrieved_relevant_count = len(
            {(hit["source"], hit["page"], hit["chunk_id"]) for hit in relevant_hits}
        )
        precision = len(relevant_hits) / retrieved_count
        recall = retrieved_relevant_count / relevant_count
        precisions.append(precision)
        recalls.append(recall)
        first_relevant_rank = next(
            (
                rank
                for rank, hit in enumerate(hits, start=1)
                if (hit["source"], int(hit["page"])) in relevant_pages
                or hit["source"] in relevant_sources
            ),
            None,
        )
        reciprocal_ranks.append(1 / first_relevant_rank if first_relevant_rank else 0.0)

        query_words = content_words(question)
        for hit in hits:
            hit["_query_words"] = query_words
        answer = generate_answer(hits, min_score)
        answer_for_scoring = re.sub(r"\s*\[[^]]+\]", "", answer)
        references = case.get("reference_answers", [])
        if isinstance(references, str):
            references = [references]
        answer_f1 = max(
            (
                token_f1(answer_for_scoring, reference)
                for reference in references
            ),
            default=None,
        )
        if answer_f1 is not None:
            answer_scores.append(answer_f1)

        rows.append(
            {
                "id": case.get("id", question),
                "precision_at_k": precision,
                "recall_at_k": recall,
                "reciprocal_rank": 1 / first_relevant_rank if first_relevant_rank else 0.0,
                "answer_token_f1": answer_f1,
                "answer": answer,
                "retrieved": [
                    {
                        "source": hit["source"],
                        "page": hit["page"],
                        "score": round(hit["score"], 4),
                    }
                    for hit in hits
                ],
            }
        )

    return {
        "k": top_k,
        "case_count": len(cases),
        "precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks)
        if reciprocal_ranks
        else 0.0,
        "mean_answer_token_f1": sum(answer_scores) / len(answer_scores)
        if answer_scores
        else None,
        "answer_f1_case_count": len(answer_scores),
        "results": rows,
    }


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument("--report", type=Path, help="Optional path for a JSON report.")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")

    try:
        cases = json.loads(args.dataset.read_text(encoding="utf-8"))
        if not isinstance(cases, list):
            raise ValueError("The evaluation dataset must be a JSON array.")
        if not cases:
            raise ValueError("The evaluation dataset is empty; add labeled cases first.")
        for case in cases:
            if not isinstance(case, dict) or not isinstance(case.get("question"), str):
                raise ValueError("Each evaluation case must have a string 'question'.")
            sources = case.get("relevant_sources", [])
            pages = case.get("relevant_pages", [])
            references = case.get("reference_answers", [])
            if not isinstance(sources, list) or not all(
                isinstance(source, str) for source in sources
            ):
                raise ValueError("'relevant_sources' must be a list of source filenames.")
            if not isinstance(pages, list) or any(
                not isinstance(page, dict)
                or not isinstance(page.get("source"), str)
                or not isinstance(page.get("page"), int)
                or page["page"] < 1
                for page in pages
            ):
                raise ValueError(
                    "'relevant_pages' must be a list of objects with source and positive page."
                )
            if isinstance(references, str):
                references = [references]
            if not isinstance(references, list) or not all(
                isinstance(reference, str) for reference in references
            ):
                raise ValueError("'reference_answers' must be a string or list of strings.")
        index, chunks, model = load_store(args.index, args.chunks, DEFAULT_MODEL)
        report = evaluate(cases, index, chunks, model, args.top_k, args.min_score)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        try:
            args.report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as error:
            print(f"ERROR: could not write report {args.report}: {error}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
