"""Extract searchable, page-labelled text from PDFs in data/documents."""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pymupdf


ROOT = Path(__file__).parent
DEFAULT_INPUT_DIR = ROOT / "data" / "documents"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "extracted"
WHITESPACE_RE = re.compile(r"[^\S\n]+")
EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize extracted text without removing paragraph boundaries."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        character
        for character in text
        if character in "\n\t" or not unicodedata.category(character).startswith("C")
    )
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    return EXCESS_NEWLINES_RE.sub("\n\n", "\n".join(lines)).strip()


def extract_pdf(pdf_path: Path, output_path: Path) -> tuple[int, int]:
    """Write page-labelled text and return the total and nonempty page counts."""
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    page_count = 0
    pages_with_text = 0
    try:
        with pymupdf.open(pdf_path) as document, temp_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as output:
            for page_number, page in enumerate(document, start=1):
                page_count += 1
                text = clean_text(page.get_text("text", sort=True))
                pages_with_text += bool(text)
                if page_number > 1:
                    output.write("\n\n")
                output.write(f"--- Page {page_number} ---\n{text}\n")
        temp_path.replace(output_path)
    except (OSError, RuntimeError, pymupdf.FileDataError, pymupdf.EmptyFileError):
        temp_path.unlink(missing_ok=True)
        raise
    return page_count, pages_with_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    pdf_paths = sorted(
        (
            path
            for path in args.input_dir.iterdir()
            if path.is_file() and path.suffix.casefold() == ".pdf"
        ),
        key=lambda path: path.name.casefold(),
    )
    if not pdf_paths:
        parser.error(f"No PDF files found in: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for pdf_path in pdf_paths:
        output_path = args.output_dir / f"{pdf_path.stem}.txt"
        try:
            page_count, pages_with_text = extract_pdf(pdf_path, output_path)
        except (OSError, RuntimeError, pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
            print(f"ERROR: {pdf_path.name}: {error}", file=sys.stderr)
            failures += 1
            continue
        if not pages_with_text:
            print(f"WARNING: {pdf_path.name} contains no extractable text.")
        print(
            f"{pdf_path.name}: {page_count} pages, {pages_with_text} with text"
            f" -> {output_path}"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
