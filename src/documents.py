"""Read PDF pages and split them into provenance-preserving chunks."""

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    """A text interval on one physical, one-based PDF page."""

    file: str
    page: int
    start: int
    text: str


def read_pages(root: Path) -> list[Chunk]:
    """Extract text in stable filename and page order, skipping blank pages."""
    if not root.is_dir():
        raise ValueError(f"PDF directory does not exist: {root}")
    pages = []
    for path in sorted(root.glob("*")):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        try:
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                if reader.is_encrypted:
                    raise ValueError("encrypted PDF")
                for index, page in enumerate(reader.pages, start=1):
                    text = " ".join((page.extract_text() or "").split())
                    if text:
                        pages.append(Chunk(path.name, index, 0, text))
                    else:
                        warnings.warn(f"No extractable text in {path.name}, p. {index}")
        except Exception as exc:
            raise ValueError(f"Could not read {path.name}: {exc}") from exc
    if not pages:
        raise ValueError("No extractable PDF pages found")
    return pages


def split_pages(
    pages: list[Chunk], size: int, overlap: int, tokenizer: str
) -> list[Chunk]:
    """Use BPE or whitespace token windows and keep all slices inside a page."""
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size")
    encoding = None
    if tokenizer == "bpe":
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
    elif tokenizer != "whitespace":
        raise ValueError(f"Unknown tokenizer: {tokenizer}")
    result = []
    for page in pages:
        if encoding:
            tokens = encoding.encode_ordinary(page.text)
        else:
            tokens = re.findall(r"\S+", page.text)
        for start in range(0, len(tokens), size - overlap):
            end = start + size
            window = tokens[start:end]
            # Ignore partial UTF-8 characters at a BPE window boundary.
            text = encoding.decode(window, errors="ignore") if encoding else " ".join(window)
            if text.strip():
                result.append(Chunk(page.file, page.page, start, text.strip()))
            if end >= len(tokens):
                break
    return result
