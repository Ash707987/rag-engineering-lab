"""Combine exact vector search, BM25 and an optional pairwise reranker."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log

from .documents import Chunk
from .index import VectorIndex
from .models import Embedder, Reranker, terms


@dataclass(frozen=True)
class SearchSettings:
    """Control the candidate and answer budgets."""

    method: str = "dense"
    k: int = 4
    candidates: int = 12

    def __post_init__(self) -> None:
        if self.method not in {"dense", "hybrid"} or not 0 < self.k <= self.candidates:
            raise ValueError("Require dense or hybrid and 0 < k <= candidates")


class BM25:
    """Build postings once and score positive lexical matches only."""

    def __init__(self, texts: list[str]) -> None:
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for row, text in enumerate(texts):
            frequencies = Counter(terms(text))
            self.lengths.append(sum(frequencies.values()))
            for word, count in frequencies.items():
                self.postings[word].append((row, count))
        self.average = sum(self.lengths) / len(self.lengths) or 1

    def rank(self, query: str, limit: int) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for word in dict.fromkeys(terms(query)):
            hits = self.postings.get(word, [])
            inverse = log(1 + (len(self.lengths) - len(hits) + 0.5) / (len(hits) + 0.5))
            for row, count in hits:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[row] / self.average)
                scores[row] += inverse * count * 2.2 / (count + norm)
        return sorted(scores, key=lambda row: (-scores[row], row))[:limit]


def fuse(*rankings: list[int]) -> list[int]:
    """Use reciprocal rank fusion so cosine and BM25 need no score calibration."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            scores[row] += 1 / (60 + rank)
    return sorted(scores, key=lambda row: (-scores[row], row))


class Retriever:
    """Provide one retrieval path for the CLI and evaluation harness."""

    def __init__(self, index: VectorIndex, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder
        self.lexical = BM25([chunk.text for chunk in index.chunks])

    def search(
        self, query: str, settings: SearchSettings, reranker: Reranker | None = None
    ) -> list[Chunk]:
        """Retrieve a bounded candidate pool and return its highest-ranked chunks."""
        dense = self.index.rank(self.embedder.encode([query]), settings.candidates)
        rows = dense
        if settings.method == "hybrid":
            sparse = self.lexical.rank(query, settings.candidates)
            rows = fuse(dense, sparse)[:settings.candidates]
        if reranker is not None and rows:
            scores = reranker.scores(query, [self.index.chunks[row].text for row in rows])
            rows = [row for row, _ in sorted(zip(rows, scores), key=lambda pair: -pair[1])]
        return [self.index.chunks[row] for row in rows[:settings.k]]
