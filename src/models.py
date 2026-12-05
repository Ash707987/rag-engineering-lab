"""Embedding and reranking backends for model-backed and offline profiles."""

import hashlib
import os
import re
from typing import Protocol

import numpy as np


def terms(text: str) -> list[str]:
    """Keep case-insensitive words, numbers and hyphenated identifiers."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.casefold())


def normalize(matrix: np.ndarray) -> np.ndarray:
    """Return contiguous float32 rows scaled for cosine search."""
    rows = np.ascontiguousarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms == 0, 1, norms)


class Embedder(Protocol):
    """Interface shared by feature hashing and sentence embeddings."""

    identity: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into normalized rows."""


class HashedEmbedder:
    """Deterministic signed word and bigram hashing for the offline baseline."""

    identity = "signed-word-bigram-2048/v1"

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = np.zeros((len(texts), 2048), dtype=np.float32)
        for row, text in zip(rows, texts):
            words = terms(text)
            features = set(words) | {f"{a} {b}" for a, b in zip(words, words[1:])}
            for feature in features:
                key = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=4).digest(), "little")
                row[key % len(row)] += 1 if key & 2048 else -1
        return normalize(rows)


EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def configure_torch() -> None:
    """Use a bounded CPU thread pool, adjustable for the target machine."""
    import torch

    torch.set_num_threads(int(os.getenv("RAG_TORCH_THREADS", "4")))


class SentenceEmbedder:
    """Encode all model-length windows, then pool to one vector per chunk."""

    name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        configure_torch()
        self.model = SentenceTransformer(self.name, revision=EMBED_REVISION, device="cpu")
        self.identity = f"{self.name}@{EMBED_REVISION}/window-mean-v1"

    def encode(self, texts: list[str]) -> np.ndarray:
        tokenizer = self.model.tokenizer
        limit = self.model.max_seq_length - tokenizer.num_special_tokens_to_add()
        ids = tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)
        windows, counts = [], []
        for tokens in ids["input_ids"]:
            slices = [tokens[i:i + limit] for i in range(0, len(tokens), limit)] or [[]]
            windows.extend(tokenizer.batch_decode(slices, skip_special_tokens=True))
            counts.append(len(slices))
        vectors = self.model.encode(windows, normalize_embeddings=True, show_progress_bar=False)
        return normalize(np.array([part.mean(axis=0) for part in np.split(vectors, np.cumsum(counts)[:-1])]))


class Reranker(Protocol):
    """Score each query-passage pair before final top-k selection."""

    identity: str

    def scores(self, query: str, passages: list[str]) -> list[float]:
        """Return one score per passage in input order."""


class CrossReranker:
    """Jointly encode question and passage windows and keep their best score."""

    name = "cross-encoder/ms-marco-MiniLM-L6-v2"
    identity = f"{name}@{RERANK_REVISION}/window-max-v1"

    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder

        configure_torch()
        self.model = CrossEncoder(self.name, revision=RERANK_REVISION, max_length=512, device="cpu")

    def scores(self, query: str, passages: list[str]) -> list[float]:
        tokenizer = self.model.tokenizer
        question = tokenizer.encode(query, add_special_tokens=False, truncation=True, max_length=128)
        query = tokenizer.decode(question)
        limit = 512 - len(question) - tokenizer.num_special_tokens_to_add(pair=True)
        pairs, counts = [], []
        for text in passages:
            tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            windows = [tokens[i:i + limit] for i in range(0, len(tokens), limit)] or [[]]
            pairs.extend((query, tokenizer.decode(window)) for window in windows)
            counts.append(len(windows))
        raw = np.asarray(self.model.predict(pairs, show_progress_bar=False)).reshape(-1)
        return [float(part.max()) for part in np.split(raw, np.cumsum(counts)[:-1])]


STOP = set("a an the to is was has have by of at for in on do does did are be it its "
           "and or with from then when what where which who how why after before per many "
           "each would must should you give during according under as if can could much".split())


def keywords(text: str) -> set[str]:
    """Drop common function words for the deterministic offline scorer."""
    return set(terms(text)) - STOP


class LexicalReranker:
    """Offline joint scorer that rewards local query-term coverage."""

    identity = "sentence-coverage/v1"

    def scores(self, query: str, passages: list[str]) -> list[float]:
        wanted = keywords(query)
        return [
            max((len(wanted & keywords(line)) for line in re.split(r"[.!?]\s+", text)), default=0)
            + 0.01 * len(wanted & keywords(text))
            for text in passages
        ]
