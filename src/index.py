"""Create, persist and query immutable FAISS index snapshots."""

import hashlib
import io
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .documents import Chunk
from .models import Embedder


class VectorIndex:
    """Exact cosine search with FAISS and a reference NumPy backend."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, identity: str, backend: str) -> None:
        self.chunks = chunks
        self.identity = identity
        self.backend = backend
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if not chunks or self.vectors.ndim != 2 or len(chunks) != len(vectors):
            raise ValueError("Index requires a nonempty vector row for each chunk")
        self.native = None
        if backend == "faiss":
            import faiss

            faiss.omp_set_num_threads(1)
            self.native = faiss.IndexFlatIP(self.vectors.shape[1])
            self.native.add(self.vectors)
        elif backend != "numpy":
            raise ValueError(f"Unknown vector backend: {backend}")

    def rank(self, query: np.ndarray, limit: int) -> list[int]:
        """Return stable row IDs in descending score order."""
        if self.native is not None:
            scores, labels = self.native.search(query, len(self.chunks))
            ordered = sorted(zip(scores[0], labels[0]), key=lambda pair: (-pair[0], pair[1]))
            return [int(label) for _, label in ordered[:limit]]
        scores = np.einsum("ij,j->i", self.vectors, query[0])
        return np.argsort(-scores, kind="stable")[:limit].tolist()

    def save(self, path: Path) -> None:
        """Atomically replace a single archive containing metadata and index bytes."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            pending = Path(stream.name)
        try:
            with ZipFile(pending, "w") as archive:
                metadata = {
                    "schema": 1,
                    "identity": self.identity,
                    "backend": self.backend,
                    "chunks": [asdict(chunk) for chunk in self.chunks],
                }
                archive.writestr("index.json", json.dumps(metadata, ensure_ascii=False))
                if self.native is not None:
                    import faiss

                    archive.writestr("index.faiss", faiss.serialize_index(self.native).tobytes())
                else:
                    buffer = io.BytesIO()
                    np.save(buffer, self.vectors, allow_pickle=False)
                    archive.writestr("index.npy", buffer.getvalue())
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, identity: str) -> "VectorIndex":
        """Restore a locally built snapshot and check embedding compatibility."""
        with ZipFile(path) as archive:
            metadata = json.loads(archive.read("index.json"))
            if metadata["schema"] != 1 or identity != metadata["identity"]:
                raise ValueError("Index schema or embedder differs. Rebuild the index.")
            chunks = [Chunk(**row) for row in metadata["chunks"]]
            if metadata["backend"] == "faiss":
                import faiss

                native = faiss.deserialize_index(np.frombuffer(archive.read("index.faiss"), dtype=np.uint8))
                if native.ntotal != len(chunks):
                    raise ValueError("Index rows do not match chunk metadata")
                result = cls.__new__(cls)
                result.chunks = chunks
                result.identity = identity
                result.backend = "faiss"
                result.native = native
                result.vectors = None
                faiss.omp_set_num_threads(1)
                return result
            vectors = np.load(io.BytesIO(archive.read("index.npy")), allow_pickle=False)
            return cls(chunks, vectors, identity, metadata["backend"])


def build_index(chunks: list[Chunk], embedder: Embedder, backend: str) -> VectorIndex:
    """Keep embedding order identical to the stored chunk order."""
    vectors = embedder.encode([chunk.text for chunk in chunks])
    return VectorIndex(chunks, vectors, embedder.identity, backend)


def fingerprint(root: Path) -> str:
    """Hash filenames and PDF contents for experiment provenance."""
    pdfs = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.iterdir()) if p.is_file() and p.suffix.lower() == ".pdf"]
    return hashlib.sha256(json.dumps(pdfs).encode()).hexdigest()
