"""Regression checks for provenance, grounding and rank-sensitive metrics."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from eval.metrics import Evidence, retrieval
from eval.run import read_cases
from src.documents import Chunk, read_pages, split_pages
from src.generation import EvidenceSelector, LLMGenerator, REFUSAL
from src.index import VectorIndex, build_index
from src.models import HashedEmbedder
from src.retrieval import Retriever, SearchSettings, fuse


class PipelineTests(unittest.TestCase):
    def test_overlapping_windows_preserve_page_and_stop_at_end(self):
        pages = [Chunk("a.pdf", 2, 0, "one two three four five six")]
        chunks = split_pages(pages, 4, 2, "whitespace")
        self.assertEqual([(c.page, c.start, c.text) for c in chunks],
                         [(2, 0, "one two three four"), (2, 2, "three four five six")])

    def test_index_roundtrip_and_compatibility(self):
        embedder = HashedEmbedder()
        chunks = [Chunk("b.pdf", 1, 0, "birch bay"), Chunk("a.pdf", 2, 0, "radio test")]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "index.zip"
            build_index(chunks, embedder, "numpy").save(path)
            loaded = VectorIndex.load(path, embedder.identity)
            context = Retriever(loaded, embedder).search("radio test", SearchSettings(k=1))
            self.assertEqual(context, [chunks[1]])
            with self.assertRaisesRegex(ValueError, "embedder differs"):
                VectorIndex.load(path, "mismatch")

    def test_model_can_cite_only_supplied_ids(self):
        context = [Chunk("b.pdf", 3, 0, "The deposit is 20 credits.")]
        chat = Mock()
        generator = LLMGenerator(chat)
        valid = {"text": "20 credits.", "source": 1, "quote": "deposit is 20 credits."}
        chat.request.return_value = ({"claims": [{**valid, "source": 99}]}, 42, 9)
        self.assertEqual(generator.answer("Deposit?", context).render(context), REFUSAL)
        chat.request.return_value = ({"claims": [{**valid, "quote": "deposit is 21 credits."}]}, 42, 9)
        self.assertEqual(generator.answer("Deposit?", context).render(context), REFUSAL)
        chat.request.return_value = ({"claims": [valid, valid]}, 42, 9)
        answer = generator.answer("Deposit?", context)
        self.assertEqual(answer.render(context), "20 credits. [b.pdf, p. 3]")
        self.assertEqual(answer.input_tokens, 42)

    def test_metrics_credit_each_gold_span_once(self):
        relevant = Chunk("a.pdf", 2, 0, "A required span.")
        wrong_page = Chunk("a.pdf", 3, 0, "A required span.")
        scored = retrieval([wrong_page, relevant, relevant],
                           [Evidence("a.pdf", 2, "A required span."), Evidence("a.pdf", 4, "Other.")])
        self.assertEqual(scored["context_precision"], 0.5)
        self.assertEqual(scored["context_recall"], 0.5)
        self.assertEqual(scored["reciprocal_rank"], 0.5)
        self.assertEqual(scored["hit"], 1)
        self.assertIsNone(retrieval([relevant], [])["context_recall"])

    def test_selection_accepts_only_available_sentences(self):
        context = [Chunk("loan.pdf", 4, 0, "The binocular loan deposit is 20 credits.")]
        chat = Mock()
        generator = EvidenceSelector(chat)
        chat.request.return_value = ({"ids": [2]}, 42, 9)
        self.assertEqual(generator.answer("What is the binocular loan deposit?", context).render(context), REFUSAL)
        chat.request.return_value = ({"ids": [1, 1]}, 42, 9)
        answer = generator.answer("What is the binocular loan deposit?", context)
        self.assertEqual(answer.render(context), "The binocular loan deposit is 20 credits. [loan.pdf, p. 4]")
        missing = "What insurer covers stolen binocular loan equipment after closing?"
        self.assertEqual(generator.answer(missing, context).render(context), REFUSAL)

    def test_fusion_uses_shared_candidates(self):
        self.assertEqual(fuse([0, 1], [2, 1]), [1, 0, 2])

    def test_benchmark_evidence_matches_pdf_layers(self):
        pages = read_pages(Path("data/pdfs"))
        cases = read_cases(Path("data/benchmark.jsonl"), pages)
        self.assertEqual(len(pages), 20)
        self.assertEqual(len(cases), 40)


if __name__ == "__main__":
    unittest.main()
