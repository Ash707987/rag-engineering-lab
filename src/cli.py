"""Index a PDF directory or ask a grounded question."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from .documents import read_pages, split_pages
from .generation import EvidenceSelector, ExtractiveGenerator, JsonChat, LLMGenerator
from .index import VectorIndex, build_index
from .models import CrossReranker, HashedEmbedder, LexicalReranker, SentenceEmbedder
from .retrieval import Retriever, SearchSettings


def add_profile(parser: argparse.ArgumentParser) -> None:
    """Expose the same model, tokenizer and FAISS choices in both entry points."""
    parser.add_argument("--profile", choices=("model", "offline"), default="model")
    parser.add_argument("--backend", choices=("faiss", "numpy"), default="faiss")


def add_chat(parser: argparse.ArgumentParser) -> None:
    """Configure a local Ollama or llama.cpp chat endpoint."""
    parser.add_argument("--provider", choices=("ollama", "llama"), default="ollama")
    parser.add_argument("--url")
    parser.add_argument("--model", default=os.getenv("RAG_MODEL", "qwen2.5:3b"))


def make_chat(args: argparse.Namespace, model: str) -> JsonChat:
    """Apply provider-specific URL defaults or a user override."""
    url = args.url
    if not url:
        url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434") if args.provider == "ollama" else "http://127.0.0.1:8080"
    return JsonChat(url, model, args.provider)


def main() -> None:
    """Parse inputs, build a snapshot, or query the persisted snapshot."""
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    add_profile(parser)
    parser.add_argument("--index", type=Path, default=Path(".rag-cache/index.zip"))
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="build an index from PDF files")
    ingest.add_argument("pdfs", type=Path)
    ingest.add_argument("--size", type=int, default=512)
    ingest.add_argument("--overlap", type=int, default=48)
    ask = commands.add_parser("ask", help="query an existing index")
    ask.add_argument("question")
    ask.add_argument("--method", choices=("dense", "hybrid"), default="hybrid")
    ask.add_argument("--rerank", action="store_true")
    ask.add_argument("--top-k", type=int, default=4)
    ask.add_argument("--candidates", type=int, default=12)
    ask.add_argument("--show-context", action="store_true")
    ask.add_argument("--answer-mode", choices=("auto", "synthesis", "selection", "extractive"),
                     default="auto")
    add_chat(ask)
    args = parser.parse_args()
    try:
        offline = args.profile == "offline"
        embedder = HashedEmbedder() if offline else SentenceEmbedder()
        if args.command == "ingest":
            tokenizer = "whitespace" if offline else "bpe"
            chunks = split_pages(read_pages(args.pdfs), args.size, args.overlap, tokenizer)
            build_index(chunks, embedder, args.backend).save(args.index)
            print(f"Indexed {len(chunks)} chunks in {args.index} using {tokenizer} tokens")
        else:
            if not args.question.strip():
                raise ValueError("Provide a nonempty question")
            index = VectorIndex.load(args.index, embedder.identity)
            if index.backend != args.backend:
                raise ValueError(f"Snapshot uses {index.backend}. Set --backend {index.backend}.")
            reranker = None
            if args.rerank:
                reranker = LexicalReranker() if offline else CrossReranker()
            settings = SearchSettings(args.method, args.top_k, args.candidates)
            context = Retriever(index, embedder).search(args.question, settings, reranker)
            mode = args.answer_mode
            if mode == "auto":
                mode = "extractive" if offline else "synthesis"
            if mode == "extractive":
                generator = ExtractiveGenerator()
            else:
                answerer = EvidenceSelector if mode == "selection" else LLMGenerator
                generator = answerer(make_chat(args, args.model))
            print(generator.answer(args.question, context).render(context))
            if args.show_context:
                for chunk in context:
                    print(f"\n[{chunk.file}, p. {chunk.page}, token {chunk.start}] {chunk.text}")
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
