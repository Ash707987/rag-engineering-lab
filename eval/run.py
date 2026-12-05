"""Run reproducible chunk-size, retrieval and reranking comparisons."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import fmean, quantiles
from time import perf_counter
from typing import Any, TextIO

from dotenv import load_dotenv

from src.cli import add_chat, add_profile, make_chat
from src.documents import Chunk, read_pages, split_pages
from src.generation import EvidenceSelector, ExtractiveGenerator, LLMGenerator
from src.index import build_index, fingerprint
from src.models import CrossReranker, HashedEmbedder, LexicalReranker, SentenceEmbedder
from src.retrieval import Retriever, SearchSettings

from .metrics import Evidence, exact_grade, judge_grade, retrieval


SCORES = ("context_precision", "context_recall", "page_recall", "hit", "reciprocal_rank",
          "faithfulness", "answer_relevancy", "answerable_answered", "unanswerable_refused",
          "input_tokens", "output_tokens", "context_words", "retrieval_ms", "generation_ms")


@dataclass(frozen=True)
class Case:
    """One independently scored benchmark question."""

    id: str
    kind: str
    question: str
    answer: str | None
    evidence: list[Evidence]


def read_cases(path: Path, pages: list[Chunk]) -> list[Case]:
    """Reject duplicate rows and references that do not match the actual PDFs."""
    cases = []
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        data["evidence"] = [Evidence(**item) for item in data["evidence"]]
        case = Case(**data)
        if (case.id in ids or not case.question.strip()
                or case.kind not in {"factual", "multi-hop", "unanswerable"}
                or bool(case.answer) != bool(case.evidence)
                or (case.kind == "unanswerable") != (not case.evidence)
                or (case.kind == "multi-hop" and len(case.evidence) < 2)
                or any(not span.text.strip() or not any(span.in_chunk(page) for page in pages)
                       for span in case.evidence)):
            raise ValueError(f"Invalid benchmark row: {case.id}")
        ids.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError("Benchmark is empty")
    return cases


def summary(rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Macro-average applicable values by question type and retain sample counts."""
    result = []
    for kind in ("all", "factual", "multi-hop", "unanswerable"):
        subset = [row for row in rows if kind == "all" or row["kind"] == kind]
        if not subset:
            continue
        entry = {**config, "slice": kind, "questions": len(subset)}
        for name in SCORES:
            values = [row[name] for row in subset if row[name] is not None]
            entry[name] = fmean(values) if values else None
            entry[f"{name}_n"] = len(values)
            if name.endswith("_ms"):
                entry[f"p95_{name}"] = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else (values[0] if values else None)
        result.append(entry)
    return result


def write_row(stream: TextIO, entry: dict[str, Any]) -> None:
    """Persist one completed question immediately for debugging failed runs."""
    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    stream.flush()


def packages() -> dict[str, str]:
    """Capture the installed versions that can affect the experiment."""
    found = {}
    for name in ("numpy", "faiss-cpu", "pypdf", "tiktoken", "sentence-transformers", "torch", "transformers"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def main() -> None:
    """Build each index once, evaluate its four variants, and save run artifacts."""
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    add_profile(parser)
    add_chat(parser)
    parser.add_argument("--pdfs", type=Path, default=Path("data/pdfs"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/benchmark.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/local"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--overlap", type=int, default=48)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--only", nargs="+", help="config IDs, e.g. 512-hybrid-rerank")
    parser.add_argument("--generation", choices=("extractive", "llm", "selection", "none"),
                        default="extractive")
    parser.add_argument("--judge-model", default=os.getenv("RAG_JUDGE_MODEL", "qwen2.5:7b"))
    parser.add_argument("--no-judge", action="store_true", help="skip LLM judging and report coverage")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--case-limit", type=int, help="optional first N cases for smoke tests")
    subset.add_argument("--case-ids", nargs="+", help="optional explicit benchmark subset")
    args = parser.parse_args()
    if args.case_limit is not None and args.case_limit < 1:
        parser.error("--case-limit must be positive")
    modes = list(itertools.product(("dense", "hybrid"), (False, True)))
    ids = {f"{size}-{method}-{'rerank' if rerank else 'base'}"
           for size in args.sizes for method, rerank in modes}
    if args.only and set(args.only) - ids:
        parser.error(f"Unknown configuration IDs: {set(args.only) - ids}")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Output directory must be empty: {args.out}")

    pages = read_pages(args.pdfs)
    cases = read_cases(args.benchmark, pages)[:args.case_limit]
    if args.case_ids:
        selected_ids = set(args.case_ids)
        known = {case.id for case in cases}
        if selected_ids - known:
            parser.error(f"Unknown case IDs: {sorted(selected_ids - known)}")
        cases = [case for case in cases if case.id in selected_ids]
    offline = args.profile == "offline"
    embedder = HashedEmbedder() if offline else SentenceEmbedder()
    tokenizer = "whitespace" if offline else "bpe"
    wants_rerank = not args.only or any(key.endswith("-rerank") for key in args.only)
    reranker = (LexicalReranker() if offline else CrossReranker()) if wants_rerank else None
    generator = None
    judge = None
    if args.generation == "extractive":
        generator = ExtractiveGenerator()
    elif args.generation in {"llm", "selection"}:
        answerer = EvidenceSelector if args.generation == "selection" else LLMGenerator
        generator = answerer(make_chat(args, args.model))
        if not args.no_judge:
            judge = make_chat(args, args.judge_model)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "models": {"embedder": embedder.identity, "reranker": reranker.identity if reranker else None},
        "tokenizer": tokenizer, "corpus_sha256": fingerprint(args.pdfs),
        "benchmark_sha256": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
        "runtime": {"python": platform.python_version(), "os": platform.platform(),
                    "packages": packages()},
        "configs": [],
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps({**manifest, "status": "incomplete"}, indent=2), encoding="utf-8")

    results = []
    with (args.out / "questions.jsonl").open("w", encoding="utf-8", newline="\n") as log:
        for size in dict.fromkeys(args.sizes):
            keys = {f"{size}-{method}-{'rerank' if ranked else 'base'}": (method, ranked)
                    for method, ranked in modes}
            selected = {key: pair for key, pair in keys.items() if not args.only or key in args.only}
            if not selected:
                continue
            start = perf_counter()
            chunks = split_pages(pages, size, args.overlap, tokenizer)
            engine = Retriever(build_index(chunks, embedder, args.backend), embedder)
            build_ms = (perf_counter() - start) * 1000
            for key, (method, ranked) in selected.items():
                settings = SearchSettings(method, args.k, args.candidates)
                scorer = reranker if ranked else None
                config = {"config": key, "size": size, "method": method, "rerank": ranked,
                          "chunks": len(chunks), "build_ms": build_ms}
                engine.search(cases[0].question, settings, scorer)  # warm the retrieval path
                rows = []
                for case in cases:
                    start = perf_counter()
                    context = engine.search(case.question, settings, scorer)
                    retrieve_ms = (perf_counter() - start) * 1000
                    row = {**dict.fromkeys(SCORES), **retrieval(context, case.evidence),
                           "config": key, "id": case.id, "kind": case.kind,
                           "question": case.question, "reference": case.answer,
                           "evidence": [asdict(span) for span in case.evidence],
                           "context": [{k: v for k, v in asdict(chunk).items() if k != "text"}
                                       for chunk in context],
                           "context_words": sum(len(chunk.text.split()) for chunk in context),
                           "answer": None, "retrieval_ms": retrieve_ms}
                    if generator is not None:
                        start = perf_counter()
                        answer = generator.answer(case.question, context)
                        row.update(answer=answer.render(context), claims=[asdict(c) for c in answer.claims],
                                   generation_ms=(perf_counter() - start) * 1000,
                                   input_tokens=answer.input_tokens, output_tokens=answer.output_tokens,
                                   answerable_answered=float(bool(answer.claims)) if case.evidence else None,
                                   unanswerable_refused=float(not answer.claims) if not case.evidence else None)
                        if args.generation == "extractive":
                            row.update(exact_grade(answer, context, case.evidence))
                        elif judge is not None:
                            row.update(judge_grade(judge, case.question, answer, context, case.answer))
                    write_row(log, row)
                    rows.append(row)
                results.extend(summary(rows, config))
                manifest["configs"].append(config)
                print(f"Completed {key}: {len(rows)} questions", flush=True)
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    manifest_path.write_text(json.dumps({**manifest, "status": "complete"}, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} aggregate rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
