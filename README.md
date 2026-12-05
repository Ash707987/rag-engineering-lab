# RAG Engineering Lab

A local, citation-grounded PDF question-answering system with a controlled retrieval benchmark.
The sample corpus is a fictional nature reserve operations library. Each answerable benchmark
item takes its reference evidence from the exact page text in the repository.

[Technical PDF guide](docs/RAG_Engineering_Guide.pdf) ·
[Benchmark dataset](data/benchmark.jsonl) · [Corpus documentation](data/README.md)

## Architecture

```mermaid
flowchart LR
    PDFs[PDF directory] --> P[Extract text and page metadata]
    P --> C[Overlapping page-bounded chunks]
    C --> E[MiniLM embedding windows]
    E --> I[(FAISS snapshot)]
    Q[Question] --> D[Dense candidates]
    I --> D
    I --> B[BM25 candidates]
    Q --> B
    D --> F[Dense or reciprocal rank fusion]
    B --> F
    F --> R[Optional cross-encoder]
    R --> K[Top-k excerpts]
    K --> L[Local LLM with claim source IDs]
    L --> A[Validated citations or refusal]
    K --> V[Evidence retrieval metrics]
    A --> V
    G[Annotated benchmark] --> V
    V --> O[JSONL, CSV and run manifest]
```

**FAISS** uses exact inner-product search over L2-normalized vectors, so ranking is cosine
similarity. A flat index has no training stage or approximate-search settings to tune. It is
a good fit for the benchmark and a simple local deployment. Search cost grows linearly
with the number of chunks. A local snapshot packs metadata and vector state in a single
archive that is replaced atomically.

The model profile uses a pinned Hugging Face MiniLM bi-encoder and MS MARCO cross-encoder.
The CLI defaults to Qwen 2.5 through Ollama, and can also talk to a llama.cpp server. The
model weights and BPE vocabulary download on first use. Inference runs on CPU and
`RAG_TORCH_THREADS` sets the PyTorch thread count (default 4).

## Install and query

Python 3.10+ is required. Use a platform with a compatible FAISS CPU and PyTorch wheel
for the model profile. Python 3.12 is the verified benchmark runtime.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen2.5:3b
python -m src.cli ingest data/pdfs --size 512 --overlap 48
python -m src.cli ask "What is the binocular loan deposit?" --method hybrid --rerank
python -m src.cli ask "What is the weekend parking fee at Cedar Gate?" --show-context
```

On macOS/Linux, activate the venv with `source .venv/bin/activate` and copy the env file
with `cp .env.example .env`. Run `ollama serve` if the local server is inactive.
To use your own PDFs, pass their directory to `ingest`. Ingestion scans the immediate
directory and warns about pages with no text layer. OCR scanned PDFs before indexing.
If the PDF corpus changes, rerun `ingest`. The native index archive should come from a trusted source.

References have the form `[Visitor_Services.pdf, p. 3]` using a physical, one-based page.
The renderer derives those labels from the indexed metadata. Each generated claim must carry
a source ID and a verbatim quote from its chunk. The judge evaluates semantic support against
the cited text separately. For smaller models, `ask --answer-mode selection` asks the model
to choose exact evidence sentences and renders them when they satisfy a keyword coverage
check. Add `--show-context` to inspect the original retrieved chunks.

For a model-free quick start, use hashed word and bigram features, the NumPy exact backend,
and a deterministic extractive answerer. Both commands must use the same profile, backend
and snapshot path.

```console
python -m pip install -r requirements-offline.txt
python -m src.cli --profile offline --backend numpy --index .rag-cache/offline.zip ingest data/pdfs
python -m src.cli --profile offline --backend numpy --index .rag-cache/offline.zip ask "What is the binocular loan deposit?" --rerank
```

## Run evaluation

```console
python -m eval.run --generation extractive --out results/local/retrieval
ollama pull qwen2.5:7b
python -m eval.run --only 256-dense-base 256-hybrid-rerank --generation llm --out results/local/generation
python -m unittest discover -s tests -v
```

The retrieval sweep crosses 256, 512 and 1024 BPE tokens with dense/hybrid candidate
selection and reranking off/on. Every variant uses 40 questions (24 factual, 8 multi-hop
and 8 unanswerable), 48 tokens of overlap, 12 candidates and top-4 context. Each run
writes ordered context locations and per-question scores to `questions.jsonl`, aggregate
metrics and applicable-row counts to `summary.csv`, and provenance and versions to
`manifest.json`. Use a fresh output directory for each run. The CLI and eval runner
both accept `--provider llama --url http://127.0.0.1:8080 --model MODEL` for a
llama.cpp server with a sufficiently large context window.

A retrieval gain requires a previously unseen verbatim gold span at its annotated page
and file. Context precision averages precision at gain ranks. Context recall measures
gold span coverage, hit rate measures any gain, and MRR averages the reciprocal rank of
the first gain. The LLM judge measures claim entailment from the cited excerpts and grades
relevance on a reference-aided 0/0.5/1 rubric. The extractive baseline logs literal citation
support and reference coverage. Retrieval metrics omit unanswerable items, whose refusal
rate is reported separately. Generation time excludes the judge and its token usage.

## Measured results

<!-- results:start -->
The model-backed sweep ran 480 question/configuration comparisons. Retrieval latency is warm CPU p95 in milliseconds. Extractive relevancy is reference-span coverage with correct abstentions credited. Retrieval scores use the 32 answerable items.

| Configuration | Chunks | Context precision | Context recall | Hit rate | MRR | Retrieval p95 ms | Extractive relevancy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256-dense-base | 60 | 0.763 | 0.859 | 0.906 | 0.771 | 33.5 | 0.650 |
| 256-dense-rerank | 60 | 0.964 | 0.969 | 0.969 | 0.969 | 1447.3 | 0.850 |
| 256-hybrid-base | 60 | 0.904 | 1.000 | 1.000 | 0.914 | 43.3 | 0.800 |
| 256-hybrid-rerank | 60 | 0.995 | 1.000 | 1.000 | 1.000 | 1312.9 | 0.875 |
| 512-dense-base | 40 | 0.659 | 0.766 | 0.812 | 0.661 | 26.0 | 0.675 |
| 512-dense-rerank | 40 | 0.953 | 0.938 | 0.969 | 0.953 | 5509.0 | 0.775 |
| 512-hybrid-base | 40 | 0.901 | 0.922 | 0.969 | 0.901 | 24.8 | 0.800 |
| 512-hybrid-rerank | 40 | 0.969 | 1.000 | 1.000 | 0.969 | 5134.6 | 0.850 |
| 1024-dense-base | 20 | 0.857 | 0.891 | 0.938 | 0.859 | 35.7 | 0.750 |
| 1024-dense-rerank | 20 | 0.969 | 1.000 | 1.000 | 0.969 | 4905.8 | 0.850 |
| 1024-hybrid-base | 20 | 0.914 | 1.000 | 1.000 | 0.930 | 33.8 | 0.875 |
| 1024-hybrid-rerank | 20 | 0.969 | 1.000 | 1.000 | 0.969 | 4719.5 | 0.850 |

**What changed.** With 256-token windows, fusion changed recall by +14.1 points and adding the cross-encoder changed it by +0.0 points. MRR moved 0.771 to 0.914 to 1.000. This is consistent with complementary vocabulary matches and joint question-passage scoring. Reranking can only move evidence already present in its candidate pool. 256-hybrid-rerank led on recall with MRR and lower latency as tie-breakers. It reached 1.000 recall overall and 1.000 on multi-hop cases, with p95 1312.9 ms. The best unreranked run, 1024-hybrid-base, reached 1.000 recall at 33.8 ms p95. The default dense search at 256 tokens reached 0.812 recall on the multi-hop slice.

### Offline FAISS baseline

This run uses whitespace windows, hashing and lexical reranking. Its scores describe that profile.

| Configuration | Chunks | Context precision | Context recall | Hit rate | MRR | Retrieval p95 ms | Extractive relevancy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256-dense-base | 60 | 0.896 | 0.906 | 0.969 | 0.901 | 0.4 | 0.725 |
| 256-dense-rerank | 60 | 0.953 | 0.969 | 1.000 | 0.953 | 5.9 | 0.775 |
| 256-hybrid-base | 60 | 0.964 | 0.969 | 1.000 | 0.969 | 0.8 | 0.800 |
| 256-hybrid-rerank | 60 | 0.956 | 1.000 | 1.000 | 0.969 | 6.2 | 0.825 |
| 512-dense-base | 40 | 0.612 | 0.656 | 0.719 | 0.612 | 0.5 | 0.613 |
| 512-dense-rerank | 40 | 0.938 | 0.922 | 0.969 | 0.938 | 9.1 | 0.800 |
| 512-hybrid-base | 40 | 0.862 | 0.984 | 1.000 | 0.867 | 0.7 | 0.825 |
| 512-hybrid-rerank | 40 | 0.969 | 0.984 | 1.000 | 0.969 | 9.9 | 0.825 |
| 1024-dense-base | 20 | 0.919 | 0.953 | 1.000 | 0.924 | 0.5 | 0.825 |
| 1024-dense-rerank | 20 | 0.969 | 0.984 | 1.000 | 0.969 | 12.5 | 0.825 |
| 1024-hybrid-base | 20 | 0.961 | 0.969 | 1.000 | 0.969 | 0.6 | 0.825 |
| 1024-hybrid-rerank | 20 | 0.969 | 0.984 | 1.000 | 0.969 | 9.9 | 0.825 |

### LLM generation and judging

The local Qwen2.5-0.5B Q4_K_M model used llama.cpp b12858 for generation and judging. The run used one 256-token hybrid configuration with the offline lexical reranker. Its 12 explicit IDs cover six factual, three multi-hop and three unanswerable items.

| Mode | Cases | Faithfulness | Relevancy | Answerable answered | Out-of-scope refused | Generation p95 ms | Mean input / output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quote-validated synthesis | 12 | 1.000 | 0.167 | 0/9 | 2/3 | 25588 | 1225 / 168 |
| Evidence selection | 12 | 0.875 | 0.833 | 8/9 | 3/3 | 2884 | 140 / 10 |

Evidence selection answered 8 of 9 answerable questions and refused 3 of 3 out-of-scope questions. The synthesis run answered 0 and refused 2, respectively. Answer coverage includes partial and incorrect answers, so read it alongside relevance. Every returned selection was found verbatim in its cited chunk. 8 of 9 answerable items included every required span on the right page. This literal cross-check exposes differences between what the judge credits and what the PDF contains. This targeted check shared the 0.5B model between generation and judging. Treat its rubric scores as a smoke test. Use the configured separate judge and review disagreement by hand before using a judge score for tuning. This run keeps one retrieval configuration fixed.

[Model retrieval logs](results/model/) · [Offline logs](results/offline/) · [Synthesis logs](results/generation/) · [Evidence selection logs](results/selection/)
<!-- results:end -->

## Rebuild the documentation

```console
python -m pip install -r requirements-docs.txt
python tools/build_corpus.py
python tools/build_guide.py
```

The guide builder reads committed experiment results and walks through every source file
in `src/` and `eval/`. If you change the implementation, update its annotated anchors in
`docs/guide_notes.json` and regenerate the PDF.

## Publish a new copy

From this repository, authenticate GitHub CLI and create a new public repository with
the current branch and commit history.

```console
gh auth login --hostname github.com --web --git-protocol https
gh auth setup-git
gh repo create rag-engineering-lab --public --source=. --remote=origin --push
```

For an empty GitHub repository you already created, replace `YOUR_GITHUB_LOGIN` and run
`git remote add origin https://github.com/YOUR_GITHUB_LOGIN/rag-engineering-lab.git`
followed by `git push -u origin main`.
