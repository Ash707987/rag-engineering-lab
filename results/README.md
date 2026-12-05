# Benchmark records

Each run includes its configuration and input fingerprints in `manifest.json`, one JSON
record per question/configuration in `questions.jsonl`, and macro-average scores and
applicable counts in `summary.csv`. A null score indicates that the metric did not apply
or the judge output failed validation. Retrieval AP, recall, hit rate and MRR exclude
the eight unanswerable cases. Read both answer coverage and refusal rate with faithfulness.

| Folder | Retriever | Answer mode | Scope |
| --- | --- | --- | --- |
| `model/` | MiniLM and FAISS, with optional BM25 and cross-encoder | Deterministic extraction | 12 configurations × 40 questions |
| `offline/` | Hashed features and FAISS, with optional BM25 and lexical reranker | Deterministic extraction | 12 configurations × 40 questions |
| `generation/` | 256-token offline hybrid with lexical reranking | Quote-validated Qwen synthesis and LLM judge | 12 questions |
| `selection/` | Same as `generation/` | Qwen evidence selection and LLM judge | The same 12 questions |

The model and offline sweeps use different tokenizers. They are separately interpretable
controls. The two LLM runs keep retrieval fixed and vary how the same local model answers.
They provide modest-sample diagnostics. Generation latency ends before the judge is called.
CPU timings reflect this Windows host, including concurrent benchmark activity.

Run the complete retrieval sweeps from the repository root.

```console
python -m eval.run --out results/local/model
python -m eval.run --profile offline --out results/local/offline
```

The local generation comparison used llama.cpp build `b12858` and
`Qwen2.5-0.5B-Instruct` quantized as `Q4_K_M` (GGUF SHA-256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`). Both modes
used the same model as judge. Start the server with
`llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18088 -c 8192 -t 4 -np 1 --alias qwen2.5-0.5b-q4_k_m`.

```console
python -m eval.run --profile offline --sizes 256 --only 256-hybrid-rerank --case-ids q01 q03 q11 q14 q21 q23 q25 q26 q31 q33 q35 q39 --generation llm --provider llama --url http://127.0.0.1:18088 --model qwen2.5-0.5b-q4_k_m --judge-model qwen2.5-0.5b-q4_k_m --out results/local/synthesis
python -m eval.run --profile offline --sizes 256 --only 256-hybrid-rerank --case-ids q01 q03 q11 q14 q21 q23 q25 q26 q31 q33 q35 q39 --generation selection --provider llama --url http://127.0.0.1:18088 --model qwen2.5-0.5b-q4_k_m --judge-model qwen2.5-0.5b-q4_k_m --out results/local/selection
```

The default model-backed CLI uses the larger Ollama model in `.env.example`.
Use a separate judge model when measuring a deployment candidate and check a sample
of its labels against human review before drawing conclusions.
