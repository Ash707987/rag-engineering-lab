# Fictional benchmark corpus

Northbank Reserve is an original fictional operations library. Four handbooks contain
20 text-layer PDF pages. The corpus deliberately repeats workflow language and reuses
entities across manuals, with procedure facts placed at different offsets. Physical page
numbers start at 1. Regenerate the PDFs with `python tools/build_corpus.py`.

`benchmark.jsonl` contains 40 authored records: 24 factual, 8 multi-hop and 8 unanswerable.
Each answerable record contains an answer and one or more verbatim evidence spans
with an exact filename and page. The benchmark includes both within-page and cross-page
multi-hop examples. An unanswerable example shares domain vocabulary with the PDFs
but has a null answer and no evidence. Do not index the benchmark or the corpus JSON.

The compared configurations use these same items. Treat them as a small development
set and add a separate holdout before using the observed rankings as deployment criteria.
