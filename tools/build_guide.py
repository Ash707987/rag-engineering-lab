"""Build the complete technical PDF from the current code and benchmark logs."""

import ast
import csv
import json
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Flowable, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
    Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = ROOT / "results"
INK = colors.HexColor("#172C3A")
MUTED = colors.HexColor("#4B6271")
ACCENT = colors.HexColor("#097970")
LINE = colors.HexColor("#CBDEDA")
PALE = colors.HexColor("#EEF6F4")
WHITE = colors.white
WIDTH = A4[0] - 96
STYLES = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=39, leading=43,
                            textColor=INK, spaceAfter=21),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=26, leading=30,
                         textColor=INK, spaceAfter=16),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, leading=17,
                         textColor=INK, spaceBefore=12, spaceAfter=5, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15,
                           textColor=INK, spaceAfter=9),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=9, leading=13,
                            textColor=MUTED, spaceAfter=7),
    "note": ParagraphStyle("note", fontName="Helvetica", fontSize=9, leading=12,
                           textColor=INK, spaceAfter=6),
    "label": ParagraphStyle("label", fontName="Helvetica-Bold", fontSize=9, leading=12,
                            textColor=ACCENT, spaceAfter=10),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.2, leading=10.2,
                           textColor=INK, spaceAfter=0),
}


class Bookmark(Flowable):
    """Add a named and indexed destination at the current page."""

    def __init__(self, key: str, title: str) -> None:
        super().__init__()
        self.key = key
        self.title = title
        self.width = self.height = 0

    def draw(self) -> None:
        self.canv.bookmarkPage(self.key)
        self.canv.addOutlineEntry(self.title, self.key, level=0, closed=False)


def paragraph(text: str, role: str = "body") -> Paragraph:
    return Paragraph(text, STYLES[role])


def chrome(canvas, doc) -> None:
    """Draw page rules, running title and page number outside the text frame."""
    canvas.saveState()
    canvas.setFillColor(ACCENT)
    canvas.rect(0, A4[1] - 6, A4[0], 6, fill=1, stroke=0)
    canvas.setStrokeColor(LINE)
    canvas.line(48, 45, A4[0] - 48, 45)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(48, 31, "RAG ENGINEERING LAB  /  TECHNICAL GUIDE")
    canvas.drawRightString(A4[0] - 48, 31, str(doc.page))
    canvas.restoreState()


def section(story: list, key: str, title: str, kicker: str) -> None:
    story.extend([PageBreak(), Bookmark(key, title), paragraph(kicker, "label"), paragraph(title, "h1")])


def topic(story: list, title: str, text: str) -> None:
    story.extend([paragraph(title, "h2"), paragraph(text)])


def architecture() -> Drawing:
    draw = Drawing(WIDTH - 12, 265)
    labels = [
        (0, 204, "PDF pages", "file + physical page"),
        (170, 204, "Token windows", "size and overlap"),
        (340, 204, "FAISS snapshot", "vectors + provenance"),
        (0, 106, "Question", "same CLI and evaluator"),
        (170, 106, "Retrieve and rank", "dense / BM25 / cross-encoder"),
        (340, 106, "Grounded answer", "claim IDs to file and page"),
        (0, 8, "Benchmark cases", "questions + annotated spans"),
        (170, 8, "Evaluator", "evidence metrics and judge"),
        (340, 8, "Run artifacts", "questions, CSV and manifest"),
    ]
    for x, y, title, desc in labels:
        draw.add(Rect(x, y, 144, 55, rx=7, ry=7, fillColor=PALE, strokeColor=LINE))
        draw.add(String(x + 10, y + 33, title, fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
        draw.add(String(x + 10, y + 16, desc, fontName="Helvetica", fontSize=8.1, fillColor=MUTED))
    for x, y in ((144, 231), (314, 231), (144, 134), (314, 134), (144, 36), (314, 36)):
        draw.add(Line(x, y, x + 22, y, strokeColor=ACCENT))
        draw.add(Line(x + 18, y + 3, x + 22, y, strokeColor=ACCENT))
        draw.add(Line(x + 18, y - 3, x + 22, y, strokeColor=ACCENT))
    for upper, middle, lower in ((204, 184, 164), (106, 86, 66)):
        draw.add(Line(412, upper, 412, middle, strokeColor=ACCENT))
        draw.add(Line(412, middle, 242, middle, strokeColor=ACCENT))
        draw.add(Line(242, middle, 242, lower, strokeColor=ACCENT))
        draw.add(Line(238, lower + 4, 242, lower, strokeColor=ACCENT))
        draw.add(Line(246, lower + 4, 242, lower, strokeColor=ACCENT))
    return draw


def overview(story: list, files: list[str]) -> None:
    story.extend([
        Bookmark("cover", "RAG Engineering Guide"), Spacer(1, 86),
        paragraph("TECHNICAL FIELD GUIDE", "label"),
        paragraph("RAG Engineering<br/>Lab", "title"),
        paragraph("Build, measure and inspect a citation-grounded system for PDF question answering."),
        Spacer(1, 11),
        paragraph("Python / FAISS / MiniLM / local LLM / controlled evaluation", "small"),
        Spacer(1, 62),
        paragraph("Northbank Reserve benchmark", "h2"),
        paragraph("Four fictional handbooks, 20 PDF pages and 40 annotated questions. Each "
                  "answerable question is linked to the exact phrases and physical pages needed to answer it."),
        paragraph("Includes complete, numbered source listings for src/ and eval/.", "small"),
    ])
    section(story, "map", "Reading map", "CONTENTS")
    for key, title, description in [
        ("arch", "System architecture", "Follow a PDF through indexing and follow a question through citation rendering."),
        ("retrieval", "Retrieval mechanics", "Understand token windows, vector norms, BM25, fusion and reranking."),
        ("grounding", "Grounded generation", "Inspect the claim schema, refusal rules and evaluation boundary."),
        ("metrics", "Benchmark and metrics", "Reproduce the matrix and read quality, latency and usage fields."),
        ("runbook", "Run the project", "Build and query a local snapshot and rerun the experiments."),
        ("experiments", "Experiment results", "Compare measured configurations and deployment trade-offs."),
    ]:
        story.append(paragraph(f'<link href="#{key}" color="#097970"><b>{title}</b></link><br/>{description}'))
    story.append(paragraph("Complete source walkthrough", "h2"))
    for index, file in enumerate(files):
        story.append(paragraph(f'<link href="#file{index}" color="#097970">{escape(file)}</link>', "small"))
    section(story, "arch", "System architecture", "DESIGN")
    story.append(architecture())
    topic(story, "Index creation", "The CLI extracts text across the input directory in deterministic filename and "
          "page order. Each page is split into overlapping token windows. MiniLM encodes those windows into a "
          "normalized vector per stored chunk. The snapshot combines chunk text, file names, physical page numbers, "
          "embedding identity and FAISS bytes in one locally managed archive.")
    topic(story, "Question answering", "The query uses the same embedding function as the chunks. Dense or hybrid "
          "search returns a candidate pool, optional reranking reorders that pool, and top-k determines which excerpts "
          "the model sees. The model returns statements with chunk IDs. The application resolves IDs into citations.")
    topic(story, "Evaluation", "The runner validates gold evidence against PDF text, then calls the exact same "
          "retriever. It records ordered chunk provenance, evidence matches, answer behavior, timing and provider usage "
          "for each question. The aggregate CSV keeps separate rows for factual, multi-hop and unanswerable questions.")
    topic(story, "Why FAISS", "IndexFlatIP gives exact similarity for normalized vectors and persists with no service "
          "or training job. This keeps search behavior understandable on a small shared corpus. Each query still "
          "scans the full matrix. Larger or concurrent deployments should benchmark a trained ANN index or a managed "
          "store against this exact baseline and take responsibility for versioning, isolation and index lifecycle.")
    section(story, "retrieval", "Retrieval mechanics", "CONCEPTS")
    topic(story, "Chunk size and overlap", "A chunk is the unit returned by retrieval. Smaller windows can isolate a "
          "detail but can separate it from a qualifier. Bigger windows retain more local context and can blur its "
          "embedding. A 48-token overlap recovers some boundary cases and increases storage and repeated context. "
          "The splitter never merges two PDF pages. Model-profile sizes use cl100k_base BPE tokens.")
    topic(story, "Embeddings and cosine", "An embedding maps text into a vector. The 384-dimensional MiniLM bi-encoder "
          "can place related text near a question without exact keyword overlap. For unit L2-normalized vectors, "
          "the dot product equals cosine similarity. MiniLM receives its native-length windows and their mean is "
          "normalized again. Mean pooling covers a long chunk while potentially diluting a narrow fact.")
    topic(story, "BM25 and hybrid search", "BM25 rewards rare shared terms and saturates term frequency. It also "
          "normalizes for passage length. It helps when an exact field code or identifier matters. Reciprocal "
          "rank fusion adds 1/(60 + rank) for each candidate's appearances in the dense and lexical lists. Agreement "
          "can lift a candidate, and an important result exclusive to either list can still enter the pool.")
    topic(story, "Cross-encoder reranking", "MiniLM's cross-encoder receives the question and passage together "
          "so token-level interactions affect a single relevance score. Candidate limits bound this extra work. "
          "Long passages are scored across model windows. The best window supplies the passage score. A reranker "
          "can reorder only the passages it receives, so the first stage still determines its recall ceiling.")
    topic(story, "Offline baseline", "Signed word and bigram hashing is a deterministic dense-array baseline "
          "with lexical features. Its optional sentence-coverage reranker and whitespace tokenizer run without "
          "model downloads. Its quality and timing describe that independent profile.")
    section(story, "grounding", "Grounded generation", "CONCEPTS")
    topic(story, "Prompt and structured response", "The system prompt permits only the evidence supplied in the "
          "request. Each excerpt has an integer ID. The model emits a short list of claims with source IDs, or an "
          "empty list if any requested part lacks support. Ollama and llama.cpp accept separate system and user "
          "roles and a JSON schema describing that output.")
    topic(story, "Citation validation", "For each claim, the model returns a source ID and a verbatim quote. "
          "The application accepts an ID only if the quote occurs in its excerpt. IDs map to the stored PDF "
          "filename and physical page, for example <b>[Water_Lab.pdf, p. 1]</b>. The quote check establishes "
          "provenance. The judge or a reviewer checks whether the cited text entails the claim.")
    topic(story, "Evidence selection", "An alternative mode asks the model to choose among up to eight exact "
          "sentences from the retrieved chunks. The application emits their original text and citations. "
          "This restricts which facts the model can express and reduces the prompt and output budgets. "
          "Selected excerpts must cover half the query content words. Lexical shortlisting and this "
          "coverage check can reject legitimate paraphrases.")
    topic(story, "Refusals and operational limits", "A valid answer can still contain a weak inference. Monitor "
          "unsupported answers and unanswerable refusal rate alongside answer coverage. Text-only PDFs work "
          "directly. Scanned files need OCR before ingestion. Extraction flattens reading order and may need a "
          "layout-aware preprocessor for complex tables. Only deserialize indexes built in a trusted workspace.")
    topic(story, "Production operating boundary", "This CLI is a single-workspace reference implementation. "
          "Serving accounts needs access control, isolated indexes, corpus revision tracking, request limits, "
          "observability and redaction. Rebuild the snapshot whenever PDFs or embedding settings change. "
          "When expanding k or chunk size, check the serving model's input capacity and response reserve.")
    section(story, "metrics", "Benchmark and metrics", "MEASUREMENT")
    topic(story, "Experimental design", "Run a 3 x 2 x 2 factorial design with sizes 256, 512 and 1024, dense "
          "or hybrid search, and reranking disabled or enabled. Hold overlap at 48 tokens, candidates at 12 "
          "and context at four chunks. Repeat every configuration over the same 40 questions. Treat them as "
          "development items, with 24 factual, 8 multi-hop and 8 deliberately unanswerable questions.")
    topic(story, "Context precision, recall, hit rate and MRR", "At each rank, mark a gain when that chunk "
          "contains an as-yet unseen gold evidence span on the right page. Context precision averages precision "
          "at ranks with a gain. Context recall is the proportion of required spans found. Hit rate asks whether "
          "any span was found, and reciprocal rank is 1 divided by the first gain's rank. Page recall ignores the "
          "text within a correct page. The retrieval denominator excludes unanswerable rows.")
    topic(story, "Faithfulness and answer relevancy", "The custom judge grades each claim against its own citations. "
          "Faithfulness is the supported-claim fraction and is undefined on refusals. Relevancy is scored against "
          "question and reference on a 0, 0.5, 1 rubric. An appropriate out-of-scope refusal receives relevance 1. "
          "The extractive benchmark substitutes literal support and reference-span coverage. A high support "
          "score for extracts can coexist with irrelevant or incomplete answers.")
    topic(story, "Relationship to Ragas", "Ragas faithfulness measures claim entailment with retrieved context. "
          "Its answer relevancy compares the original question embedding with embeddings of questions "
          "generated from the response. This project takes inspiration from those concepts and implements "
          "a different reference-aided judge and exact-span retrieval scoring. The resulting values "
          "should be compared within each run and metric definition.")
    topic(story, "Latency and cost", "Warm retrieval p95 includes query encoding, candidate lookup, fusion and "
          "reranking if enabled. Generation latency excludes evaluation. Token usage comes from the provider and "
          "excludes the judge. Local runs incur compute and setup costs with no metered model API charges.")
    section(story, "runbook", "Run the project", "REPRODUCTION")
    topic(story, "Build and query a snapshot", "Use Python 3.10 or newer in an activated virtual environment "
          "and start Ollama. Run these commands from the repository root. The first ingestion downloads "
          "the pinned encoder and BPE vocabulary. Running with reranking also downloads the cross-encoder.")
    story.extend([Preformatted(
        "python -m pip install -r requirements.txt\n"
        "ollama pull qwen2.5:3b\n"
        "python -m src.cli ingest data/pdfs --size 512 --overlap 48\n"
        'python -m src.cli ask "What is the binocular loan deposit?" --rerank',
        STYLES["code"]), Spacer(1, 8)])
    topic(story, "Run the factorial benchmark", "The default sweep evaluates all dimensions with an "
          "extractive generation control. A separate LLM run holds retrieval fixed, measures generation "
          "tokens and uses a judge. Use the case IDs and llama.cpp command in results/README.md to "
          "replicate the smaller local generation comparison exactly.")
    story.extend([Preformatted(
        "python -m eval.run --out results/local/retrieval\n"
        "ollama pull qwen2.5:7b\n"
        "python -m eval.run --only 256-hybrid-rerank --generation llm --out results/local/generation",
        STYLES["code"]), Spacer(1, 8)])
    topic(story, "Inspect a disagreement", "Begin with the per-question JSONL. Compare the reference spans, "
          "retrieved page and token offsets, generated claims and grade. Verify the actual PDF before "
          "deciding whether the issue belongs to parsing, retrieval, generation or judging.")


def all_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["slice"] == "all"]


def result_table(headers: list[str], rows: list[list[str]], widths: list[float]) -> Table:
    story = [headers, *rows]
    table = Table(story, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINE),
    ]))
    return table


def display(row: dict[str, str], field: str, precision: int = 3) -> str:
    value = row.get(field)
    return f"{float(value):.{precision}f}" if value else "n/a"


def experiments(story: list) -> None:
    section(story, "experiments", "Experiment results", "MEASURED RETRIEVAL")
    section_data = json.loads((DOCS / "findings.json").read_text(encoding="utf-8"))
    for index, run in enumerate(section_data["runs"]):
        if index:
            section(story, f"experiment{index}", run["title"], run["kicker"])
        else:
            story.append(paragraph(run["title"], "h2"))
        story.append(paragraph(run["description"]))
        rows = all_rows(RESULTS / run["folder"] / "summary.csv")
        if run["kind"] == "retrieval":
            columns = ["Configuration", "Prec.", "Recall", "Hit", "MRR", "p95 ms", "Words"]
            data = [[row["config"], *(display(row, key) for key in
                    ("context_precision", "context_recall", "hit", "reciprocal_rank")),
                    display(row, "p95_retrieval_ms", 1), display(row, "context_words", 0)] for row in rows]
            story.append(result_table(columns, data, [147, 51, 51, 46, 47, 64, 68]))
        else:
            columns = ["Configuration", "Faith.", "Rel.", "Ans.", "Ref.", "Gen p95", "In / out"]
            data = [[row["config"], *(display(row, key) for key in
                    ("faithfulness", "answer_relevancy", "answerable_answered", "unanswerable_refused")),
                     display(row, "p95_generation_ms", 0),
                     display(row, "input_tokens", 0) + " / " + display(row, "output_tokens", 0)]
                    for row in rows]
            story.append(result_table(columns, data, [145, 49, 49, 49, 49, 60, 73]))
        story.append(Spacer(1, 12))
        for title, body in run["analysis"]:
            topic(story, escape(title), escape(body))
    section(story, "discussion", "Interpreting the results", "ENGINEERING TRADE-OFFS")
    for title, body in section_data["discussion"]:
        topic(story, escape(title), escape(body))
    story.append(paragraph("Technical references", "h2"))
    for title, url in [
        ("FAISS indexes", "https://github.com/facebookresearch/faiss/wiki/Faiss-indexes"),
        ("MiniLM bi-encoder", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"),
        ("MS MARCO cross-encoder", "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2"),
        ("Ragas faithfulness", "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/"),
        ("Ragas answer relevancy", "https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/"),
    ]:
        story.append(paragraph(f'<link href="{url}" color="#097970">{title}</link>', "small"))


def locate(lines: list[str], anchors: list[list[str]]) -> dict[int, str]:
    """Locate anchors in source order and fail the build if the prose has drifted."""
    result = {}
    start = 0
    for anchor, description in anchors:
        for index in range(start, len(lines)):
            if lines[index].lstrip().startswith(anchor):
                result[index] = description
                start = index + 1
                break
        else:
            raise ValueError(f"Missing or out-of-order walkthrough anchor: {anchor}")
    return result


def code_window(lines: list[str], start: int, stop: int) -> Preformatted:
    numbered = []
    for index in range(start, stop):
        wrapped = textwrap.wrap(lines[index], width=89, replace_whitespace=False,
                                drop_whitespace=False, subsequent_indent="  ") or [""]
        numbered.append(f"{index + 1:03d}  {wrapped[0]}")
        numbered.extend(f"  >  {line}" for line in wrapped[1:])
    return Preformatted("\n".join(numbered), STYLES["code"])


def walkthrough(story: list, notes: dict[str, list[list[str]]]) -> None:
    """Include every source line and put the relevant commentary on its listing page."""
    expected = {path.relative_to(ROOT).as_posix() for folder in ("src", "eval")
                for path in (ROOT / folder).rglob("*.py")}
    if expected != set(notes):
        raise ValueError("Guide notes must cover every Python file in src/ and eval/")
    previous_length = 0
    for index, (file, anchors) in enumerate(notes.items()):
        lines = (ROOT / file).read_text(encoding="utf-8").splitlines()
        annotated = locate(lines, anchors)
        functions = {node.lineno - 1 for node in ast.walk(ast.parse("\n".join(lines)))
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if functions - annotated.keys():
            raise ValueError(f"Missing function walkthroughs in {file}: {functions - annotated.keys()}")
        start = 0
        while start < len(lines):
            stop = min(start + (29 if start == 0 and previous_length == 1 else 40), len(lines))
            while sum(start <= line < stop for line in annotated) > 7:
                stop -= 1
            if 0 < len(lines) - stop < 12:
                stop = len(lines) - 12
            if start or previous_length != 1:
                story.append(PageBreak())
            if start == 0:
                story.append(Bookmark(f"file{index}", file))
            story.extend([paragraph("SOURCE WALKTHROUGH", "label"), paragraph(escape(file), "h1"),
                          paragraph(f"Lines {start + 1:03d}-{stop:03d} of {len(lines):03d}", "small")])
            code = Table([[code_window(lines, start, stop)]], colWidths=[WIDTH - 12])
            code.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), PALE),
                ("BOX", (0, 0), (-1, -1), 0.4, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]))
            story.extend([code, Spacer(1, 9)])
            commentary = [paragraph(f'<font color="#097970"><b>L{line + 1:03d}</b></font>  '
                                    f"{escape(annotated[line])}", "note")
                          for line in range(start, stop) if line in annotated]
            if commentary:
                story.append(KeepTogether(commentary))
            start = stop
        previous_length = len(lines)


def build() -> None:
    notes = json.loads((DOCS / "guide_notes.json").read_text(encoding="utf-8"))
    story = []
    overview(story, list(notes))
    experiments(story)
    walkthrough(story, notes)
    doc = SimpleDocTemplate(str(DOCS / "RAG_Engineering_Guide.pdf"), pagesize=A4,
                            leftMargin=48, rightMargin=48, topMargin=45, bottomMargin=58,
                            title="RAG Engineering Guide", author="RAG Engineering Lab")
    doc.build(story, onFirstPage=chrome, onLaterPages=chrome)


if __name__ == "__main__":
    build()
