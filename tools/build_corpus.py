"""Render the fictional four-document benchmark from its reviewed JSON source."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#122C3A")
TEAL = colors.HexColor("#087668")
PAPER = colors.HexColor("#ECF4F1")
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.7, leading=12.5,
                      textColor=INK, alignment=TA_LEFT)
NOTE = ParagraphStyle("note", parent=BODY, fontName="Helvetica-Bold")
WORKFLOW = [
    ("Starting a new entry",
     "Begin a new entry by identifying the activity to which it belongs. Keep draft notes close "
     "to the point where they are collected, then transfer only the confirmed details into the "
     "active record. If different people describe the same activity, preserve the time and origin "
     "of each observation so a reviewer can resolve discrepancies. Leave the decision field open "
     "until the named owner has reviewed the record. Flag any detail whose origin is unknown."),
    ("Checking a handover",
     "Both parties review the same copy when a handover takes place. The receiving party reads "
     "back the identifiers that will be used to find the entry later. Keep notes about availability "
     "separate from confirmation that the work was completed. A colleague who was absent should be "
     "able to read the entry and see what happened, who accepted responsibility, and which questions "
     "still need a decision. Where the work is unfinished, include the reason."),
    ("Keeping records usable",
     "Use the shared form even if the first draft was made on paper. Transcribe observations in "
     "the order in which they occurred. Preserve a stable link between a correction and its first "
     "version so that downstream readers can check what changed. Reconcile the active list when a "
     "record is withdrawn, transferred, or replaced. Keep background material available for review "
     "and attach it to the appropriate entry instead of duplicating it across every open file."),
    ("Resolving an exception",
     "Start with the latest dated entry and compare it with the approved reference. If the records "
     "disagree, pause the affected activity and contact the person responsible for that workflow. "
     "Write enough detail for the next reviewer to distinguish an observation from an assumption. "
     "If the exception changes a planned action, tell the affected team and check that the latest "
     "information reached them. Close the exception after the decision is recorded and communicated."),
    ("Preparing for review",
     "Before review, check that recorded identifiers, dates, and owners match the supporting "
     "material. Remove unfinished draft notes from the working copy after retaining them in the "
     "review record. A page may contain both routine guidance and a rule that applies only to the "
     "activity described in its heading. Reviewers should carry the relevant section title into "
     "their notes so the rule can be located without reading unrelated material."),
    ("Reporting a correction",
     "Record what changed, which entry was affected, and how staff verified the new information. "
     "If copies have already been distributed, give the recipient a clear reference to the corrected "
     "version. Staff should be able to locate the prior wording during an investigation. Use the "
     "decision log to explain why a rule was applied in a particular case. Leave any outstanding "
     "verification work visible for the next shift."),
]


def paragraph(canvas: Canvas, y: float, text: str, style: ParagraphStyle = BODY) -> float:
    """Lay out a paragraph at a shared left edge and return the next baseline."""
    flow = Paragraph(escape(text), style)
    _, height = flow.wrap(497, 700)
    flow.drawOn(canvas, 49, y - height)
    return y - height - 7


def build() -> None:
    """Write a stable, one-topic-per-page PDF for each fictional handbook."""
    documents = json.loads((ROOT / "data/corpus.json").read_text(encoding="utf-8"))
    output = ROOT / "data/pdfs"
    output.mkdir(exist_ok=True)
    for doc_index, document in enumerate(documents):
        canvas = Canvas(str(output / document["file"]), pagesize=A4, invariant=1)
        canvas.setTitle(document["title"])
        canvas.setSubject("Fictional Northbank Reserve benchmark corpus")
        for index, page in enumerate(document["pages"], start=1):
            canvas.setFillColor(PAPER)
            canvas.rect(0, 722, A4[0], 120, fill=1, stroke=0)
            canvas.setFillColor(TEAL)
            canvas.setFont("Helvetica-Bold", 10)
            canvas.drawString(49, 801, "NORTHBANK RESERVE  /  OPERATIONS LIBRARY")
            canvas.setFillColor(INK)
            canvas.setFont("Helvetica-Bold", 25)
            canvas.drawString(49, 761, page["heading"])
            canvas.setFont("Helvetica", 11)
            canvas.drawString(49, 738, document["title"])
            y = paragraph(canvas, 698, page["background"])
            shift = (doc_index + index) % len(WORKFLOW)
            blocks = WORKFLOW[shift:] + WORKFLOW[:shift]
            fact_slot = (2 * index + doc_index) % 4
            for block_index, (heading, body) in enumerate(blocks):
                if block_index == fact_slot:
                    y = paragraph(canvas, y, "Operational rules", NOTE)
                    y = paragraph(canvas, y, " ".join(page["facts"]))
                y = paragraph(canvas, y, heading, NOTE)
                y = paragraph(canvas, y, body)
            if y < 55:
                raise ValueError(f"Page does not fit: {document['file']} {index}")
            canvas.setStrokeColor(TEAL)
            canvas.line(49, 52, 546, 52)
            canvas.setFont("Helvetica", 9)
            canvas.setFillColor(INK)
            canvas.drawString(49, 36, "FICTIONAL TRAINING MATERIAL")
            canvas.drawRightString(546, 36, f"{index} / {len(document['pages'])}")
            canvas.showPage()
        canvas.save()


if __name__ == "__main__":
    build()
