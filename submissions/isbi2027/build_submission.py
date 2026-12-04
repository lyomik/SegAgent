#!/usr/bin/env python3
"""Build the simulated IEEE ISBI 2027 one-page abstract and A0 poster.

Run from the repository root:

    PYTHONPATH=.pydeps .venv/bin/python submissions/isbi2027/build_submission.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".pydeps"))

import pymupdf
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    PageTemplate,
    Paragraph,
    Table,
    TableStyle,
)

OUT = Path(__file__).resolve().parent
TITLE = (
    "Locked Fusion of Two Attention-Specialized SegFormers "
    "for Lung Nodule Segmentation, with Case-Level Review"
)
AUTHOR = "Liyao"

INK = HexColor("#16332E")
INK_SOFT = HexColor("#24564C")
TEAL = HexColor("#1F6F62")
MIST = HexColor("#E7F2EE")
PANEL = HexColor("#F3F6F4")
PAPER = HexColor("#FFFFFF")
TEXT = HexColor("#1A2421")
MUTED = HexColor("#3E514C")
LINE = HexColor("#D3E0DB")
CREAM_ON_INK = HexColor("#F4EFE6")
HAZE = HexColor("#D7E7E2")


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_abstract(path: Path) -> None:
    page_w, page_h = letter
    left = 0.70 * inch
    right = 0.70 * inch
    top = 0.62 * inch
    bottom = 0.55 * inch
    gap = 0.24 * inch
    full_w = page_w - left - right
    col_w = (full_w - gap) / 2

    title_style = ParagraphStyle(
        "title",
        fontName="Times-Bold",
        fontSize=14,
        leading=16.5,
        alignment=TA_CENTER,
        textColor=INK,
        spaceAfter=4,
    )
    author_style = ParagraphStyle(
        "author",
        fontName="Times-Roman",
        fontSize=11,
        leading=13,
        alignment=TA_CENTER,
        textColor=TEXT,
        spaceAfter=1,
    )
    venue_style = ParagraphStyle(
        "venue",
        fontName="Times-Italic",
        fontSize=9,
        leading=11,
        alignment=TA_CENTER,
        textColor=MUTED,
        spaceAfter=2,
    )
    heading = ParagraphStyle(
        "heading",
        fontName="Times-Bold",
        fontSize=10,
        leading=12,
        alignment=TA_CENTER,
        textColor=INK,
        spaceBefore=5,
        spaceAfter=1,
    )
    body = ParagraphStyle(
        "body",
        fontName="Times-Roman",
        fontSize=10,
        leading=12,
        alignment=TA_JUSTIFY,
        textColor=TEXT,
        spaceAfter=1,
    )
    endnote = ParagraphStyle(
        "endnote",
        fontName="Times-Italic",
        fontSize=9,
        leading=11,
        alignment=TA_JUSTIFY,
        textColor=TEXT,
        spaceBefore=1,
        spaceAfter=1,
    )
    ref = ParagraphStyle(
        "ref",
        fontName="Times-Roman",
        fontSize=8.5,
        leading=10,
        alignment=TA_JUSTIFY,
        textColor=TEXT,
        leftIndent=11,
        firstLineIndent=-11,
        spaceAfter=1,
    )

    title_flow = [
        Paragraph(esc(TITLE), title_style),
        Paragraph(esc(AUTHOR), author_style),
        Paragraph(
            "IEEE ISBI 2027 one-page abstract, for poster presentation",
            venue_style,
        ),
    ]
    header_h = 2
    for flowable in title_flow:
        _, height = flowable.wrap(full_w, 400)
        header_h += height + flowable.getSpaceBefore() + flowable.getSpaceAfter()

    body_h = page_h - top - bottom - header_h
    frame_kwargs = dict(
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        showBoundary=0,
    )
    frames = [
        Frame(left, page_h - top - header_h, full_w, header_h, id="header", **frame_kwargs),
        Frame(left, bottom, col_w, body_h, id="left", **frame_kwargs),
        Frame(left + col_w + gap, bottom, col_w, body_h, id="right", **frame_kwargs),
    ]

    intro = (
        "Lung-nodule segmentation on a full CT volume changes with the attention "
        "module: a design that raises overlap can lower sensitivity. We measured "
        "the gain from four SegFormer experts under one patient-level protocol, and "
        "fixed whether a case-level agent should replace the fusion or only flag review."
    )
    methods = (
        "The images are public LIDC-IDRI CT scans. A nodule entered the positive "
        "class when its diameter was at least 3 mm and at least three radiologists "
        "accepted it. Contours were combined by 50 percent voxel consensus. Scans "
        "were oriented to RAS, resampled to 1 mm isotropic spacing, and clipped to "
        "-1000 to 400 HU. The split is by patient, stratified by nodule presence and "
        "nodule count, with seed 42. Weights, thresholds, and the agent policy were "
        "fixed on the validation split. The test split was not used."
    )
    methods_2 = (
        "The network is an axial-slice SegFormer MiT-B0, assembled back into the "
        "volume. Attention sits on the four encoder stages. The experts are the "
        "baseline, squeeze-and-excitation (SE), efficient channel attention (ECA), "
        "and coordinate attention (CA). Level 1 compares hard voting, the mean of "
        "the four probability maps, and a weighted mean on a 0.25 simplex, chosen "
        "by nonempty Dice, then sensitivity, then lower finite HD95. A voting tie "
        "uses the mean probability. Level 2 cascades on confidence, volume, component "
        "count, and pairwise Dice. The Level-3 agent may return only an existing "
        "source, a confidence, a review flag, and reason codes. It cannot read the "
        "reference mask. The locked policy returns the weighted mask on every case, "
        "keeps the review flags, and does not switch to SE when the experts disagree."
    )
    results = (
        "The validation split has 133 volumes, 90 of them nonempty. Nonempty Dice is "
        "0.1713 (baseline), 0.2344 (SE), 0.2091 (ECA), and 0.1533 (CA). Hard voting "
        "and the unweighted mean both reach 0.2454. The selected weights are 0, 0.5, "
        "0.5, and 0 for baseline, SE, ECA, and CA. That fusion reaches Dice 0.2733, "
        "sensitivity 0.4437, precision 0.2398, and HD95 177.20 mm. On small, medium, "
        "and large nodules (30 volumes each) its Dice is 0.0708, 0.2568, and 0.4922. "
    )
    results_b = (
        "The rule cascade, which rewrites high-disagreement cases to SE, scores Dice "
        "0.2703 and flags 35 of 133 volumes. Removing that rewrite restores Dice to "
        "0.2732, so the rewrite is not used. The locked agent therefore emits the "
        "weighted mask (Dice 0.2733) and retains those 35 review flags."
    )
    results_c = (
        "A retrospective oracle that uses the reference mask to pick the best of the seven candidates "
        "on each nonempty volume reaches Dice 0.2854. The weighted mean is already the "
        "unique best candidate on 51 of those 90 volumes. The gain over SE is "
        "0.0389 Dice, and the oracle adds only 0.0121 beyond that fusion. CA "
        "reaches the highest sensitivity, 0.5725, with the lowest Dice, 0.1533, "
        "so it stays in the panel at weight zero. Small-nodule Dice is 0.0708, "
        "against 0.4922 on large nodules, so the remaining errors are mostly "
        "misses. That is why HD95 stays near 177 mm."
    )
    conclusion = (
        "The gain sits between SE and ECA and is captured by an equal-weight mean. "
        "The agent adds a review list of 35 volumes and does not raise Dice. HD95 "
        "stays large because many nodules, especially small ones, are still missed. "
        "The policy is frozen. The test split has not been evaluated."
    )
    ethics = (
        "Compliance with ethical standards. LIDC-IDRI is a public de-identified "
        "collection. This study recruited no participants and acquired no new images."
    )
    conflict = "Conflict of interest. The authors declare no conflict of interest."
    references = [
        "[1] S. G. Armato III et al., \"The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI),\" Medical Physics, vol. 38, no. 2, pp. 915-931, 2011.",
        "[2] E. Xie et al., \"SegFormer: simple and efficient design for semantic segmentation with transformers,\" in Advances in Neural Information Processing Systems, 2021.",
        "[3] J. Hu, L. Shen, and G. Sun, \"Squeeze-and-excitation networks,\" in Proc. CVPR, 2018.",
        "[4] Q. Wang et al., \"ECA-Net: efficient channel attention for deep convolutional neural networks,\" in Proc. CVPR, 2020.",
        "[5] Q. Hou, D. Zhou, and J. Feng, \"Coordinate attention for efficient mobile network design,\" in Proc. CVPR, 2021.",
    ]

    sections = [
        (None, intro),
        ("1. Materials and methods", methods),
        (None, methods_2),
        ("2. Results", results),
        (None, results_b),
        (None, results_c),
        ("3. Conclusion", conclusion),
        (None, ethics),
        (None, conflict),
    ]
    body_story = []
    for heading_text, paragraph in sections:
        if heading_text:
            body_story.append(Paragraph(esc(heading_text), heading))
        para_style = endnote if paragraph.startswith("Compliance") or paragraph.startswith("Conflict") else body
        body_story.append(Paragraph(esc(paragraph), para_style))
    table_data = [
        ["Method", "Dice", "Sensitivity", "HD95 (mm)"],
        ["Baseline", "0.1713", "0.4475", "201.11"],
        ["SE", "0.2344", "0.3993", "185.48"],
        ["ECA", "0.2091", "0.4949", "188.65"],
        ["CA", "0.1533", "0.5725", "194.55"],
        ["Hard vote", "0.2454", "0.4816", "184.49"],
        ["Probability mean", "0.2454", "0.4814", "184.51"],
        ["Weighted SE+ECA", "0.2733", "0.4437", "177.20"],
        ["Rules v1", "0.2703", "0.4451", "177.00"],
        ["Oracle", "0.2854", "—", "—"],
    ]
    results_table = Table(
        table_data,
        colWidths=[col_w * 0.34, col_w * 0.18, col_w * 0.24, col_w * 0.24],
    )
    results_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                ("FONTNAME", (0, 7), (-1, 7), "Times-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("BACKGROUND", (0, 7), (-1, 7), MIST),
                ("TEXTCOLOR", (0, 8), (-1, 9), MUTED),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
                ("LINEBELOW", (0, 7), (-1, 7), 0.4, TEAL),
            ]
        )
    )
    caption = Paragraph("Table 1. Nonempty validation volumes, n = 90.", endnote)
    placed = False
    for index, flowable in enumerate(list(body_story)):
        if isinstance(flowable, Paragraph) and flowable.getPlainText().startswith("3. Conclusion"):
            body_story[index:index] = [caption, results_table]
            placed = True
            break
    if not placed:
        raise RuntimeError("Could not place Table 1 before the conclusion")
    body_story.append(Paragraph("References", heading))
    for item in references:
        body_story.append(Paragraph(esc(item), ref))
    measured = []
    for flowable in body_story:
        _, height = flowable.wrap(col_w, body_h)
        measured.append((flowable, height + flowable.getSpaceBefore() + flowable.getSpaceAfter()))
    best_index = 1
    best_gap = None
    for index in range(1, len(measured)):
        left_height = sum(height for _, height in measured[:index])
        right_height = sum(height for _, height in measured[index:])
        gap_height = abs(left_height - right_height)
        if best_gap is None or gap_height < best_gap:
            best_gap = gap_height
            best_index = index
    left_story = [flowable for flowable, _ in measured[:best_index]]
    right_story = [flowable for flowable, _ in measured[best_index:]]
    story = title_flow + [FrameBreak()] + left_story + [FrameBreak()] + right_story

    doc = BaseDocTemplate(
        str(path),
        pagesize=letter,
        title=TITLE,
        author=AUTHOR,
        subject="IEEE ISBI 2027 one-page poster abstract",
    )
    doc.addPageTemplates([PageTemplate(id="main", frames=frames)])
    doc.build(story)


def fit_lines(text: str, font: str, max_width: float, max_lines: int, max_size: int, min_size: int):
    words = text.split()
    chosen = []
    for size in range(max_size, min_size - 1, -1):
        lines: list[str] = []
        current = ""
        for word in words:
            trial = word if not current else f"{current} {word}"
            if pdfmetrics.stringWidth(trial, font, size) <= max_width:
                current = trial
            else:
                if not current:
                    lines.append(word)
                    current = ""
                else:
                    lines.append(current)
                    current = word
        if current:
            lines.append(current)
        chosen = lines
        if len(lines) <= max_lines and all(
            pdfmetrics.stringWidth(line, font, size) <= max_width + 0.5 for line in lines
        ):
            return size, lines
    raise RuntimeError(f"Could not fit text within {max_lines} lines: {text}")


def round_card(c: pdfcanvas.Canvas, x, y, w, h, fill: Color, radius: float = 12) -> None:
    c.setFillColor(fill)
    c.setStrokeColor(fill)
    c.roundRect(x, y, w, h, radius, fill=1, stroke=0)


class Block:
    def __init__(self, c: pdfcanvas.Canvas, x, y_top, w, h, pad=16):
        self.c = c
        self.x = x + pad
        self.w = w - 2 * pad
        self.y = y_top - pad
        self.bottom = y_top - h + pad

    def paragraph(self, text: str, style: ParagraphStyle, gap: float = 6) -> None:
        flowable = Paragraph(text, style)
        _, height = flowable.wrap(self.w, 4000)
        if self.y - height < self.bottom - 0.5:
            raise RuntimeError(
                f"Text overflows a poster block by {self.bottom - (self.y - height):.1f} pt: {text[:90]}"
            )
        flowable.drawOn(self.c, self.x, self.y - height)
        self.y -= height + gap

    def remaining(self) -> float:
        return self.y - self.bottom


def style(name, font, size, leading, color, align=TA_LEFT, after=0):
    return ParagraphStyle(
        name,
        fontName=font,
        fontSize=size,
        leading=leading,
        textColor=color,
        alignment=align,
        spaceAfter=after,
    )


def build_poster(path: Path) -> None:
    page_w = 1189 * mm
    page_h = 841 * mm
    c = pdfcanvas.Canvas(str(path), pagesize=(page_w, page_h))
    c.setTitle(TITLE)
    c.setAuthor(AUTHOR)
    c.setSubject("IEEE ISBI 2027 poster")
    c.setFillColor(PAPER)
    c.rect(0, 0, page_w, page_h, fill=1, stroke=0)

    margin = 16 * mm
    inner_w = page_w - 2 * margin
    header_h = 64 * mm
    flow_h = 50 * mm
    mid_h = 132 * mm
    chart_h = 280 * mm
    size_h = 56 * mm
    take_h = 54 * mm
    footer_h = 8 * mm
    occupied = (
        margin + header_h + flow_h + mid_h + chart_h + size_h + take_h + footer_h + margin
    )
    gap = (page_h - occupied) / 5
    if gap < 8 * mm:
        raise RuntimeError(f"Poster gap is too small: {gap:.1f} pt")

    cursor = page_h - margin
    header_top = cursor
    cursor -= header_h + gap
    flow_top = cursor
    cursor -= flow_h + gap
    mid_top = cursor
    cursor -= mid_h + gap
    chart_top = cursor
    cursor -= chart_h + gap
    size_top = cursor
    cursor -= size_h + gap
    take_top = cursor
    cursor -= take_h
    if cursor < margin + footer_h - 1:
        raise RuntimeError("Poster regions overlap the footer")

    round_card(c, margin, header_top - header_h, inner_w, header_h, INK, 14)
    title_w = inner_w - 28 * mm
    title_size, title_lines = fit_lines(TITLE, "Times-Bold", title_w, 2, 34, 26)
    c.setFillColor(white)
    c.setFont("Times-Bold", title_size)
    text_y = header_top - 16 * mm - title_size
    for line in title_lines:
        c.drawCentredString(page_w / 2, text_y, line)
        text_y -= title_size + 4
    c.setFillColor(CREAM_ON_INK)
    c.setFont("Times-Roman", 15)
    c.drawCentredString(
        page_w / 2,
        text_y - 8,
        f"{AUTHOR}    ·    IEEE ISBI 2027    ·    Lausanne, 25-28 May 2027",
    )
    c.setFillColor(HAZE)
    c.setFont("Times-Italic", 13)
    c.drawCentredString(
        page_w / 2,
        header_top - header_h + 8 * mm,
        "Equal-weight SE and ECA is the segmentation. The agent flags review and does not rewrite the mask.",
    )

    steps = [
        ("1", "Four experts", "Baseline, SE, ECA, and CA on one axial SegFormer MiT-B0."),
        ("2", "Fixed fusion", "Hard vote, probability mean, or a weighted mean."),
        ("3", "Rule cascade", "Confidence, volume, components, and pairwise Dice."),
        ("4", "Locked agent", "Keep the weighted mask. Flag 35 of 133 volumes."),
    ]
    step_w = (inner_w - 3 * gap) / 4
    for index, (number, label, detail) in enumerate(steps):
        x = margin + index * (step_w + gap)
        y = flow_top - flow_h
        round_card(c, x, y, step_w, flow_h, PANEL, 10)
        c.setFillColor(TEAL)
        radius = 11
        cx = x + 18 * mm
        cy = y + flow_h / 2
        c.circle(cx, cy, radius, fill=1, stroke=0)
        c.setFillColor(white)
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(cx, cy - 4, number)
        block = Block(c, x + 22 * mm, y + flow_h, step_w - 22 * mm, flow_h, pad=8)
        block.y -= 10
        block.paragraph(esc(label), style(f"s{index}h", "Helvetica-Bold", 15, 18, INK), gap=2)
        block.paragraph(esc(detail), style(f"s{index}b", "Helvetica", 12.5, 15.5, TEXT), gap=0)

    col_w = (inner_w - 2 * gap) / 3
    columns = []
    for index in range(3):
        x = margin + index * (col_w + gap)
        y = mid_top - mid_h
        fill = INK if index == 2 else PANEL
        round_card(c, x, y, col_w, mid_h, fill, 12)
        columns.append((x, y))

    left = Block(c, columns[0][0], mid_top, col_w, mid_h, pad=16)
    left.paragraph("Question", style("qh", "Helvetica-Bold", 18, 22, INK), gap=6)
    left.paragraph(
        "Does case-level arbitration improve full-volume nodule segmentation beyond a locked fusion of attention experts?",
        style("qb", "Times-Roman", 13.5, 17, TEXT),
        gap=10,
    )
    left.paragraph("Protocol", style("ph", "Helvetica-Bold", 18, 22, INK), gap=6)
    for item in [
        "LIDC-IDRI, split by patient. Validation: 133 volumes, 90 nonempty.",
        "Nodules of at least 3 mm, accepted by at least three readers, merged at 50 percent voxel consensus.",
        "1 mm isotropic spacing. HU clipped from -1000 to 400.",
        "Axial SegFormer MiT-B0. Attention on four encoder stages.",
        "Experts: baseline, SE, ECA, CA. The test split is held out.",
    ]:
        left.paragraph("·  " + esc(item), style("pi", "Times-Roman", 12.5, 16, TEXT), gap=4)

    center = Block(c, columns[1][0], mid_top, col_w, mid_h, pad=16)
    center.paragraph(
        "Nonempty validation volumes (n = 90)",
        style("th", "Helvetica-Bold", 16, 20, INK),
        gap=8,
    )
    rows = [
        ("Method", "Dice", "Sens.", "HD95", True, False),
        ("Baseline", "0.171", "0.448", "201 mm", False, False),
        ("SE", "0.234", "0.399", "185 mm", False, False),
        ("ECA", "0.209", "0.495", "189 mm", False, False),
        ("CA", "0.153", "0.573", "195 mm", False, False),
        ("Hard vote / mean", "0.245", "0.482", "184 mm", False, False),
        ("Weighted SE + ECA", "0.273", "0.444", "177 mm", False, True),
        ("Rules v1, not used", "0.270", "0.445", "177 mm", False, False),
        ("Oracle, uses labels", "0.285", "—", "—", False, False),
    ]
    table_top = center.y
    row_h = 18.2
    table_h = row_h * len(rows)
    if table_top - table_h < center.bottom:
        raise RuntimeError("Results table does not fit the center card")
    label_w = center.w * 0.46
    num_w = (center.w - label_w) / 3
    for row_index, (name, dice, sens, hd95, is_header, locked) in enumerate(rows):
        y = table_top - (row_index + 1) * row_h
        if locked:
            c.setFillColor(MIST)
            c.roundRect(center.x - 4, y - 2, center.w + 8, row_h, 4, fill=1, stroke=0)
        font = "Helvetica-Bold" if is_header or locked else "Helvetica"
        color = INK if is_header or locked else (MUTED if "not used" in name or name.startswith("Oracle") else TEXT)
        c.setFillColor(color)
        c.setFont(font, 11 if is_header else 11.5)
        c.drawString(center.x, y + 4, name)
        for value_index, value in enumerate((dice, sens, hd95)):
            c.drawRightString(center.x + label_w + (value_index + 1) * num_w, y + 4, value)
        if is_header:
            c.setStrokeColor(INK)
            c.setLineWidth(0.8)
            c.line(center.x, y - 1, center.x + center.w, y - 1)
    center.y = table_top - table_h - 8
    center.paragraph(
        "Weights are 0, 0.5, 0.5, and 0 for baseline, SE, ECA, and CA. The oracle sees the reference mask and is not an output of the agent.",
        style("tn", "Times-Italic", 10.5, 13.2, MUTED),
        gap=0,
    )

    right = Block(c, columns[2][0], mid_top, col_w, mid_h, pad=18)
    right.paragraph("LOCKED OUTPUT", style("kicker", "Helvetica-Bold", 12, 15, HAZE), gap=2)
    number_size = 58
    c.setFillColor(white)
    c.setFont("Times-Bold", number_size)
    number = "0.273"
    c.drawString(right.x, right.y - number_size, number)
    right.y -= number_size + 4
    right.paragraph("nonempty Dice", style("cap", "Times-Italic", 14, 17, CREAM_ON_INK), gap=12)
    facts = [
        ("+0.039", "versus the best single expert, SE at 0.234"),
        ("51 / 90", "nonempty volumes where this fusion is already the best candidate"),
        ("35", "volumes flagged for review, without changing the mask"),
    ]
    for big, caption in facts:
        right.paragraph(esc(big), style(f"f{big}", "Times-Bold", 22, 26, white), gap=1)
        right.paragraph(esc(caption), style(f"c{big}", "Times-Roman", 12, 15, HAZE), gap=8)

    round_card(c, margin, chart_top - chart_h, inner_w, chart_h, PANEL, 12)
    chart = Block(c, margin, chart_top, inner_w, chart_h, pad=18)
    chart.paragraph(
        "Nonempty Dice, same 90 volumes",
        style("ch", "Helvetica-Bold", 18, 22, INK),
        gap=2,
    )
    chart.paragraph(
        "The teal bar is the locked output. Rules v1 rewrote disagreements and was not used. The oracle sees the reference mask.",
        style("cs", "Times-Italic", 12, 15, MUTED),
        gap=8,
    )
    chart_rows = [
        ("Baseline", 0.1713, False),
        ("SE, best single expert", 0.2344, False),
        ("ECA", 0.2091, False),
        ("CA", 0.1533, False),
        ("Hard vote and probability mean", 0.2454, False),
        ("Weighted SE + ECA", 0.2733, True),
        ("Rules v1, not used", 0.2703, False),
        ("Oracle, uses labels", 0.2854, False),
    ]
    plot_top = chart.y
    plot_bottom = chart.bottom + 4
    slot = (plot_top - plot_bottom) / len(chart_rows)
    if slot < 22:
        raise RuntimeError("Dice chart rows are too short")
    name_w = 250
    value_w = 70
    bar_x = chart.x + name_w
    bar_max = chart.w - name_w - value_w
    bar_h = min(16, slot - 8)
    for index, (name, value, locked) in enumerate(chart_rows):
        slot_top = plot_top - index * slot
        bar_y = slot_top - slot / 2 - bar_h / 2
        if locked:
            c.setFillColor(MIST)
            c.roundRect(chart.x - 6, slot_top - slot + 2, chart.w + 12, slot - 4, 6, fill=1, stroke=0)
        c.setFillColor(INK if locked else TEXT)
        c.setFont("Helvetica-Bold" if locked else "Helvetica", 13)
        c.drawString(chart.x, bar_y + 2, name)
        c.setFillColor(HexColor("#E1EBE7"))
        c.roundRect(bar_x, bar_y, bar_max, bar_h, 5, fill=1, stroke=0)
        c.setFillColor(TEAL if locked else INK_SOFT)
        c.roundRect(bar_x, bar_y, max(6, bar_max * value / 0.32), bar_h, 5, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont("Times-Bold", 14)
        c.drawRightString(chart.x + chart.w, bar_y + 1, f"{value:.3f}")

    size_w = (inner_w - 2 * gap) / 3
    size_items = [
        ("Small", "0.071", "30 volumes"),
        ("Medium", "0.257", "30 volumes"),
        ("Large", "0.492", "30 volumes"),
    ]
    for index, (label, value, note) in enumerate(size_items):
        x = margin + index * (size_w + gap)
        y = size_top - size_h
        round_card(c, x, y, size_w, size_h, PANEL, 12)
        block = Block(c, x, size_top, size_w, size_h, pad=12)
        block.y -= 6
        block.paragraph(label, style(f"sz{index}", "Helvetica-Bold", 14, 17, MUTED), gap=0)
        c.setFillColor(INK)
        c.setFont("Times-Bold", 36)
        c.drawString(block.x, block.y - 40, value)
        block.y -= 46
        block.paragraph(
            note + "  ·  nonempty Dice of the locked fusion",
            style(f"sn{index}", "Times-Roman", 12, 15, MUTED),
            gap=0,
        )

    take_w = (inner_w - 2 * gap) / 3
    takes = [
        ("The segmentation", "Use SE and ECA at equal weight. Nonempty Dice moves from 0.234 for SE alone to 0.273."),
        ("The agent", "Its completed job is the review list. It does not replace the locked mask."),
        ("The ceiling", "Even an oracle that sees the labels reaches only 0.285, and the fusion is already best on 51 of 90 volumes."),
    ]
    for index, (heading_text, sentence) in enumerate(takes):
        x = margin + index * (take_w + gap)
        y = take_top - take_h
        round_card(c, x, y, take_w, take_h, MIST if index == 0 else PANEL, 12)
        block = Block(c, x, take_top, take_w, take_h, pad=12)
        block.y -= 4
        block.paragraph(esc(heading_text), style(f"th{index}", "Helvetica-Bold", 16, 19, INK), gap=4)
        block.paragraph(esc(sentence), style(f"tb{index}", "Times-Roman", 13, 17, TEXT), gap=0)

    c.setFillColor(MUTED)
    c.setFont("Times-Italic", 10)
    c.drawCentredString(
        page_w / 2,
        7.2 * mm,
        "Validation-locked weights and thresholds. Not a test-set result. No new patients: LIDC-IDRI public release. No conflict of interest.",
    )
    c.showPage()
    c.save()


def render_preview(pdf_path: Path, png_path: Path, dpi: int) -> int:
    document = pymupdf.open(pdf_path)
    if document.page_count != 1:
        raise RuntimeError(f"{pdf_path.name} has {document.page_count} pages, expected 1")
    page = document[0]
    page.get_pixmap(dpi=dpi, alpha=False).save(png_path)
    text = page.get_text("text")
    if "\ufffd" in text:
        raise RuntimeError(f"Replacement characters in {pdf_path.name}")
    document.close()
    return dpi


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    abstract = OUT / "ISBI2027_abstract.pdf"
    poster = OUT / "ISBI2027_poster.pdf"
    preview = OUT / "preview"
    preview.mkdir(exist_ok=True)
    build_abstract(abstract)
    build_poster(poster)
    render_preview(abstract, preview / "abstract.png", 140)
    render_preview(poster, preview / "poster.png", 40)
    print(abstract)
    print(poster)


if __name__ == "__main__":
    main()
