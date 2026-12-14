"""Render reports/phase3/FINAL_REPORT.md as a submission-ready PDF.

Requires the optional dependency in requirements-phase3.txt (reportlab).
Usage: python scripts/phase3/build_final_report_pdf.py [--output PATH]
"""
import argparse
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reports/phase3/FINAL_REPORT.md"


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r"<font face='Courier' size='8'>\1</font>", text)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "reports/phase3/Adaptive_Energy_Management_Final_Report.pdf")
    args = parser.parse_args()
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, ListFlowable, ListItem, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body2", parent=styles["BodyText"], fontSize=10, leading=14,
                          spaceAfter=6, alignment=4)
    bullet = ParagraphStyle("bullet2", parent=body, leftIndent=14, spaceAfter=3)
    cell = ParagraphStyle("cell", parent=body, fontSize=7.5, leading=9.5, alignment=0)
    story, lines, i = [], SOURCE.read_text(encoding="utf-8").splitlines(), 0
    in_code = False
    while i < len(lines):
        line = lines[i].rstrip()
        i += 1
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not line.strip():
            continue
        image = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if image:
            path = (SOURCE.parent / image.group(2)).resolve()
            if path.exists():
                story += [Image(str(path), width=16 * cm, height=8 * cm, kind="proportional"),
                          Paragraph(f"<i>{html.escape(image.group(1))}</i>", bullet), Spacer(1, 6)]
            continue
        if line.startswith("|") and i < len(lines) and re.match(r"\|[\s:|-]+\|", lines[i]):
            rows = [[c.strip() for c in line.strip("|").split("|")]]
            i += 1
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            table = Table([[Paragraph(inline(c), cell) for c in row] for row in rows],
                          repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18796b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b9c4c0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef4f2")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story += [table, Spacer(1, 8)]
            continue
        if line.startswith("# "):
            story += [Spacer(1, 18), Paragraph(inline(line[2:]), styles["Title"]), Spacer(1, 6)]
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["Heading1"]))
        elif line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["Heading2"]))
        elif re.match(r"[-*] ", line) or re.match(r"\d+\. ", line):
            items = [re.sub(r"^([-*]|\d+\.) ", "", line)]
            while i < len(lines) and (re.match(r"[-*] ", lines[i]) or re.match(r"\d+\. ", lines[i])
                                      or lines[i].startswith("   ")):
                items.append(re.sub(r"^([-*]|\d+\.) ", "", lines[i].strip()))
                i += 1
            story.append(ListFlowable([ListItem(Paragraph(inline(x), bullet)) for x in items],
                                      bulletType="bullet", leftIndent=16))
        else:
            paragraph = [line]
            while i < len(lines) and lines[i].strip() and not re.match(
                    r"(#|\||[-*] |\d+\. |!\[|```)", lines[i]):
                paragraph.append(lines[i].strip())
                i += 1
            story.append(Paragraph(inline(" ".join(paragraph)), body))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#5a6b66"))
        canvas.drawString(2 * cm, 1.2 * cm,
                          "Adaptive Energy Management for Renewable Energy Systems - Final Report")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(args.output), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Adaptive Energy Management - Final Report").build(
        story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
