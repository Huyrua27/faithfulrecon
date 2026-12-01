"""Render the local literature report and its per-object paired depth figure."""

import argparse
from pathlib import Path
import re
from xml.sax.saxutils import escape


INK = "#1e3035"
TEAL = "#176861"
GRAY = "#48585c"


def chart(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    table = pd.read_csv(out / "contrasts.csv")
    cells = table[table.group == "combined"].pivot(
        index="scene", columns="region", values="depth_gain_mm"
    )
    fig, ax = plt.subplots(figsize=(7.6, 2.25))
    x = np.arange(len(cells))
    ax.axhline(0, color="#4c5c61", lw=0.8)
    ax.bar(x - 0.15, cells["full scan"], width=0.29, color="#146a66", label="Full scan", zorder=3)
    ax.bar(x + 0.15, cells["object"], width=0.29, color="#bf7240", label="Foreground", zorder=3)
    ax.set_xticks(x, [f"Scan {n}" for n in cells.index])
    ax.set_ylabel("Depth gain (mm)", fontsize=9)
    ax.tick_params(labelsize=8.5, length=0, pad=4)
    ax.spines[["top", "left", "right", "bottom"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6e4", lw=0.55)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 0.99),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=1.25,
        handletextpad=0.4,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.105, right=0.995, top=0.86, bottom=0.17)
    fig.savefig(out / "paired_chroma.png", dpi=210, facecolor="white")
    plt.close(fig)


def input_example(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    # Reuse the object and physical camera picked in the earlier shadow study.
    work = out.parents[1] / "work"
    sources = [
        ("Raw mixed light", work / "extension-base/scan105/mixed_raw"),
        ("Our capped model", work / "shadow-cap-runs/scan105/capped/original/input"),
        ("CHROMA", work / "chroma-exports/scan105/input"),
        ("Canonical photograph", work / "extension-base/scan105/canonical"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(8, 1.7))
    fig.subplots_adjust(left=0, right=1, top=0.84, bottom=0, wspace=0.035)
    for ax, (name, folder) in zip(axes, sources):
        with Image.open(folder / "images/007.png") as im:
            ax.imshow(im.convert("RGB"))
        ax.set_axis_off()
        ax.set_title(name, fontsize=9.5, pad=3)
    fig.savefig(out / "input_example.png", dpi=200, facecolor="white")
    plt.close(fig)


def markup(text):
    s = escape(text)
    s = re.sub(r" (↑|↓)", r"&#160;\1", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="#176861"><u>\1</u></link>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)


def paragraph(text, font="Body", size=11.8, leading=15.5, color=INK, align=0):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph

    return Paragraph(
        markup(text),
        ParagraphStyle(
            "_",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=colors.HexColor(color),
            alignment=align,
            splitLongWords=0,
        ),
    )


def metric_table(content, width):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT, TA_RIGHT
    from reportlab.platypus import Table, TableStyle

    rows = []
    for i, line in enumerate(content.splitlines()):
        if i == 1:
            continue
        cols = [s.strip() for s in line.strip("|").split("|")]
        rows.append(
            [
                paragraph(
                    s,
                    "BodyB" if i == 0 else "Body",
                    9.8 if i == 0 else 10.5,
                    11.4 if i == 0 else 13,
                    "#ffffff" if i == 0 else INK,
                    TA_LEFT if j == 0 else TA_RIGHT,
                )
                for j, s in enumerate(cols)
            ]
        )
    weights = [0.29, 0.15, 0.16, 0.18, 0.12, 0.10]
    if len(rows[0]) != len(weights):
        raise ValueError("Unexpected benchmark table layout")
    return Table(
        rows,
        colWidths=[width * w for w in weights],
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#284a4c")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#e7f1ee")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#ccd8d7")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        ),
    )


def render(out):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    for name, file in dict(
        Body="calibri", BodyB="calibrib", BodyI="calibrii", BodyBI="calibriz", Title="cambriab"
    ).items():
        pdfmetrics.registerFont(TTFont(name, f"C:/Windows/Fonts/{file}.ttf"))
    pdfmetrics.registerFontFamily(
        "Body", normal="Body", bold="BodyB", italic="BodyI", boldItalic="BodyBI"
    )
    width, height = A4
    left = 42
    area = width - 2 * left
    c = Canvas(str(out / "published_method_comparison.pdf"), pagesize=A4)
    c.setTitle("Photometric harmonization for 3DGS: comparison with published methods")
    docs = (out / "report.md").read_text(encoding="utf-8").strip().split("<!-- page -->")
    for num, page in enumerate(docs, 1):
        y = height - 39
        for block in page.strip().split("\n\n"):
            if block.startswith("!["):
                path = re.search(r"\]\(([^)]+)\)", block).group(1)
                from PIL import Image

                with Image.open(out / path) as raster:
                    h = area * raster.height / raster.width
                c.drawImage(str(out / path), left, y - h, width=area, height=h)
                y -= h + 3
                continue
            if block.startswith("# "):
                item, before, after = paragraph(block[2:], "Title", 22, 25), 0, 9
            elif block.startswith("## "):
                item, before, after = paragraph(block[3:], "BodyB", 14.5, 17, TEAL), 6, 3
            elif block.startswith("### "):
                item, before, after = paragraph(block[4:], "BodyB", 13.0, 16, TEAL), 8, 3
            elif block.startswith("|"):
                item, before, after = metric_table(block, area), 3, 5
            else:
                item, before, after = paragraph(block), 0, 5
            y -= before
            w, h = item.wrap(area, height)
            item.drawOn(c, left, y - h)
            y -= h + after
        if y < 37:
            raise ValueError(f"Page {num} content ends at {y:.1f} points")
        c.setStrokeColor(colors.HexColor("#c6d3d2"))
        c.line(left, 31, width - left, 31)
        c.setFillColor(colors.HexColor(GRAY))
        c.setFont("Body", 9)
        c.drawString(left, 18, "Photometric harmonization for sparse-view 3DGS")
        c.drawRightString(width - left, 18, f"{num} / {len(docs)}")
        c.showPage()
        print(f"Page {num}: bottom of content at {y:.0f} pt")
    c.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study_root", type=Path)
    p.add_argument("--stage", choices=["chart", "pdf"], default="pdf")
    args = p.parse_args()
    out = args.study_root / "outputs/published_comparison"
    if args.stage == "chart":
        chart(out)
        input_example(out)
    else:
        render(out)
