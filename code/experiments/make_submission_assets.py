"""生成 Applied Soft Computing 投稿附件：Highlights（docx）与图形摘要（png）。

运行：python -m experiments.make_submission_assets （在 code/ 目录下）
产物：paper/highlights.docx、paper/figs/graphical_abstract.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PAPER = Path(__file__).resolve().parents[2] / "paper"

HIGHLIGHTS = [
    "A closed-form bound propagates int8 scale factors into false-alarm drift",
    "A division-free integer rule keeps the false-alarm contract on the NPU graph",
    "Thresholds move across quantization configs with no data or re-calibration",
    "On Ascend 310B, false-alarm drift is 0.03-0.08 dex versus 2.56 dex unconverted",
    "Bit-exact reruns and 1.31x INT8 speedup with detection accuracy preserved",
]


def make_highlights():
    from docx import Document
    from docx.shared import Pt

    for h in HIGHLIGHTS:
        assert len(h) <= 85, (len(h), h)
    doc = Document()
    doc.add_heading("Highlights", level=1)
    doc.add_paragraph(
        "QCert: Making False-Alarm Guarantees Survive Integer Quantization "
        "for On-Board SAR Ship Detection"
    )
    for h in HIGHLIGHTS:
        doc.add_paragraph(h, style="List Bullet")
    for p in doc.paragraphs:
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
    out = PAPER / "highlights.docx"
    doc.save(out)
    print("highlights ->", out, [len(h) for h in HIGHLIGHTS])


def _box(ax, x, y, w, h, fc, ec, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))


def _arrow(ax, x0, x1, y, color="#444444"):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=22,
                                 lw=2.2, color=color))


def make_graphical_abstract():
    # Elsevier 规格：至少 531 x 1328 像素（高 x 宽）
    fig = plt.figure(figsize=(13.28, 5.31), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.28)
    ax.set_ylim(0, 5.31)
    ax.axis("off")

    ax.text(6.64, 5.0, "QCert: making false-alarm guarantees survive int8 quantization",
            ha="center", va="center", fontsize=17, fontweight="bold", color="#1a1a1a")

    # 左：问题
    _box(ax, 0.3, 1.55, 3.6, 3.0, "#fdecea", "#c0392b")
    ax.text(2.1, 4.2, "Problem", ha="center", fontsize=14, fontweight="bold", color="#c0392b")
    ax.text(2.1, 3.75, "Threshold calibrated\nin FP32", ha="center", va="center", fontsize=12.5)
    ax.add_patch(FancyArrowPatch((2.1, 3.3), (2.1, 2.95), arrowstyle="-|>",
                                 mutation_scale=18, lw=2, color="#c0392b"))
    ax.text(2.1, 2.7, "inference on an\nint8 NPU graph", ha="center", va="center", fontsize=12.5)
    ax.text(2.1, 1.95, "mAP barely moves,\nbut $P_{fa}$ drifts up\nto 2.56 dex (366x)",
            ha="center", va="center", fontsize=11.5, color="#c0392b")

    _arrow(ax, 4.0, 4.45, 3.05)

    # 中：方法
    _box(ax, 4.5, 1.55, 4.3, 3.0, "#eaf2fb", "#1f5fa8")
    ax.text(6.65, 4.2, "QCert", ha="center", fontsize=14, fontweight="bold", color="#1f5fa8")
    ax.text(6.65, 3.05,
            "Closed-form bound:\nper-layer scales $\\rightarrow$ $P_{fa}$ drift\n\n"
            "Division-free integer\ndecision rule on the graph\n\n"
            "Threshold transport from\ntwo scale tables only",
            ha="center", va="center", fontsize=11.5, linespacing=1.25)

    _arrow(ax, 8.9, 9.35, 3.05)

    # 右：结果
    _box(ax, 9.4, 1.55, 3.58, 3.0, "#eaf7ee", "#1e8449")
    ax.text(11.19, 4.2, "On-board results", ha="center", fontsize=14, fontweight="bold",
            color="#1e8449")
    ax.text(11.19, 3.0,
            "Atlas 200I DK A2 (Ascend 310B)\n\n"
            "$P_{fa}$ drift 0.03-0.08 dex\n"
            "bit-exact re-runs\n"
            "1.31x INT8 speed-up over FP16\n"
            "$P_d$ = 0.989, only -0.29 mAP",
            ha="center", va="center", fontsize=11.5, linespacing=1.35)

    ax.text(6.64, 0.75, "A decision threshold should live in the number domain where it is executed.",
            ha="center", va="center", fontsize=13, style="italic", color="#333333")

    out = PAPER / "figs" / "graphical_abstract.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print("graphical abstract ->", out)


if __name__ == "__main__":
    make_highlights()
    make_graphical_abstract()
