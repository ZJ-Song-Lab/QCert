"""Regenerate the two SSDD figures with Python 3 and Matplotlib.

Inputs are ../latex/qcert_zh/audit_detection.json for the INT8 probability
comparison and comparison_models.csv for the same-split desktop and board
measurements. The CSV leaves unreported desktop precision and latency blank.
The board's JSON records are cross-checked if the experiment tree is present.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
AUDITS = PAPER / "latex/qcert_zh"
RESULTS = PAPER.parent / "code/results"
BLUE, TEAL, ORANGE = "#346EA1", "#168277", "#C16A2E"
INK, MUTED, GUIDE = "#192F42", "#40586D", "#D8E1E8"
WIDTH = 155 / 25.4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def detection():
    data = read_json(AUDITS / "audit_detection.json")["SSDD"]
    assert data["n_scenes"] == 232
    obs = []
    for alpha in (0.001, 0.0001):
        cfar = data["cfar"][str(alpha)]
        assert cfar["n_tested"] == 75 and cfar["best"]["pfa"] <= 2*alpha
        for mode in ("global", "per_scene", "cfar"):
            if mode == "cfar":
                record = cfar["best"]
                ratio = record["pfa"] / alpha
            else:
                record = data["modes"][f"int8|{mode}|{alpha}"]
                assert record["n_meas"] == 648865
                ratio = record["n_fa"] / record["n_meas"] / alpha
            assert record["n_box"] == 546
            hit = record["n_hit"] / record["n_box"]
            assert math.isclose(record["pd"], hit)
            assert math.isclose(record["pfa_over_alpha"], ratio)
            obs.append((100*hit, ratio))
    return obs


def model_metrics():
    with (HERE / "comparison_models.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    desktop = [r for r in rows if r["platform"] == "desktop"]
    om = {r["precision"]: r for r in rows if r["platform"] == "board"}
    modes = ("FP16", "INT8")
    models = tuple(r["model"] for r in desktop)
    if (len(rows) != 7 or len(set(models)) != 5 or set(om) != set(modes)
            or any(r["model"] != "YOLO11n" for r in om.values())):
        raise ValueError("Expected five desktop models and two YOLO11n board precisions.")
    scores = [float(r["map50_percent"]) for r in desktop]
    board = [float(om[k]["map50_percent"]) for k in modes]
    latency = [float(om[k]["latency_ms"]) for k in modes]
    if not all(0 <= x <= 100 for x in scores + board) or not all(0 < t < math.inf for t in latency):
        raise ValueError("Check the mAP percentages and the board latencies in milliseconds.")
    if (RESULTS / "e0/map.json").exists():
        raw = read_json(RESULTS / "e0/map.json")
        # The note in the experiment record identifies fp32 as the FP16 OM.
        assert "FP16" in raw["note"]
        assert board == [round(raw[k]*100, 2) for k in ("fp32", "int8")]
    if (RESULTS / "e8/latency.json").exists():
        raw = read_json(RESULTS / "e8/latency.json")
        assert latency == [raw[k] for k in ("fp16", "int8")]
    return models, scores, board, latency


def style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                               "PingFang SC", "SimHei") if f in installed)
    latin = "Arial" if "Arial" in installed else "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": [latin, chinese, "DejaVu Sans"], "mathtext.fontset": "dejavusans",
        "font.size": 8.6, "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
        "xtick.labelsize": 8.2, "ytick.labelsize": 8.6, "axes.titlesize": 9.6,
        "axes.titleweight": "bold", "axes.titlepad": 6, "axes.axisbelow": True,
        "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
        "axes.edgecolor": "#8CA1B0", "axes.linewidth": 0.6, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
        "savefig.bbox": None, "xtick.major.size": 2.5, "ytick.major.size": 0,
    })


def panel(fig, pos, title, labels, levels, ticks, limits, ylim):
    ax = fig.add_axes(pos)
    ax.set_title(title, loc="left")
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.set_yticks(levels, labels)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="y", pad=5)
    ax.grid(axis="x", color=GUIDE, lw=0.55)
    return ax


def value(ax, x, y, text, left=False, offset=5):
    ax.annotate(text, (x, y), xytext=(-offset if left else offset, 0),
                textcoords="offset points", ha="right" if left else "left", va="center",
                fontsize=8.5, bbox={"pad": 0.12, "fc": "white", "ec": "none"})


def export(fig, stem):
    fig.savefig(HERE / (stem + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(HERE / (stem + ".png"), dpi=600)
    plt.close(fig)


def plot_detection(obs):
    fig = plt.figure(figsize=(WIDTH, 57 / 25.4))
    rows = (5.5, 4.5, 3.5, 2, 1, 0)
    names = ("INT8 全局", "INT8 逐图", "CA-CFAR（像素）") * 2
    colors = (BLUE, TEAL, ORANGE) * 2
    bounds = (-0.65, 6.15)
    a = panel(fig, [.267, .127, .355, .735], "(a)  框命中率（%）", names, rows,
              (0, 25, 50, 75, 100), (0, 120), bounds)
    b = panel(fig, [.674, .127, .305, .735], "(b)  实测与名义虚警率之比",
              [], [], [], (.2, 17), bounds)
    b.set_xscale("log")
    b.set_xticks([.2, .5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    b.xaxis.set_minor_locator(NullLocator())
    b.axvline(1, ls=(0, (3, 2.6)), color=MUTED, lw=.95)
    for y, alpha in [(4.5, "α = 10⁻³"), (1, "α = 10⁻⁴")]:
        a.text(.054, y, alpha,
               transform=mpl.transforms.blended_transform_factory(fig.transFigure, a.transData),
               ha="center", va="center", fontsize=9.1)
    for ax in (a, b):
        ax.axhline(2.75, xmin=-.73 if ax == a else -.17, color="#BDCCD7",
                   lw=.65, clip_on=False)
    for i, (y, (hit, ratio), color) in enumerate(zip(rows, obs, colors)):
        a.barh(y, hit, height=.52, color=color)
        value(a, hit, y, f"{hit:.2f}", offset=3)
        b.plot(ratio, y, marker=("o", "s", "D")[i % 3], ms=5.4, color=color)
        value(b, ratio, y, f"{ratio:.3f}", left=(.6 < ratio < 1 or ratio > 5), offset=6)
    export(fig, "comparison_ssdd")


def plot_models(names, scores, board, latency):
    fig = plt.figure(figsize=(WIDTH, 57 / 25.4))
    ticks = (96, 97, 98, 99)
    rows = (4, 3, 2, 1, 0)
    modes = ("FP16", "INT8")
    a = panel(fig, [.135, .127, .362, .735], "(a)  同划分复现  mAP₅₀（%）",
              names, rows, ticks, (95.75, 99.45), (-.6, 4.6))
    b = panel(fig, [.624, .632, .345, .23], "(b)  板端  mAP₅₀（%）",
              modes, (1, 0), ticks, (95.75, 99.45), (-.55, 1.55))
    c = panel(fig, [.624, .127, .345, .23], "(c)  板端平均推理时延（ms）",
              modes, (1, 0), (0, 10, 20, 30, 40, 50), (0, 56), (-.55, 1.55))
    for y, x in zip(rows, scores):
        a.hlines(y, *a.get_xlim(), lw=.55, colors="#DDE6EB", zorder=0)
        a.plot(x, y, marker="o", color=BLUE, ms=5.9)
        value(a, x, y, f"{x:.2f}", offset=6)
    for y, x, ms, color in zip((1, 0), board, latency, (BLUE, TEAL)):
        b.hlines(y, *b.get_xlim(), lw=.55, colors="#DDE6EB", zorder=0)
        b.plot(x, y, marker="o", color=color, ms=5.9)
        value(b, x, y, f"{x:.2f}", offset=6)
        c.barh(y, ms, height=.52, color=color)
        value(c, ms, y, f"{ms:.2f}", offset=4)
    export(fig, "comparison_models")


if __name__ == "__main__":
    style()
    plot_detection(detection())
    plot_models(*model_metrics())
