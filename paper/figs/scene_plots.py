"""Rebuild SSDD INT8 scene plots. Run python -B paper/figs/scene_plots.py.

Inputs: audit_load.py's frame table, the original scene partition, board NPZ
outputs and SSDD images. c is the fraction of all 8400 cells selected. Boxes
are annotations. Candidate points come from the INT8 probability field.
"""
from pathlib import Path
import csv
import json
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "code"))
from qcert.pfa_eval import cell_centers

BLUE, ORANGE, INK, FAINT = "#2076A4", "#C9501E", "#183044", "#647786"
GROUPS = ("nearshore", "offshore")
LABELS = ("近岸", "远洋")
COLORS = (ORANGE, BLUE)
NC, ALPHA = 8400, 1e-3
available = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN",
                        "SimHei", "PingFang SC") if f in available)
mpl.rcParams.update({
    "font.family": FONT, "font.size": 9.5, "axes.titleweight": "bold",
    "axes.titlesize": 10.5, "axes.labelsize": 9.5, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#8497A2", "axes.linewidth": .7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "mathtext.fontset": "stixsans", "legend.fontsize": 9,
    "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": False,
})


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set(r["stem"] for r in rows)) == 232
    return {r["stem"]: r for r in rows}


rows = read(OUT.parent / "latex/qcert_zh/load_frames.csv")
partition = read(ROOT / "code/results/e7/e7_scene_type.csv")
ids = sorted(rows)
assert set(ids) == set(partition)
assert all(partition[k]["scene_type"] == rows[k]["scene_type"] for k in ids)
assert rows["000249"]["scene_type"] == GROUPS[0]
coast = np.array([float(partition[k]["coast_score"]) for k in ids])
groups = np.array([rows[k]["scene_type"] for k in ids])
texture = np.array([rows[k]["texture"] for k in ids])
counts = np.array([int(rows[k]["int8_global_candidates"]) for k in ids])
fixed = np.array([int(rows[k]["int8_per_frame_candidates"]) for k in ids])
masks = [groups == g for g in GROUPS]
ratios = counts / (NC * ALPHA)
per_image = fixed / (NC * ALPHA)
cut = coast[masks[0]].min()
assert np.array_equal(coast >= cut, masks[0])
assert [m.sum() for m in masks] == [40, 192]
assert [int((ratios[m] > 2).sum()) for m in masks] == [8, 19]
assert (counts.sum(), fixed.sum()) == (1946, 2087)
assert np.allclose([np.quantile(counts[m], .9) for m in masks], [20.5, 15.9])
assert np.array_equal(np.sort(fixed), [8] + [9] * 231)


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def panel(ax, title):
    ax.set_title(title, pad=8, loc="left")
    ax.grid(axis="y", color="#DEE6EB", lw=.55)


def overview():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(9.2, 2.88),
                                  gridspec_kw={"width_ratios": [1.67, .96, 1.02]})
    fig.subplots_adjust(left=.06, right=.99, top=.82, bottom=.19, wspace=.43)
    panel(a, "(a)  全局阈值下的候选占比")
    for i in (1, 0):
        m = masks[i]
        a.scatter(np.arange(1, 233)[m], ratios[m], s=15 if i else 24, marker="o" if i else "^",
                  fc=COLORS[i], alpha=.85, ec="white", lw=.3, zorder=3)
    a.axhline(2, color=FAINT, dashes=(4, 3), lw=.95)
    a.set(xlim=(-3, 236), ylim=(-.23, 8.5), xticks=[1, 50, 100, 150, 200, 232],
          yticks=[0, 2, 4, 6, 8], xlabel="图像序号", ylabel=r"全图候选占比 $c/\alpha$")
    handles = [Line2D([], [], marker=s, ls="", ms=6, color=k)
               for k, s in zip(COLORS, ("^", "o"))]
    a.legend(handles, [f"{l}（{int(m.sum())} 幅）" for l, m in zip(LABELS, masks)],
             loc="upper left", borderaxespad=.08, handletextpad=.35, handlelength=1,
             fontsize=8.3)
    panel(b, "(b)  候选数分布")
    for i, m in enumerate(masks):
        v, col = counts[m], COLORS[i]
        b.boxplot(v, positions=[i], widths=.48, patch_artist=True,
                  boxprops=dict(fc=mpl.colors.to_rgba(col, .15), ec=col, lw=1),
                  whiskerprops=dict(color=col), capprops=dict(color=col),
                  medianprops=dict(color=col, lw=1.7),
                  flierprops=dict(marker="o", ms=3.2, mec=col, mew=.8, mfc="white"))
        q = np.quantile(v, .9)
        b.scatter(i+.31, q, s=14, marker="D", color=col, zorder=4)
        b.text(i+.32, q+4, f"{q:.1f}", ha="center", fontsize=8.5, color=col)
    b.set(xlim=(-.48, 1.69), ylim=(-2, 71), yticks=[0, 20, 40, 60], ylabel="候选数")
    b.set_xticks([0, 1], LABELS)
    b.legend([Line2D([], [], marker="D", color=FAINT, ls="", ms=4)], ["P90"],
             loc="upper left", handlelength=.85, handletextpad=.42, borderaxespad=.15)
    panel(c, "(c)  纹理分组构成")
    for i, k in enumerate(COLORS):
        vals = [int(np.count_nonzero(masks[i] & (texture == t))) for t in ("calm", "medium", "rough")]
        bars = c.bar(np.arange(3)+(i-.5)*.38, vals, width=.34, color=k, alpha=.92)
        c.bar_label(bars, padding=2, fontsize=8.4, color=k)
    c.set(ylim=(0, 165), yticks=[0, 50, 100, 150], ylabel="图像数", xlabel="纹理强度")
    c.set_xticks(range(3), ["低", "中", "高"])
    save(fig, "scene_ratio")


def ecdf():
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.25))
    fig.subplots_adjust(left=.09, right=.98, top=.925, bottom=.1, wspace=.29, hspace=.7)
    a, b, c, d = axes.flat
    for ax, values, title, limits, axisname in [
            (a, ratios, "(a)  全局阈值", (-.10, 8.15), r"全图候选占比 $c/\alpha$"),
            (b, per_image, "(b)  逐图阈值", (.92, 1.115), r"全图候选占比 $c/\alpha$"),
            (c, counts, "(c)  全局阈值下的候选数", (-1, 69), "候选数")]:
        panel(ax, title)
        ax.set(xlim=limits, ylim=(-.028, 1.046), yticks=np.arange(0, 1.01, .25),
               ylabel="累积比例", xlabel=axisname)
        for i, m in enumerate(masks):
            points, freq = np.unique(values[m], return_counts=True)
            xx = np.r_[limits[0], points, limits[1]]
            yy = np.r_[0, freq.cumsum()/m.sum(), 1]
            ax.step(xx, yy, where="post", color=COLORS[i], label=LABELS[i],
                    lw=(2.4 if ax is b else 1.75) if i == 0 else 1.5,
                    ls="-" if not i else (0, (4, 2.2)))
    a.axvline(2, color=FAINT, dashes=(3, 3), lw=.8)
    a.legend(loc="lower right", handlelength=2.1, borderaxespad=.35)
    for i, m in enumerate(masks):
        n = int((ratios[m] > 2).sum())
        a.text(2.45, .65-i*.15, rf"$c>2\alpha$    {LABELS[i]}  {n/m.sum():.1%}",
               fontsize=8.8, color=COLORS[i])
    b.set_xticks([.95, 1, 1.05, 1.10])
    b.text(.936, .72, f"9 个候选    {(fixed == 9).sum()} 幅", fontsize=9)
    b.text(.936, .53, f"8 个候选        {(fixed == 8).sum()} 幅", fontsize=9)
    b.annotate("1 / 40", (8/(NC*ALPHA), .025), (.963, .25), fontsize=8.3, color=ORANGE,
               arrowprops=dict(arrowstyle="->", lw=.7, color=ORANGE))
    c.set_xticks([0, 10, 20, 30, 40, 50, 60])
    c.axhline(.9, color=FAINT, dashes=(3, 3), lw=.8)
    for i, m in enumerate(masks):
        c.text(33, .55-i*.15, f"{LABELS[i]}  P90   {np.quantile(counts[m], .9):.1f}",
               fontsize=9, color=COLORS[i])
    panel(d, "(d)  岸线评分与场景划分")
    # Use the split as a bin edge while preserving a common bin width.
    bins = cut + 4 * np.arange(-7, 13)
    assert bins.min() <= coast.min() and coast.max() <= bins.max()
    for i, m in enumerate(masks):
        d.hist(coast[m], bins=bins, color=COLORS[i], alpha=.9, ec="white", lw=.6)
        d.text(.48, .70-i*.15, f"{LABELS[i]}中位数   {np.median(coast[m]):.1f}",
               fontsize=8.9, color=COLORS[i], transform=d.transAxes)
    d.set(xlim=(0, 80), xlabel="岸线评分", ylabel="图像数")
    d.axvline(cut, color=FAINT, dashes=(3, 3), lw=.85)
    d.text(cut+2.2, d.get_ylim()[1]*.87, f"分界 {cut:.1f}", fontsize=8.7, color=FAINT)
    save(fig, "scene_ecdf")


def gallery():
    stems = "001131 001159 001039 001111 001149 000109 000249 000739".split()
    fig, axes = plt.subplots(2, 4, figsize=(9.45, 4.40))
    fig.subplots_adjust(left=.005, right=.995, bottom=.105, top=.935, hspace=.46, wspace=.055)
    cyan, yellow = "#29F7EE", "#FFE043"
    for ax, stem in zip(axes.flat, stems):
        row = rows[stem]
        g = GROUPS.index(row["scene_type"])
        with np.load(ROOT / f"asc-sar/results/scores_ssdd_int8/{stem}.npz", allow_pickle=False) as f:
            meta = json.loads(str(f["meta"].ravel()[0]))
            scores = f["prob"].astype(float).ravel()
            xy = cell_centers(f["head_sizes"], meta["imgsz"]).astype(float)
        assert scores.size == NC and meta["model"] == "yolo11n_ssdd_int8.om"
        points = (xy[scores > float(row["int8_global_tau"])] - meta["pad"]) / meta["ratio"]
        n = len(points)
        assert n == int(row["int8_global_candidates"])
        w, h = meta["iw"], meta["ih"]
        assert (points >= 0).all() and (points <= [w, h]).all()
        with Image.open(ROOT / f"asc-sar/datasets/ssdd/images/test/{stem}.jpg") as img:
            arr = np.asarray(img.convert("L"))
        assert arr.shape == (h, w)
        vmax = max(1, np.percentile(arr, 99.5))
        ax.imshow(arr, cmap="gray", vmin=0, vmax=vmax, extent=[0,w,h,0], interpolation="bilinear")
        n_hit = 0
        for x1, y1, x2, y2 in meta["boxes"]:
            n_hit += int(np.any(np.all((points >= [x1, y1]) & (points <= [x2, y2]), axis=1)))
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, lw=.84, fc="none", ec=cyan))
        assert n_hit == int(row["int8_global_hits"])
        ax.scatter(*points.T, s=4.7, fc=yellow, ec="#181809", linewidth=.28, zorder=5)
        ax.set(xlim=(0,w), ylim=(h,0))
        ax.set_axis_off()
        slot = ax.get_position(original=True)
        fig.text(slot.x0+.002, slot.y1+.015, f"{LABELS[g]}  {stem}", color=COLORS[g],
                 fontsize=9.7, weight="bold", va="bottom")
        fig.text(slot.x1-.002, slot.y1+.015, f"候选 {n}", ha="right", fontsize=9.5, va="bottom")
        fig.text((slot.x0+slot.x1)/2, slot.y0-.015,
                 rf"$c/\alpha={n/(NC*ALPHA):.2f}$     覆盖 {n_hit}/{len(meta['boxes'])}",
                 ha="center", va="top", fontsize=9.5)
        print(stem, row["scene_type"], n, n_hit, len(meta["boxes"]))
    marks = [Rectangle((0,0),1,1,fc="#41525A",ec=cyan,lw=1.35),
             Line2D([], [], ls="", marker="o", mfc=yellow, mec="#181809", mew=.5, ms=5)]
    fig.legend(marks, ["标注框", "INT8 全局阈值下的候选中心"], loc="lower center",
               bbox_to_anchor=(.5,-.064), ncol=2, handlelength=1.25, fontsize=9.7)
    save(fig, "scene_gallery")


if __name__ == "__main__":
    overview()
    ecdf()
    gallery()
