# -*- coding: utf-8 -*-
"""重绘 elsarticle 稿件实际引用的 8 幅图（输出到 neural networks/elsarticle/figs，文件名不变）。

统一风格：Arial、左/下轴线 + 浅网格、色盲安全配色、300 dpi、PNG+PDF 双输出。
严谨性：所有数值来自 code/results 数据文件或正文表格；硬编码处注明来源并在运行时校验关键口径。
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

EXP = Path(__file__).resolve().parent
CODE = EXP.parent

# 论文口径 = 仓库 git HEAD 的评测管线。工作区的 pfa_eval.py 之后加入了 letterbox padding
# 排除（content_mask），会改变 E5 的 n_meas/hits；为与正文数字逐一对账，样例图默认从
# HEAD 快照加载管线（QCERT_HEAD_CODE 指向快照的 code/ 目录；未设置则退回工作区版本）。
HEAD_CODE = os.environ.get("QCERT_HEAD_CODE")
if HEAD_CODE:
    sys.path.insert(0, HEAD_CODE)
    _spec = importlib.util.spec_from_file_location(
        "make_figs_v2", Path(HEAD_CODE) / "experiments" / "make_figs_v2.py")
    v2 = importlib.util.module_from_spec(_spec)
    sys.modules["make_figs_v2"] = v2
    _spec.loader.exec_module(v2)
else:
    sys.path.insert(0, str(EXP))
    import make_figs_v2 as v2  # noqa: E402  (复用 _e5s1_scene / near_boxes / SSDD_IMG)

RES = Path(v2.__file__).resolve().parents[1] / "results"   # 与所用管线配套的结果文件
OUT = CODE.parent / "elsarticle" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 统一风格
C_FP16, C_INT8, C_ACC, C_RED, C_GRAY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7F7F7F"
C_NEAR, C_OFF = C_RED, C_FP16           # 场景类型：近岸 / 远洋
BAND = "#dfeee6"                         # 不变性带底色
plt.rcParams.update({
    "font.family": "Times New Roman", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7.2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": True, "axes.spines.bottom": True,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.7,
    "xtick.color": "#444444", "ytick.color": "#444444", "text.color": "#111111",
    "axes.labelcolor": "#111111", "axes.titlecolor": "#111111",
    "axes.grid": True, "grid.color": "#cccccc", "grid.linewidth": 0.4, "grid.alpha": 0.5,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "legend.frameon": False, "axes.axisbelow": True,
})
ALPHA = 1e-3


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


def no_grid(ax):
    ax.grid(False)


# ================================================================== fig2 pipeline
def fig2_pipeline():
    fig, ax = plt.subplots(figsize=(6.0, 3.05))
    ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")
    pairs = []

    def box(x, y, w, h, text, fc, ec, fs=6.8, bold_first=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.8",
                           fc=fc, ec=ec, lw=0.8, zorder=2)
        ax.add_patch(p)
        t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=fs, zorder=3, linespacing=1.35)
        pairs.append((p, t))
        return p

    def arrow(x0, y0, x1, y1, ls="-", c="#333333"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=c, ls=ls,
                                    shrinkA=0, shrinkB=0, mutation_scale=8))

    ax.text(0, 50.3, "Online inference loop  —  runs entirely on the NPU; "
            "the host only copies frames", fontsize=7.5, fontweight="bold", va="center")
    ax.text(0, 31.0, "One-shot offline steps  —  host, outside the loop",
            fontsize=7.5, fontweight="bold", va="center")
    ax.plot([0, 100], [33.3, 33.3], color="#999999", lw=0.5, ls=(0, (3, 3)))

    ytop, htop = 38.0, 11.0
    cy = ytop + htop / 2
    box(1, ytop, 13, htop, "SAR scene $x$\n$640\\times640$", "#f4f4f4", "#666666")
    box(16, ytop, 26, htop, "Detector $f_\\theta$ + null model\none static INT8 .om\n"
        "$\\rightarrow\\ s_q,\\ \\mu_q,\\ \\sigma_q$ (int codes)", "#e8f1f8", C_FP16)
    box(44, ytop, 30.5, htop, "Integer decision layer, Eq. (3.21)\n"
        "$r\\,s_q - b\\,\\mu_q > c\\,\\sigma_q$\nno division · no float · int64",
        "#e8f1f8", C_FP16)
    box(76.5, ytop, 23, htop, "NMS + connected\ncomponents (host-free)\n"
        "$\\rightarrow$ ship reports\n$P_{fa} \\;≤\\; \\alpha$", "#e8f1f8", C_FP16)
    arrow(14.3, cy, 15.7, cy); arrow(42.3, cy, 43.7, cy); arrow(74.8, cy, 76.2, cy)

    ybot, hbot = 21.0, 7.6
    cyb = ybot + hbot / 2
    box(1, ybot, 33, hbot, "$\\Omega_{clutter}$ construction\nGT guard band + target-free chips\n"
        "block $=64$ px", "#f7f7f7", "#777777")
    box(36.5, ybot, 30, hbot, "Integer-quantile calibration of $\\lambda_{int}$\n"
        "Eq. (3.22), histogram $B=4096$", "#fdf3e3", C_INT8)
    box(70.5, ybot, 29, hbot, "or: transport $\\lambda_{int}$ (Eq. 3.26)\n"
        "from two integer scale tables", "#fdf3e3", C_INT8)
    arrow(34.4, cyb, 36.2, cyb, c="#777777")
    arrow(51.5, ybot + hbot + 0.3, 57, ytop - 0.3, ls="--", c=C_INT8)
    arrow(77, ybot + hbot + 0.3, 67, ytop - 0.3, ls="--", c=C_INT8)
    ax.text(54.0, 34.6, "compiled-in constants", fontsize=6.5, color="#555555", rotation=0,
            ha="left", va="center", style="italic")

    ax.text(0, 15.0, "Decision-layer cost: 0.024 ms is a host-simulated upper bound "
            "(budget $\\gg$ decision layer).\n"
            "Re-executing the same .om is bit-exact (E3); end-to-end "
            "P99/mean $\\approx$ 1.0002 (E7).", fontsize=6.5, color="#333333", va="center",
            linespacing=1.4)
    ax.set_ylim(12.5, 52)

    # 溢出自检：文本包围盒必须落在方框内（打印全部余量，负值为溢出）
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    for p, t in pairs:
        pb, tb = p.get_window_extent(r), t.get_window_extent(r)
        mx, my = pb.width - tb.width - 2, pb.height - tb.height - 2
        flag = "[OVERFLOW]" if (mx < 0 or my < 0) else "[ok]"
        print(f"  {flag} fig2: {mx:5.0f}x{my:3.0f}px margin | {t.get_text().replace(chr(10), ' | ')}")
    save(fig, "fig2_pipeline")


# ================================================================== fig3 E2 audit
def fig3_saturation_audit():
    e2 = json.load(open(RES / "e2" / "summary.json", encoding="utf-8"))
    aud = pd.read_csv(RES / "e2" / "e2_audit.csv")
    g = aud.groupby("contrast")[["sat", "tie_ratio", "uniq_frac"]].mean()
    levels = [1.0, 2.0, 3.0]
    labels = ["$\\times1$", "$\\times2$", "$\\times3$"]
    sb = e2["neck_sat_by_layer_contrast"]
    rows = [("Score layer", [g.loc[k, "sat"] for k in levels]),
            ("Neck p3 (INT8)", [sb["p3"][str(k)] for k in levels]),
            ("Neck p4 (INT8)", [sb["p4"][str(k)] for k in levels]),
            ("Neck p5 (INT8)", [sb["p5"][str(k)] for k in levels])]
    M = np.array([r[1] for r in rows], dtype=float)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 2.45), gridspec_kw=dict(width_ratios=[1.05, 1]))
    cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("white")
    masked = np.where(M > 0, M, np.nan)
    im = a1.imshow(masked, cmap=cmap, norm=LogNorm(vmin=1e-9, vmax=1e-6), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = "0" if v == 0 else f"{v:.1e}"
            a1.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0 else "#555555")
    a1.set_xticks(range(3)); a1.set_xticklabels(labels)
    a1.set_yticks(range(4)); a1.set_yticklabels([r[0] for r in rows])
    a1.set_xlabel("contrast gain applied to the input")
    a1.set_title("(a) Saturated activations (fraction of cells)", loc="left")
    no_grid(a1)
    for s in a1.spines.values():
        s.set_visible(False)
    a1.tick_params(length=0)
    cb = fig.colorbar(im, ax=a1, fraction=0.045, pad=0.03)
    cb.set_label("saturation rate (log)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)

    x = np.arange(3)
    a2.plot(x, [g.loc[k, "tie_ratio"] for k in levels], "-o", color=C_INT8, ms=4, lw=1.2,
            label="exact-tie ratio (median = value)")
    a2.plot(x, [g.loc[k, "uniq_frac"] for k in levels], "-s", color=C_FP16, ms=4, lw=1.2,
            label="unique-value fraction per block")
    for xi, k in zip(x, levels):
        a2.text(xi, g.loc[k, "tie_ratio"] + 0.012, f"{g.loc[k, 'tie_ratio']:.3f}",
                ha="center", fontsize=6.5, color=C_INT8)
        a2.text(xi, g.loc[k, "uniq_frac"] + 0.012, f"{g.loc[k, 'uniq_frac']:.3f}",
                ha="center", fontsize=6.5, color=C_FP16)
    a2.set_xticks(x); a2.set_xticklabels(labels); a2.set_xlim(-0.3, 2.3); a2.set_ylim(0, 0.36)
    a2.set_xlabel("contrast gain applied to the input")
    a2.set_ylabel("fraction")
    a2.set_title("(b) Order-collapse proxies in $\\Omega_{clutter}$", loc="left")
    a2.legend(loc="center", bbox_to_anchor=(0.5, 0.37), ncol=1, handlelength=1.6)
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
    fig.text(0.02, 0.012, "E2 audit set: 300 scenes, 100 per contrast level; the single "
             "neck-p3 event at $\\times2$ does not reach the score layer.",
             fontsize=6.3, color="#555555", va="bottom")
    save(fig, "fig3_saturation_audit")


# ================================================================== fig7 E3
def fig7_cross_impl():
    d = pd.read_csv(RES / "e3" / "e3_per_scene.csv")
    names = ["Board .om (Atlas 200I DK A2)", "ORT-INT8 (x86 reference)"]
    keys = ["board", "ort"]
    df = pd.DataFrame({"board": d["disagree_int8_board"], "ort": d["disagree_int8_ort"]})
    n = len(df)
    assert n == 232, n
    mean = df.mean()                       # 全部 232 场景平均（含 0）
    Rb = d["R_board"].values; Ro = d["R_ort"].values
    rng = np.random.default_rng(0)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.8, 2.7))
    for i, (nm, k) in enumerate(zip(names, keys)):
        y = df[k].values
        jit = i + rng.uniform(-0.17, 0.17, n)
        a1.scatter(jit[y > 0], y[y > 0], s=9, color=C_FP16 if i == 0 else C_INT8, alpha=0.55,
                   lw=0, zorder=3)
        nz = (y == 0).sum()
        a1.scatter(jit[y == 0], np.full(nz, 5.5e-5), marker="v", s=18, facecolors="none",
                   edgecolors=C_RED, lw=0.8, zorder=4)
        a1.plot([i - 0.28, i + 0.28], [mean[k]] * 2, color="black", lw=1.1, zorder=5)
        a1.text(i, 6.5e-3, f"mean {mean[k]:.3e}", ha="center", fontsize=6.8, color="black")
    a1.set_yscale("log"); a1.set_ylim(3.5e-5, 4.0e-2); a1.set_xlim(-0.5, 1.5)
    a1.set_xticks([0, 1]); a1.set_xticklabels([n.replace(" (", "\n(").replace(" DK A2)", "\nDK A2)")
                                              for n in names], fontsize=7)
    a1.set_ylabel("decision disagreement rate")
    a1.set_title("(a) Per-scene decision disagreement, $\\Omega$ = full grid", loc="left")
    a1.text(-0.45, 2.0e-2, "$\\triangledown$ (bottom) scenes with zero disagreement: "
            f"{(df['board'] == 0).sum()} board / {(df['ort'] == 0).sum()} ORT",
            fontsize=6.3, color=C_RED, va="bottom")
    a1.grid(axis="x", visible=False)

    a2.axhspan(1 / 1.5, 1.5, color=BAND, zorder=0)
    a2.axhline(1.0, color="#333333", lw=0.8, ls="--", zorder=1)
    for i, (nm, k, Rk) in enumerate(zip(names, keys, [Rb, Ro])):
        jit = i + rng.uniform(-0.17, 0.17, n)
        a2.scatter(jit, Rk, s=9, color=C_FP16 if i == 0 else C_INT8, alpha=0.55, lw=0, zorder=3)
        a2.scatter([i], [Rk.mean()], marker="D", s=26, color="black", zorder=5)
        a2.text(i + 0.1, Rk.mean() + 0.045, f"mean {Rk.mean():.5f}", fontsize=6.5, va="bottom")
    a2.set_ylim(0.5, 1.65); a2.set_xlim(-0.5, 1.5)
    a2.set_xticks([0, 1]); a2.set_xticklabels([n.replace(" (", "\n(").replace(" DK A2)", "\nDK A2)")
                                               for n in names], fontsize=7)
    a2.set_ylabel("$R=P_{fa}^{INT8}/P_{fa}^{FP32}$")
    a2.set_title("(b) Per-scene ratio $R$ against the invariance band", loc="left")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    a2.legend(handles=[Patch(fc=BAND, ec="#9cc9b3", label="invariance band $R\\in[0.667,\\,1.5]$"),
                       Line2D([], [], color="#333333", ls="--", lw=0.8, label="$R=1$"),
                       Line2D([], [], marker="D", color="black", ls="", ms=4, label="mean over 232 scenes")],
              loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, columnspacing=1.0, handletextpad=0.5)
    a2.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig7_cross_impl")


# ================================================================== sample_transport
def content_extent(meta):
    """letterbox 内容区（SAR 原图投影）的 imshow extent=(left,right,bottom,top)（y 轴向下）。"""
    iw, ih = float(meta["iw"]), float(meta["ih"])
    r = float(meta["ratio"]); px, py = (float(v) for v in meta["pad"])
    return (px, px + iw * r, py + ih * r, py)


def content_view(ax, meta):
    """axes 裁到 letterbox 内容区（不显示 padding），三个面板严格同尺寸。"""
    x0, x1, y1, y0 = content_extent(meta)
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_aspect("auto")
    return (x0, x1, y1, y0)


def sample_transport():
    from qcert.transfer import TransportSpec

    def _spec(path):
        dd = json.load(open(path))
        return TransportSpec(**{k: dd[k] for k in ("delta_s", "delta_sigma", "shift_bits") if k in dd})
    spec_old = _spec(v2.CODE / "specs" / "e5s1_calmA_spec.json")
    spec_new = _spec(v2.CODE / "specs" / "e5s1_roughB_spec.json")
    stem = "001091"
    sc = v2._e5s1_scene(stem, spec_old, spec_new)
    csv = pd.read_csv(RES / "e5_s1" / "e5_per_scene.csv", encoding="utf-8-sig", dtype={"stem": str})
    csv["stem"] = csv["stem"].str.zfill(6)
    ref = csv[csv["stem"] == stem].iloc[0]
    assert sc["hits"]["transport"] == ref["hits_transport"] == 1, sc["hits"]
    assert sc["hits"]["no_convert"] == ref["hits_no_convert"] == 18
    assert sc["hits"]["recal"] == ref["hits_recal"] == 5
    s = json.load(open(RES / "e5_s1" / "summary.json", encoding="utf-8"))["rows"][0]
    assert abs(s["pfa_transport"] - 1.2920e-3) < 5e-6, s["pfa_transport"]
    valid = sc.get("valid")
    if valid is None:                        # HEAD 管线：不排除 padding，所有格子均为候选
        valid = np.ones(sc["zB"].shape, dtype=bool)

    order = ["transport", "no_convert", "recal"]
    titles = {"transport": "(a) transported $\\lambda_{int}$",
              "no_convert": "(b) $\\lambda_{int}$ reused, no conversion",
              "recal": "(c) recalibrated on B (oracle)"}
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.75))
    for ax, key in zip(axes, order):
        meta = sc["meta"]
        alarm = (sc["zB"] > sc["lams"][key]) & valid
        lb = v2.boxes_to_letterbox(sc["boxes"], meta) if len(sc["boxes"]) else None
        hit = v2.near_boxes(sc["centers"], lb, v2.GUARD_PX) & alarm
        ext = content_view(ax, meta)
        ax.imshow(plt.imread(v2.SSDD_IMG / f"{stem}.jpg"), cmap="gray", extent=ext,
                  aspect="auto", zorder=0)
        for b in (lb if lb is not None else []):
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   ec=C_ACC, lw=0.7, zorder=2))
        fp = alarm & ~hit
        ax.scatter(sc["centers"][fp, 0], sc["centers"][fp, 1], s=14, marker="x", c=C_RED,
                   lw=1.0, zorder=3, clip_on=True)
        ax.scatter(sc["centers"][hit, 0], sc["centers"][hit, 1], s=10, c=C_ACC, zorder=4,
                   edgecolors="none", clip_on=True)
        h, nn = sc["hits"][key], sc["n_meas"]
        ax.set_title(f"{titles[key]}\n$h$ = {h} false alarms, $n$ = {nn}, "
                     f"$P_{{fa}}$ = {h / nn:.2e}", fontsize=7.4, linespacing=1.3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#444444"); sp.set_linewidth(0.6)
    handles = [plt.Line2D([], [], marker="x", color=C_RED, ls="", ms=4.5, mew=1.0,
                          label="false alarm (outside GT guard band)"),
               plt.Line2D([], [], marker="o", color=C_ACC, ls="", ms=3.5, label="alarm inside GT guard band"),
               plt.Line2D([], [], color=C_ACC, lw=1.0, label="GT ship box")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.115, f"Pooled over 232 scenes ($\\alpha$ = {ALPHA:g}; $h$ = alarms in the "
             f"measurement set $\\Omega_{{meas}}$, $n$ = its size):  $P_{{fa}}$ "
             f"transport {s['pfa_transport']:.2e} · no conversion {s['pfa_no_convert']:.2e} · "
             f"recalibration {s['pfa_recal']:.2e}", ha="center", fontsize=7, color="#333333")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.30, wspace=0.04)
    fig.savefig(OUT / "sample_transport.png"); fig.savefig(OUT / "sample_transport.pdf")
    plt.close(fig)
    print("saved", OUT / "sample_transport.png")


# ================================================================== fig33 SOTA
def fig33_sota_compare():
    sota = {"AC-YOLO": 96.7, "BESW-YOLO": 97.3, "LSD-DETR": 97.3, "LAMFDet": 99.5}
    ours = {"Ours, FP16": 98.27, "Ours, INT8 + QCert": 97.98}
    # E8 数值取论文正文 Table 18 / 仓库 git HEAD 的 code/results/e8/table6_e8.json
    e8 = {"CA-CFAR\n(pixel domain)": dict(pd3=0.1392, pd4=0.0751, lat=None),
          "YOLO11n\n+ global thr.": dict(pd3=0.9945, pd4=0.9872, lat="45.5 ms"),
          "QCert\n(INT8)": dict(pd3=0.9908, pd4=0.9853, lat="34.68 ms")}
    # Table 1 (tab:related) 的 10 行 × 4 列，符号必须与正文一致
    rows = [("SAR detection SOTA (YOLO/DETR)", ["m", "x", "x", "x"]),
            ("PTQ for detection", ["m", "t", "c", "t"]),
            ("Is INT8 portable?", ["n", "x", "c", "c"]),
            ("QAT family", ["m", "x", "c", "t"]),
            ("Classic CFAR (CA/OS/GO)", ["c", "c", "x", "x"]),
            ("CFARnet", ["t", "t", "x", "x"]),
            ("Conformal detection (SeqCRC)", ["x", "x", "x", "x"]),
            ("Cross-domain / TTA adaptation", ["m", "x", "x", "x"]),
            ("Edge SAR deployment (GPU/FPGA/Ascend)", ["m", "x", "t", "c"]),
            ("This paper: QCert", ["c", "c", "c", "c"])]
    sym = {"c": ("$\\checkmark$", "#cde9d3", "#14632f"), "t": ("$\\triangle$", "#fff0b8", "#7a5800"),
           "x": ("$\\times$", "#f6d5d0", "#8c2d22"), "m": ("mAP", "#eeeeee", "#555555"),
           "n": ("—", "#f2f2f2", "#777777")}

    fig = plt.figure(figsize=(6.5, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.15, 1.0],
                          hspace=0.55, wspace=0.38, left=0.15, right=0.98, top=0.94, bottom=0.07)
    # (a) mAP
    a = fig.add_subplot(gs[0, 0])
    items = sorted(list(sota.items()) + list(ours.items()), key=lambda kv: kv[1])
    a.axvspan(98.27 - 1, 98.27 + 1, color=BAND, zorder=0)
    for i, (nm, v) in enumerate(items):
        col = C_FP16 if nm == "Ours, FP16" else C_INT8 if nm.startswith("Ours") else C_GRAY
        a.barh(i, v - 96.0, left=96.0, color=col, height=0.62, zorder=2)
        a.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=7,
               fontweight="bold" if nm.startswith("Ours") else "normal")
    a.set_yticks(range(len(items))); a.set_yticklabels([k for k, _ in items], fontsize=7.2)
    a.set_xlim(96.0, 100.6); a.set_ylim(-0.6, len(items) + 0.1)
    a.set_xlabel("SSDD mAP$_{50}$ (%)")
    a.set_title("(a) SSDD accuracy vs. SOTA", loc="left")
    a.text(98.27, len(items) - 0.35, "INT8 gate: FP16 $\\pm$ 1 mAP", ha="center", va="bottom",
           fontsize=6.3, color="#14632f")
    a.grid(axis="y", visible=False)
    for lbl in a.get_yticklabels():
        if lbl.get_text().startswith("Ours"):
            lbl.set_fontweight("bold")

    # (b) E8
    c = fig.add_subplot(gs[0, 1])
    names = list(e8.keys()); x = np.arange(len(names)); w = 0.38
    pd3 = [e8[n]["pd3"] for n in names]; pd4 = [e8[n]["pd4"] for n in names]
    c.bar(x - w / 2, pd3, w, color=C_GRAY, label="$P_d$ @ $P_{fa}=10^{-3}$", zorder=2)
    c.bar(x + w / 2, pd4, w, color=C_INT8, label="$P_d$ @ $P_{fa}=10^{-4}$", zorder=2)
    for xi, v in zip(x - w / 2, pd3):
        c.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=6.3)
    for xi, v in zip(x + w / 2, pd4):
        c.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=6.3)
    c.set_xticks(x)
    c.set_xticklabels([n + (f"\n({e8[n]['lat']})" if e8[n]["lat"] else "\n—") for n in names],
                      fontsize=6.8)
    for lbl in c.get_xticklabels():
        lbl.set_ha("center")
    c.tick_params(axis="x", length=0)
    c.set_ylim(0, 1.42); c.set_ylabel("$P_d$")
    c.set_title("(b) E8: detection at matched $P_{fa}$", loc="left")
    c.legend(loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8, handletextpad=0.5,
             fontsize=6.5, borderaxespad=0.2)
    c.grid(axis="x", visible=False)
    c.text(0.0, -0.36, "Parentheses: latency; —: not reported.  QCert (FP16): $P_d$@1e-3 = 0.9908, $R$ = 1.0",
           transform=c.transAxes, ha="left", va="top", fontsize=6.0, color="#555555")

    # (c) coverage matrix（行标签独占一列，避免挤进相邻面板；列头作为矩阵顶行）
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.03)
    bl = fig.add_subplot(sub[0]); b = fig.add_subplot(sub[1])
    nrow = len(rows)
    for i in range(nrow):
        yr = nrow - 1 - i                      # 与 Table 1 同序：第 0 行在顶部，This paper 在底部
        for j in range(4):
            sg, fc, tc = sym[rows[i][1][j]]
            b.add_patch(Rectangle((j, yr), 1, 1, fc=fc, ec="white", lw=1.2))
            b.text(j + 0.5, yr + 0.5, sg, ha="center", va="center", fontsize=8.5 if sg != "mAP" else 6.5,
                   color=tc, fontweight="bold" if i == nrow - 1 else "normal")
    b.add_patch(Rectangle((0, 0), 4, nrow, fill=False, ec="#444444", lw=0.7))
    b.add_patch(Rectangle((0, 0), 4, 1, fill=False, ec="#111111", lw=1.3))
    b.plot([0, 4], [1, 1], color="#444444", lw=0.7)
    b.set_xlim(0, 4); b.set_ylim(0, nrow + 1); b.set_xticks([]); b.set_yticks([])
    for sp in b.spines.values():
        sp.set_visible(False)
    b.grid(False)
    heads = ["(1) Target:\ntail quantile", "(2) Explicit\nclutter model",
             "(3) Valid in\ninteger arith.", "(4) Board-level\nmeasurement"]
    for j, hd in enumerate(heads):
        b.text(j + 0.5, nrow + 0.55, hd, ha="center", va="center", fontsize=6.5, linespacing=1.25,
               fontweight="bold")
    bl.set_xlim(0, 1); bl.set_ylim(0, nrow + 1); bl.axis("off")
    for i, (nm, _) in enumerate(rows):
        bl.text(0.98, nrow - 1 - i + 0.5, nm, ha="right", va="center", fontsize=7.0,
                fontweight="bold" if i == nrow - 1 else "normal")
    bl.set_title("(c) Audit-dimension coverage (Table 1)", loc="left", pad=6)
    bl.text(0.0, -0.5, "$\\checkmark$: yes    $\\triangle$: partial    $\\times$: no    "
            "mAP: accuracy only    —: no detection metric", fontsize=6.4, color="#444444", va="top")

    fig.savefig(OUT / "fig33_sota_compare.png"); fig.savefig(OUT / "fig33_sota_compare.pdf")
    plt.close(fig)
    print("saved", OUT / "fig33_sota_compare.png")


# ================================================================== sample_ablation_keep
def sample_ablation_keep():
    real = json.load(open(RES / "e9_real" / "summary.json", encoding="utf-8"))
    syn = json.load(open(RES / "e9" / "table3_e9.json", encoding="utf-8"))
    r3 = real["conclusions"]["item3"]
    keep = np.array([1.0, 0.25, 0.125, 0.0625])
    keys3 = ["keep_1", "keep_0.25", "keep_0.125", "keep_0.0625"]
    pf_r = np.array([r3[k]["pfa"] for k in keys3]); err_r = np.array([r3[k]["err"] for k in keys3])
    neff_r = np.array([r3[k]["n_eff"] for k in keys3])
    s3 = [r for r in syn if r["item"] == "3 块抽样"]
    g_ = lambda metric: np.array([r["value"] for r in s3 if r["metric"].startswith(metric)])
    pf_s = g_("P_fa"); err_s = g_("α 误差"); neff_s = g_("n_eff")
    assert len(pf_s) == 4 and abs(pf_s[0] - 1.094e-3) < 1e-6

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.4, 2.4))
    for pf, err, neff, col, lab, mk in ((pf_r, err_r, neff_r, C_INT8, "real SSDD (E9)", "o"),
                                        (pf_s, err_s, neff_s, C_FP16, "synthetic (E9)", "s")):
        a1.loglog(keep, pf, marker=mk, color=col, ms=4, lw=1.2, label=lab)
        a2.semilogx(neff, err, marker=mk, color=col, ms=4, lw=1.2, label=lab)
    a1.axhline(ALPHA, color=C_RED, ls="--", lw=0.8)
    a1.text(1.05, ALPHA * 0.92, "$\\alpha$", color=C_RED, fontsize=7.5, va="top")   # 线下方，避开 x=1 处数据点
    a1.set_xticks(keep); a1.set_xticklabels(["1", "1/4", "1/8", "1/16"])
    a1.set_xlabel("block keep ratio (sample fraction)"); a1.set_ylabel("$P_{fa}$")
    a1.set_title("(a) Realized $P_{fa}$ vs. keep ratio", loc="left")
    a1.legend(loc="lower left", handletextpad=0.4, handlelength=1.6)
    a1.grid(True, which="minor", alpha=0.25)
    a2.axhline(0.05, color=C_RED, ls="--", lw=0.8)
    a2.text(6.2, 0.055, "0.05 dex", color=C_RED, fontsize=7, va="bottom")
    a2.set_xticks([6, 12, 25, 50]); a2.set_xticklabels(["6", "12", "25", "50"])
    a2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a2.set_xlabel("effective sample size $n_{eff}$ (log scale)"); a2.set_ylabel("$\\lambda$ error (dex)")
    a2.set_title("(b) $\\lambda$ error vs. effective sample size", loc="left")
    a2.legend(loc="upper right")
    a2.grid(True, which="minor", alpha=0.25)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "sample_ablation_keep.png"); fig.savefig(OUT / "sample_ablation_keep.pdf")
    plt.close(fig)
    print("saved", OUT / "sample_ablation_keep.png")


# ================================================================== fig32 ablation summary
def fig32_ablation_summary():
    real = json.load(open(RES / "e9_real" / "summary.json", encoding="utf-8"))
    con = real["conclusions"]
    i5 = con["item5"]
    syn = json.load(open(RES / "e9" / "table3_e9.json", encoding="utf-8"))

    def pick(item, metric_prefix):
        out = {}
        for r in syn:
            if r["item"] == item and r["metric"].startswith(metric_prefix):
                out[r["setting"]] = r["value"]
        return out
    R6 = pick("6 有/无 h0", "R"); Pd6 = pick("6 有/无 h0", "P_d")
    sat7 = pick("7 校准集分层", "s 上饱和率"); pfa7 = pick("7 校准集分层", "P_fa INT8"); R7 = pick("7 校准集分层", "R")
    k_with, k_wo = "z = (s−μ)/σ", "s（无 h0，直接取阈值）"
    k_strat, k_calm = "分层（三海况）", "只取平静"
    assert abs(R6[k_with] - 1.033) < 5e-4 and abs(R7[k_calm] - 0.267) < 5e-4
    assert abs(i5["err_global"] - 0.018486) < 1e-6 and abs(i5["err_per_scene"] - 0.201389) < 1e-6

    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.4))
    a, b, c, d = axs.ravel()

    def bars(ax, cats, series, ref=None, ylim=None, fmt="{:.3f}"):
        x = np.arange(len(cats)); w = 0.8 / len(series)
        for k, (lab, vals, col) in enumerate(series):
            ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w * 0.92, color=col, label=lab, zorder=2)
            for xi, v in zip(x + (k - (len(series) - 1) / 2) * w, vals):
                ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=6.3)
        if ref is not None:
            ax.axhline(ref, color=C_RED, ls="--", lw=0.8, zorder=1)
        ax.set_xticks(x); ax.set_xticklabels(cats)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)

    # (a) E9-6
    cats = ["with $h_0$ normalization", "without $h_0$"]
    bars(a, cats, [("$R$ (INT8 / FP32)", [R6[k_with], R6[k_wo]], C_FP16),
                   ("$P_d$ @ $P_{fa}=10^{-3}$", [Pd6[k_with], Pd6[k_wo]], C_GRAY)],
          ref=1.0, ylim=(0, 1.3))
    a.text(1.45, 1.0, "$R=1$", color=C_RED, fontsize=6.8, va="bottom", ha="right")
    a.set_ylabel("value"); a.set_title("(a) E9-6: remove $h_0$ normalization", loc="left")
    a.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))

    # (b) E9-7 Pfa
    b.axhspan(0, 1.0, color=BAND, zorder=0)
    b.bar([0, 1], [pfa7[k_strat] / ALPHA, pfa7[k_calm] / ALPHA], 0.55,
          color=[C_FP16, C_GRAY], zorder=2)
    for xi, sat, v in ((0, sat7[k_strat], pfa7[k_strat] / ALPHA),
                       (1, sat7[k_calm], pfa7[k_calm] / ALPHA)):
        b.text(xi, v + 0.03, f"{v:.3f}$\\,\\alpha$", ha="center", fontsize=6.5)
        b.text(xi, 0.05, f"saturated cells\n{sat * 100:.1f}%", ha="center", va="bottom", fontsize=6.3,
               color="#333333")
    b.axhline(1.0, color=C_RED, ls="--", lw=0.8)
    b.set_xticks([0, 1]); b.set_xticklabels(["stratified\ncalibration set", "calm scenes only"])
    b.set_ylim(0, 1.25); b.set_ylabel("INT8 $P_{fa}$ / $\\alpha$")
    b.set_title("(b) E9-7: calibration-set composition", loc="left")
    b.text(1.4, 1.0, "$P_{fa}=\\alpha$", color=C_RED, fontsize=6.8, va="bottom", ha="right")
    b.grid(axis="x", visible=False)

    # (c) E9-7 R
    c.axhspan(1 / 1.5, 1.5, color=BAND, zorder=0)
    c.bar([0, 1], [R7[k_strat], R7[k_calm]], 0.55, color=[C_FP16, C_GRAY], zorder=2)
    for xi, v in ((0, R7[k_strat]), (1, R7[k_calm])):
        c.text(xi, v - 0.05, f"{v:.3f}", ha="center", va="top", fontsize=6.5, color="white")
    c.axhline(1.0, color=C_RED, ls="--", lw=0.8)
    c.set_xticks([0, 1]); c.set_xticklabels(["stratified\ncalibration set", "calm scenes only"])
    c.set_ylim(0, 1.7); c.set_ylabel("$R=P_{fa}^{INT8}/P_{fa}^{FP32}$")
    c.set_title("(c) E9-7: effect on $R$", loc="left")
    c.text(0.5, 1.55, "invariance band $R\\in[0.667,\\,1.5]$", ha="center", fontsize=6.3, color="#14632f")
    c.text(1.4, 1.0, "$R=1$", color=C_RED, fontsize=6.8, va="bottom", ha="right")
    c.grid(axis="x", visible=False)

    # (d) E9-5
    d.axhline(0.05, color=C_RED, ls="--", lw=0.8)
    d.bar([0, 1], [i5["err_global"], i5["err_per_scene"]], 0.55, color=[C_GRAY, C_FP16], zorder=2)
    for xi, v in (0, i5["err_global"]), (1, i5["err_per_scene"]):
        d.text(xi, v + 0.006, f"{v:.4f} dex", ha="center", fontsize=6.5)
    d.text(0.31, 0.052, "0.05 dex", color=C_RED, fontsize=6.8, va="bottom", ha="left")
    d.set_xticks([0, 1]); d.set_xticklabels([f"global $\\lambda$\n(E8 / E9 accuracy)\n$P_d$ = {i5['pd_global']:.4f}",
                                             f"per-scene $\\lambda(x)$\n(E7 deployment)\n$P_d$ = {i5['pd_per_scene']:.4f}"],
                                        linespacing=1.25)
    d.set_ylim(0, 0.26); d.set_ylabel("$\\lambda$ error (dex)")
    d.set_title(f"(d) E9-5: global vs. per-scene ($\\Delta P_d$ = {i5['d_pd']:.4f})", loc="left")
    d.grid(axis="x", visible=False)
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    fig.savefig(OUT / "fig32_ablation_summary.png"); fig.savefig(OUT / "fig32_ablation_summary.pdf")
    plt.close(fig)
    print("saved", OUT / "fig32_ablation_summary.png")


# ================================================================== fig30 scene type
def fig30_pfa_scene_type():
    pf = pd.read_csv(RES / "e7" / "e7_per_frame_pfa.csv", dtype={"stem": str})
    st = pd.read_csv(RES / "e7" / "e7_scene_type.csv", dtype={"stem": str})
    pf["stem"] = pf["stem"].str.zfill(6); st["stem"] = st["stem"].str.zfill(6)
    typ = dict(zip(st["stem"], st["scene_type"]))
    pf["type"] = pf["stem"].map(typ)
    assert pf["type"].notna().all() and len(pf) == 232
    rng = np.random.default_rng(1)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1, 1.1]))
    yg = pf["pfa_global_int8"].values / ALPHA
    yq = pf["pfa_qcert_int8"].values / ALPHA
    is_near = (pf["type"] == "nearshore").values
    cols = {True: C_NEAR, False: C_OFF}
    pos = {("g", True): 0, ("g", False): 1.3, ("q", True): 3.3, ("q", False): 4.6}
    stats = {">2$\\alpha$": 2, ">5$\\alpha$": 5}
    for (kind, near), p in pos.items():
        y = (yg if kind == "g" else yq)[is_near == near]
        m = y > 0
        a1.scatter(p + rng.uniform(-0.22, 0.22, m.sum()), y[m], s=9, color=cols[near], alpha=0.55, lw=0, zorder=3)
        z = (~m).sum()
        if z:
            a1.scatter(p + rng.uniform(-0.22, 0.22, z), np.full(z, 0.105), marker="v", s=16,
                       facecolors="none", edgecolors=C_RED, lw=0.7, zorder=4)
    # 违例统计表（两行，置于数据之上，避免压点）
    for (lab, thr), yy in zip(stats.items(), (30.0, 13.0)):
        a1.text(-0.74, yy, lab, ha="left", va="center", fontsize=6.2, color=C_RED)
        for (kind, near), p in pos.items():
            y = (yg if kind == "g" else yq)[is_near == near]
            k = (y > thr).sum()
            a1.text(p, yy, f"{k / len(y) * 100:.1f}%\n({k}/{len(y)})", ha="center", va="center", fontsize=6.0,
                    color="#222222", linespacing=1.2)
    a1.set_yscale("log"); a1.set_ylim(0.08, 52); a1.set_xlim(-0.78, 5.25)
    a1.axhline(1, color="#333333", ls="--", lw=0.7)
    a1.axhline(2, color=C_RED, ls=":", lw=0.8); a1.axhline(5, color=C_RED, ls=":", lw=0.8)
    bb = dict(fc="white", ec="none", pad=0.6)
    a1.text(5.2, 0.93, "$\\alpha$", ha="right", va="top", fontsize=6.5, bbox=bb)
    a1.text(5.2, 2.0, "2$\\alpha$", ha="right", va="top", fontsize=6.2, color=C_RED, bbox=bb)
    a1.text(5.2, 5.0, "5$\\alpha$", ha="right", va="top", fontsize=6.2, color=C_RED, bbox=bb)
    a1.set_xticks([0, 1.3, 3.3, 4.6])
    a1.set_xticklabels(["nearshore\n($n$ = 40)", "offshore\n($n$ = 192)",
                        "nearshore\n($n$ = 40)", "offshore\n($n$ = 192)"], fontsize=6.5, linespacing=1.25)
    for lbl, col in zip(a1.get_xticklabels(), [C_NEAR, C_OFF, C_NEAR, C_OFF]):   # 颜色直接编码场景类型
        lbl.set_color(col)
    # ▽ 说明放在右侧 2α–5α 之间的空白带（QCert 列全部 ≈ 1α，此处无数据）
    a1.text(5.2, 3.15, "$\\triangledown$ zero false alarms: "
            f"{(yg[is_near] == 0).sum()} / {(yg[~is_near] == 0).sum()} / 0 / 0",
            ha="right", va="center", fontsize=6.2, color=C_RED)
    # 组名（INT8 global / INT8 QCert）置于列标签之下，避免相邻列标签相贴
    from matplotlib.transforms import blended_transform_factory
    tx = blended_transform_factory(a1.transData, a1.transAxes)
    for xc, gl in ((0.65, "INT8 global $\\lambda$"), (3.95, "INT8 QCert $\\lambda(x)$")):
        a1.text(xc, -0.30, gl, transform=tx, ha="center", va="top", fontsize=6.5, fontweight="bold")
    a1.set_ylabel("per-frame $P_{fa}$ / $\\alpha$")
    a1.set_title("(a) Per-frame $P_{fa}$ by scene type (INT8)", loc="left")
    a1.grid(axis="x", visible=False)

    # (b) candidate load
    cand = pf["n_cand_global_int8"].values
    for near, p in ((True, 0), (False, 1.65)):
        v = cand[is_near == near]
        a2.boxplot([v], positions=[p], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(fc="white", ec=cols[near]), medianprops=dict(color=cols[near]),
                   whiskerprops=dict(color=cols[near]), capprops=dict(color=cols[near]))
        a2.scatter(p + rng.uniform(-0.12, 0.12, len(v)), v, s=7, color=cols[near], alpha=0.45, lw=0, zorder=3)
        p90 = np.percentile(v, 90)
        a2.hlines(p90, p + 0.1, p + 0.26, color=cols[near], lw=0.7, ls=":")          # P90 引线
        a2.text(p + 0.3, p90, f"P90 = {p90:.1f}", ha="left", va="center", fontsize=6.3, color=cols[near])
    a2.set_xticks([0, 1.65]); a2.set_xticklabels(["nearshore", "offshore"])
    a2.set_xlim(-0.6, 2.7); a2.set_ylim(0, 72)
    a2.set_ylabel("candidate cells per frame (INT8 global)")
    a2.set_title("(b) Candidate load by scene type", loc="left")
    a2.grid(axis="x", visible=False)

    # (c) sea state × type (tab:scene-type counts)
    sea = ["rough", "medium", "calm"]
    near = [4, 36, 0]; off = [31, 138, 23]
    x = np.arange(3); w = 0.36
    a3.bar(x - w / 2, near, w, color=C_NEAR, label="nearshore (40)")
    a3.bar(x + w / 2, off, w, color=C_OFF, label="offshore (192)")
    for xi, v in zip(x - w / 2, near):
        a3.text(xi, v + 2, str(v), ha="center", fontsize=6.5)
    for xi, v in zip(x + w / 2, off):
        a3.text(xi, v + 2, str(v), ha="center", fontsize=6.5)
    a3.set_xticks(x); a3.set_xticklabels(["rough", "medium", "calm"])
    a3.set_ylim(0, 190); a3.set_ylabel("number of scenes")
    a3.set_title("(c) Sea state $\\times$ scene type", loc="left")
    a3.legend(loc="upper center", ncol=2, handlelength=1.2, columnspacing=0.8)
    a3.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=0.9, rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig30_pfa_scene_type.png"); fig.savefig(OUT / "fig30_pfa_scene_type.pdf")
    plt.close(fig)
    print("saved", OUT / "fig30_pfa_scene_type.png")


if __name__ == "__main__":
    only = set(sys.argv[1:])
    fns = {"fig2": fig2_pipeline, "fig3": fig3_saturation_audit, "fig7": fig7_cross_impl,
           "transport": sample_transport, "fig33": fig33_sota_compare,
           "keep": sample_ablation_keep, "fig32": fig32_ablation_summary, "fig30": fig30_pfa_scene_type}
    for k, f in fns.items():
        if not only or k in only:
            f()




