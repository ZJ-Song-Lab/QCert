# -*- coding: utf-8 -*-
"""远洋/近岸场景类型可视化 -> paper/figs/samples/

n1 近岸识别框图（陆地/海岸线场景，GT vs INT8）
n2 远洋识别框图（开阔海域，GT vs INT8）
n3 热力图叠加底图：近岸 vs 远洋（陆地杂波响应对比）
n4 逐帧 P_fa 与候选数：按场景类型分面
"""
import csv
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = r"D:\dinghuibianyuan"
CODE = os.path.join(ROOT, "neural networks", "code")
SSDD = os.path.join(ROOT, "neural networks", "asc-sar", "datasets", "ssdd")
DUMPS = os.path.join(CODE, "dumps", "e5s1")
OUT = os.path.join(ROOT, "neural networks", "paper", "figs", "samples")
ALPHA = 1e-3
IMGSZ = 640
C_TYPE = {"nearshore": "#d62728", "offshore": "#1f77b4"}

plt.rcParams.update({
    "font.family": "Times New Roman", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9, "axes.grid": False, "grid.alpha": 0.3,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.edgecolor": "none", "savefig.transparent": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.bottom": False, "axes.spines.left": False,
})

SAR_AR = 1.5  # SAR 面板宽高比：SSDD test 内容区宽高比均值≈1.5，逐图拉伸 ≤10%，所有面板严格同尺寸


def sar_axes(ax, img):
    """原图直接铺满固定宽高比的面板：不显示 letterbox 灰边，所有 SAR 面板同尺寸；
    数据坐标 = 原图像素，GT / 检测框（dump meta 即原图坐标）直接绘制，无坐标变换。"""
    ih, iw = img.shape[:2]
    ax.imshow(img, extent=(0, iw, ih, 0), aspect="auto", zorder=0)
    ax.set_xlim(0, iw)
    ax.set_ylim(ih, 0)
    ax.set_box_aspect(1 / SAR_AR)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        rows = [ln.strip().split(",") for ln in f if ln.strip()]
    hdr = rows[0]
    return [dict(zip(hdr, r)) for r in rows[1:]]


STYPE = {r["stem"]: r["scene_type"] for r in
         load_csv(os.path.join(CODE, "results", "e7", "e7_scene_type.csv"))}


def load_img(stem):
    return cv2.cvtColor(cv2.imread(os.path.join(SSDD, "images", "test", stem + ".jpg")),
                        cv2.COLOR_BGR2RGB)


def load_gt(stem):
    img = cv2.imread(os.path.join(SSDD, "images", "test", stem + ".jpg"))
    ih, iw = img.shape[:2]
    boxes = []
    with open(os.path.join(SSDD, "labels", "test", stem + ".txt")) as f:
        for ln in f:
            parts = ln.split()
            if len(parts) < 5:
                continue
            _, xc, yc, w, h = map(float, parts[:5])
            boxes.append([(xc - w / 2) * iw, (yc - h / 2) * ih,
                          (xc + w / 2) * iw, (yc + h / 2) * ih])
    return boxes


def dets(stem, cfg="int8_calmA"):
    d = np.load(os.path.join(DUMPS, cfg, stem + ".npz"), allow_pickle=True)
    return json.loads(str(d["meta"])).get("boxes", []), d


def draw_boxes(ax, boxes, color, lw=0.6):
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=lw))


def letterbox(img):
    ih, iw = img.shape[:2]
    r = min(IMGSZ / iw, IMGSZ / ih)
    nu = (round(iw * r), round(ih * r))
    rs = cv2.resize(img, nu, interpolation=cv2.INTER_LINEAR)
    dw, dh = IMGSZ - nu[0], IMGSZ - nu[1]
    l, t = dw // 2, dh // 2
    out = cv2.copyMakeBorder(rs, t, dh - t, l, dw - l,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, (l, t, nu)


def p3_on_image(d, img):
    """P3 objectness（80x80，覆盖 letterbox 640 画布）裁到内容区后重采样回原图尺寸。"""
    ih, iw = img.shape[:2]
    _, (l, t, nu) = letterbox(img)
    p3 = d["prob"][: 80 * 80].reshape(80, 80)
    h640 = cv2.resize(p3, (IMGSZ, IMGSZ), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(h640[t:t + nu[1], l:l + nu[0]], (iw, ih),
                      interpolation=cv2.INTER_LINEAR)


def trim_border(img):
    """裁掉 SSDD 源图自带的纯白边框列/行（标注工具产物，非 SAR 内容），返回裁剪后图像与偏移。"""
    g = img.min(axis=2)
    col_ok = ~(g >= 250).all(axis=0)
    row_ok = ~(g >= 250).all(axis=1)
    if not col_ok.any() or not row_ok.any():
        return img, 0, 0
    x0, x1 = int(np.argmax(col_ok)), len(col_ok) - int(np.argmax(col_ok[::-1]))
    y0, y1 = int(np.argmax(row_ok)), len(row_ok) - int(np.argmax(row_ok[::-1]))
    return img[y0:y1, x0:x1], x0, y0


def shift(boxes, x0, y0):
    return [[x1 - x0, y1 - y0, x2 - x0, y2 - y0] for x1, y1, x2, y2 in boxes]


def prep_img(stem):
    """显示用图像：裁白边 + 仅对暗图（p99.5<100，offshore 源图 p99≈17–26）做线性拉伸，
    亮图保持原样以免陆地过曝。仅影响可视化，不参与任何评测；返回 (img, x0, y0)，框坐标需 shift(x0, y0)。"""
    img, x0, y0 = trim_border(load_img(stem))
    v = float(np.percentile(img, 99.5))
    gain = 255.0 / v if v < 100 else 1.0
    img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return img, x0, y0


def heat_rgba(h, norm, cmap):
    """热力图转 RGBA，逐像素透明度随 objectness 增大：低响应区近乎透明，SAR 底图不被压黑。"""
    rgba = cmap(norm(h))
    rgba[..., 3] = 0.10 + 0.75 * norm(h)
    return np.clip(rgba, 0, 1)


def typical(stype, k=3):
    """按 GT 船数+检出数选典型帧。"""
    scored = []
    for st, t in STYPE.items():
        if t != stype:
            continue
        gtb = load_gt(st)
        if not gtb:
            continue
        db = dets(st)[0]
        if not db:
            continue
        scored.append((len(gtb) + len(db), st))
    scored.sort(reverse=True)
    return [st for _, st in scored[:k]]


HAN = [Line2D([], [], color="#00ff66", label="GT"),
       Line2D([], [], color="#ff7f0e", label="INT8 det")]


# ---------------------------------------------------------------- n1 / n2
def gallery(stype, fname, title):
    frames = typical(stype, 3)
    print(stype, "typical:", frames)
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.8))
    for j, st in enumerate(frames):
        img, x0, y0 = prep_img(st)
        gtb = shift(load_gt(st), x0, y0)
        for i, cfg in enumerate(["int8_calmA", "int8_roughB"]):
            ax = axes[i, j]
            sar_axes(ax, img)
            db = shift(dets(st, cfg)[0], x0, y0)
            draw_boxes(ax, gtb, "#00ff66", lw=1.1)
            draw_boxes(ax, db, "#ff7f0e", lw=0.6)
            ax.set_title(f"gt={len(gtb)}, det={len(db)}", fontsize=8.5)
    axes[0, 0].set_ylabel("calmA calibration", fontsize=10)
    axes[1, 0].set_ylabel("roughB calibration", fontsize=10)
    fig.legend(handles=HAN, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.07, top=0.90, wspace=0.08, hspace=0.30)
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)
    return frames


# ---------------------------------------------------------------- n3
def overlay_scene(ns_frame, off_frame):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    heat = {}
    for st in (ns_frame, off_frame):
        db, d = dets(st)
        full = load_img(st)
        img, x0, y0 = prep_img(st)
        h = p3_on_image(d, full)[y0:y0 + img.shape[0], x0:x0 + img.shape[1]]
        heat[st] = (h, shift(load_gt(st), x0, y0), shift(db, x0, y0), img)
    norm = matplotlib.colors.Normalize(vmin=min(h[0].min() for h in heat.values()),
                                       vmax=max(h[0].max() for h in heat.values()))
    cmap = matplotlib.colormaps["inferno"]
    for ax, st, lab, letter in [(axes[0], ns_frame, "nearshore", "a"),
                                (axes[1], off_frame, "offshore", "b")]:
        img = heat[st][3]
        ih, iw = img.shape[:2]
        sar_axes(ax, img)
        ax.imshow(heat_rgba(heat[st][0], norm, cmap),
                  extent=(0, iw, ih, 0), aspect="auto", interpolation="bilinear")
        gtb = heat[st][2]
        draw_boxes(ax, gtb, "#00ff66", lw=1.1)
        draw_boxes(ax, heat[st][1], "#00ffff", lw=0.6)
        ax.set_title(f"({letter}) {lab}: {len(gtb)} GT", fontsize=9, color=C_TYPE[lab])
    fig.subplots_adjust(left=0.02, right=0.88, bottom=0.16, top=0.90, wspace=0.08)
    cax = fig.add_axes([0.905, 0.22, 0.015, 0.58])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("P3 objectness (INT8, calmA)", fontsize=8)
    fig.legend(handles=[Line2D([], [], color="#00ff66", lw=1.2, label="GT"),
                       Line2D([], [], color="#00ffff", lw=1.2, label="INT8 det")],
               loc="lower center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.45, 0.02))
    fig.suptitle("P3 objectness overlay: land/coastline response (nearshore) "
                 "vs open sea (offshore)", fontsize=9.5, y=0.97)
    fig.savefig(os.path.join(OUT, "n3_heatmap_scene_overlay.png"))
    plt.close(fig)


# ---------------------------------------------------------------- n4
def pfa_scene():
    lab7 = {r["stem"]: r["sea_state"] for r in
            load_csv(os.path.join(CODE, "results", "e7", "e7_labels.csv"))}
    pfa = load_csv(os.path.join(CODE, "results", "e7", "e7_per_frame_pfa.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))
    # (a) global int8 按场景类型
    ax = axes[0]
    x = np.arange(len(pfa))
    yall = np.array([float(r["pfa_global_int8"]) for r in pfa]) / ALPHA
    for t, c in C_TYPE.items():
        m = np.array([STYPE[r["stem"]] == t for r in pfa])
        ax.scatter(x[m], yall[m], s=8, c=c, lw=0, alpha=0.5, label=t)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.axhline(2.0, color="#d62728", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(yall[yall > 0].min() * 0.7, yall.max() * 4)  # 顶部留白放图例，不压散点（零值帧无法在 log 轴显示）
    ax.set_xlabel("frame index")
    ax.set_ylabel(r"$P_{\rm fa}/\alpha$ (INT8 global)")
    ax.legend(fontsize=8, frameon=False, loc="upper left", markerscale=1.5)
    ax.set_title("(a) per-frame $P_{\\rm fa}$ by scene type", fontsize=9)
    # (b) 候选数分布箱线
    ax = axes[1]
    data = [[int(r[f"n_cand_global_int8"]) for r in pfa if STYPE[r["stem"]] == t]
            for t in ["nearshore", "offshore"]]
    bp = ax.boxplot(data, tick_labels=[f"nearshore\n(n={len(data[0])})",
                                       f"offshore\n(n={len(data[1])})"],
                    widths=0.5, patch_artist=True)
    for p, c in zip(bp["boxes"], ["#d62728", "#1f77b4"]):
        p.set_facecolor(c); p.set_alpha(0.6)
    ax.set_ylabel("candidates per frame (INT8 global)")
    ax.set_title("(b) candidate load", fontsize=9)
    # (c) 海况 x 场景类型堆叠
    ax = axes[2]
    buckets = ["rough", "medium", "calm"]
    ns = [sum(1 for r in pfa if STYPE[r["stem"]] == "nearshore" and lab7[r["stem"]] == b)
          for b in buckets]
    off = [sum(1 for r in pfa if STYPE[r["stem"]] == "offshore" and lab7[r["stem"]] == b)
           for b in buckets]
    xb = np.arange(3)
    ax.bar(xb, ns, 0.55, label="nearshore", color="#d62728", alpha=0.85)
    ax.bar(xb, off, 0.55, bottom=ns, label="offshore", color="#1f77b4", alpha=0.85)
    for i in range(3):
        ax.text(i, ns[i] / 2, str(ns[i]), ha="center", color="w", fontsize=8)
        ax.text(i, ns[i] + off[i] / 2, str(off[i]), ha="center", color="w", fontsize=8)
    ax.set_xticks(xb)
    ax.set_xticklabels(buckets)
    ax.set_ylabel("frames")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(c) sea state x scene type", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "n4_pfa_scene_type.png"))
    plt.close(fig)


if __name__ == "__main__":
    ns_frames = gallery("nearshore", "n1_nearshore_gallery.png",
                        "Nearshore: coastline / land clutter scenes (GT vs INT8)")
    off_frames = gallery("offshore", "n2_offshore_gallery.png",
                         "Offshore: open-sea scenes (GT vs INT8)")
    overlay_scene(ns_frames[0], off_frames[0])
    pfa_scene()
    # 论文正式图编号：n1-n4 同步为 paper/figs/fig27-30
    import shutil
    figs = os.path.dirname(OUT)
    for src, dst in [("n1_nearshore_gallery.png", "fig27_nearshore_gallery.png"),
                     ("n2_offshore_gallery.png", "fig28_offshore_gallery.png"),
                     ("n3_heatmap_scene_overlay.png", "fig29_scene_heatmap_overlay.png"),
                     ("n4_pfa_scene_type.png", "fig30_pfa_scene_type.png")]:
        shutil.copyfile(os.path.join(OUT, src), os.path.join(figs, dst))
        print("synced:", dst)
    print("scene-type figures ->", OUT)


