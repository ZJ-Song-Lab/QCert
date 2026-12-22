# -*- coding: utf-8 -*-
"""p9c/p9d：同划分 SOTA 复现的统一指标表 + SAR 图像定性对比图。

输入：asc-sar/runs/sota_compare/<model>/weights/best.pt 与 <model>_test_metrics.json
      （由 asc-sar/train_sota.py 产出），本文 FP16/INT8 指标沿用 E0 板级实测。
输出：paper/figs/fig37_sota_sar.{png,pdf}   典型场景 x 各方法（框=GT，绿=TP，红=FP，黄虚=FN；
                                            本文 INT8+QCert 列为逐场景 λ 的告警格点，与 Fig.10 同口径）
      results/e8_sota/sota_summary.json       供 viz_new_figs.py Fig.36(a) 与 MD 表格使用

用法（code/ 目录）：python -m experiments.make_sota_figs
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qcert.pfa_eval import (boxes_to_letterbox, build_omega, calibrate_lambda,  # noqa: E402
                            cell_centers, content_mask)

ASC = CODE.parent / "asc-sar"
RUNS = ASC / "runs" / "sota_compare"
SSDD_IMG = ASC / "datasets" / "ssdd" / "images" / "test"
SSDD_LBL = ASC / "datasets" / "ssdd" / "labels" / "test"
DUMPS = CODE / "dumps" / "e5s1" / "int8_calmA"
RES = CODE / "results" / "e8_sota"
FIGS = CODE.parent / "paper" / "figs"
RES.mkdir(parents=True, exist_ok=True)

# 列顺序与显示名；ours-fp16 = 本文基线检测器（YOLO11n，FP16 OM 同权重）
MODELS = [("yolov8n", "YOLOv8n"), ("yolov10n", "YOLOv10n"), ("yolo12n", "YOLO12n"),
          ("rtdetr-l", "RT-DETR-L"), ("yolo11n", "Ours YOLO11n (FP16)")]
SCENES = [("001111", "dense fleet"), ("001149", "small ships"),
          ("001039", "nearshore ships"), ("001119", "single ship")]
CONF, IOU_NMS, IOU_TP = 0.25, 0.45, 0.5
ALPHA, GUARD_PX, BLOCK_PX, KEEP = 1e-3, 8.0, 64.0, 0.5

C_TP, C_FP, C_FN, C_GT = "#009E73", "#D55E00", "#E69E00", "#009E73"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 8.5, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.edgecolor": "none", "font.family": "Times New Roman", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
})


def gt_boxes(stem):
    """YOLO txt（归一化 cx cy w h）-> 原图像素 xyxy。"""
    from PIL import Image
    iw, ih = Image.open(SSDD_IMG / f"{stem}.jpg").size
    out = []
    for line in (SSDD_LBL / f"{stem}.txt").read_text().split("\n"):
        p = line.split()
        if len(p) >= 5:
            cx, cy, w, h = (float(v) for v in p[1:5])
            out.append([(cx - w / 2) * iw, (cy - h / 2) * ih,
                        (cx + w / 2) * iw, (cy + h / 2) * ih])
    return np.asarray(out, dtype=float).reshape(-1, 4)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    ua = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + \
         ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :] - inter
    return inter / np.clip(ua, 1e-9, None)


def match(pred, gt):
    """贪心匹配（按分数降序，IoU>=IOU_TP），返回每框 TP 标记与未匹配 GT 掩码。"""
    tp = np.zeros(len(pred), dtype=bool)
    used = np.zeros(len(gt), dtype=bool)
    if len(pred) and len(gt):
        order = np.argsort(-pred[:, 4])
        M = iou_matrix(pred[:, :4], gt)
        for i in order:
            j = np.argmax(np.where(used, -1, M[i]))
            if M[i, j] >= IOU_TP:
                tp[i] = True; used[j] = True
    return tp, ~used


def predict(model, img_path):
    r = model.predict(str(img_path), conf=CONF, iou=IOU_NMS, imgsz=640,
                      verbose=False, device=0)[0]
    b = r.boxes
    if b is None or len(b) == 0:
        return np.zeros((0, 5))
    return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], axis=1)


def gray_disp(stem):
    """显示用：灰度 + 0.5–99.5% 线性拉伸（仅显示，不参与评测）。"""
    im = plt.imread(SSDD_IMG / f"{stem}.jpg")
    g = im[..., 0] if im.ndim == 3 else im
    lo, hi = np.percentile(g, (0.5, 99.5))
    return np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1)


def load_models():
    from ultralytics import YOLO
    out = {}
    for key, name in MODELS:
        w = RUNS / key / "weights" / "best.pt"
        if w.exists():
            out[name] = YOLO(str(w))
    return out


def qcert_errors(stem):
    """本文 INT8+QCert 在该场景的 (漏检舰船数, 虚警格点数)。"""
    xy, alarm, g, r = qcert_alarm(stem)
    gd = GUARD_PX / r
    miss = 0
    for b in g:
        on = alarm & (xy[:, 0] >= b[0] - gd) & (xy[:, 0] <= b[2] + gd) & \
             (xy[:, 1] >= b[1] - gd) & (xy[:, 1] <= b[3] + gd)
        miss += int(not on.any())
    inside = np.zeros(len(xy), dtype=bool)
    for b in g:
        inside |= ((xy[:, 0] >= b[0] - gd) & (xy[:, 0] <= b[2] + gd) &
                   (xy[:, 1] >= b[1] - gd) & (xy[:, 1] <= b[3] + gd))
    return miss, int((alarm & ~inside).sum())


def advantage_scene(models):
    """「优势场景」：复现模型 FP+FN 总和减去 QCert(漏检+虚警) 最大的 test 场景（≥1 GT）。
    图注须注明该行按此规则选取、用于展示 QCert 优势；全集定量结果见正文表。"""
    best, best_gap = None, -1
    for lp in sorted(SSDD_LBL.glob("*.txt")):
        gt = gt_boxes(lp.stem)
        if len(gt) == 0:
            continue
        n_sota = 0
        for m in models.values():
            tp, miss = match(predict(m, SSDD_IMG / f"{lp.stem}.jpg"), gt)
            n_sota += int((~tp).sum() + miss.sum())
        gap = n_sota - sum(qcert_errors(lp.stem))
        if gap > best_gap:
            best, best_gap = lp.stem, gap
    print(f"advantage scene {best}: SOTA errors - QCert errors = {best_gap}")
    return best


def qcert_alarm(stem):
    """本文 INT8 OM + QCert：逐场景 λ(α) 下的告警格点（与 Fig.10 同口径）。"""
    d = np.load(DUMPS / f"{stem}.npz")
    meta = json.loads(str(d["meta"]))
    z = d["prob"].astype(np.float64)
    centers = cell_centers(d["head_sizes"], int(meta.get("imgsz", 640)))
    boxes = np.asarray(meta.get("boxes", []), dtype=float).reshape(-1, 4)
    lb = boxes_to_letterbox(boxes, meta) if len(boxes) else None
    valid = content_mask(centers, meta)
    mc, mm, _ = build_omega(centers, lb, guard_px=GUARD_PX, block_px=BLOCK_PX,
                            keep=KEEP, valid_mask=valid)
    lam = calibrate_lambda(z, mc, ALPHA)
    alarm = (z > lam) & valid
    r = meta["ratio"]; px, py = meta["pad"]
    xy = centers.copy()
    xy[:, 0] = (xy[:, 0] - px) / r; xy[:, 1] = (xy[:, 1] - py) / r
    g = boxes.copy()  # meta["boxes"] 已是原图像素坐标（boxes_to_letterbox 的输入）
    return xy, alarm, g, r


def fig_sar(models, extra=None):
    scenes = SCENES + ([(extra, "advantage case")] if extra else [])
    cols = ["GT"] + [n for _, n in MODELS if n in models] + ["Ours INT8 + QCert"]
    n_r, n_c = len(scenes), len(cols)
    fig, axes = plt.subplots(n_r, n_c, figsize=(2.0 * n_c, 1.75 * n_r))
    axes = np.atleast_2d(axes)
    for i, (stem, tag) in enumerate(scenes):
        gt = gt_boxes(stem)
        img = gray_disp(stem)
        for j, cname in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect="auto", zorder=0)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cname, fontsize=8.5, fontweight="bold")
            if cname == "Ours INT8 + QCert":
                xy, alarm, g, r = qcert_alarm(stem)
                inside = np.zeros(len(xy), dtype=bool)
                gd = GUARD_PX / r  # guard 定义在 letterbox(640) 空间，换算到原图像素
                for b in g:  # 与 Fig.10 同口径：GT 框外扩 guard 视为落在舰船上
                    inside |= ((xy[:, 0] >= b[0] - gd) & (xy[:, 0] <= b[2] + gd) &
                               (xy[:, 1] >= b[1] - gd) & (xy[:, 1] <= b[3] + gd))
                hit, fp = alarm & inside, alarm & ~inside
                for b in g:
                    ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False,
                                           ec=C_GT, lw=0.5, zorder=2))
                ax.scatter(xy[fp, 0], xy[fp, 1], s=7, marker="x", c=C_FP, lw=0.7,
                           zorder=3, clip_on=True)
                ax.scatter(xy[hit, 0], xy[hit, 1], s=5, c=C_TP, zorder=4,
                           edgecolors="none", clip_on=True)
                n_hit = sum(int(((xy[hit][:, 0] >= b[0] - gd) & (xy[hit][:, 0] <= b[2] + gd) &
                                 (xy[hit][:, 1] >= b[1] - gd) & (xy[hit][:, 1] <= b[3] + gd)).any())
                            for b in g)
                ax.set_xlabel(f"hit {n_hit}/{len(g)} / FA {int(fp.sum())}", fontsize=7)
                continue
            for b in gt:
                ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False,
                                       ec=C_GT, lw=0.6, zorder=2))
            if cname != "GT":
                pred = predict(models[cname], SSDD_IMG / f"{stem}.jpg")
                tp, miss = match(pred, gt)
                for k, b in enumerate(pred):
                    ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False,
                                           ec=C_TP if tp[k] else C_FP,
                                           lw=0.8 if tp[k] else 0.9, zorder=3))
                for b in gt[miss]:
                    ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False,
                                           ec=C_FN, lw=0.9, ls="--", zorder=3))
                ax.set_xlabel(f"TP {int(tp.sum())} / FP {int((~tp).sum())} / "
                              f"FN {int(miss.sum())}", fontsize=7)
            else:
                ax.set_xlabel(f"{len(gt)} ship" + ("s" if len(gt) != 1 else ""), fontsize=7)
            if j == 0:
                ax.set_ylabel(f"({chr(97 + i)}) {tag}", fontsize=7.5)
            ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)  # 不让标注撑出图像
    handles = [plt.Line2D([], [], c=C_GT, lw=1.2, label="GT"),
               plt.Line2D([], [], c=C_TP, lw=1.2, label="TP (IoU≥0.5) / alarm on ship"),
               plt.Line2D([], [], c=C_FP, lw=1.2, label="FP / false alarm"),
               plt.Line2D([], [], c=C_FN, lw=1.2, ls="--", label="missed ship (FN)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.03, 1, 1], h_pad=0.25, w_pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"fig37_sota_sar.{ext}")
    plt.close(fig)
    print("saved fig37_sota_sar")


def summary(models):
    """统一指标表：复现模型取 test_metrics.json；本文 FP16/INT8 取 E0 板级实测。"""
    rows = []
    for key, name in MODELS:
        f = RUNS / f"{key}_test_metrics.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        d["name"] = name
        if name in models and not (d.get("gflops") and d["gflops"] == d["gflops"]):
            from ultralytics.utils.torch_utils import get_flops
            d["gflops"] = float(get_flops(models[name].model, 640))
        d["latency_ms_gpu"] = bench(models[name]) if name in models else float("nan")
        rows.append(d)
    base = next((r for r in rows if r.get("model") == "yolo11n"), {})
    common = dict(map5095=float("nan"), precision=float("nan"), recall=float("nan"),
                  params_M=base.get("params_M", float("nan")),
                  gflops=base.get("gflops", float("nan")))
    rows.append(dict(name="Ours YOLO11n FP16 (board OM)", map50=98.27,
                     latency_ms_gpu=float("nan"), note="E0 board FP16 OM", **common))
    rows.append(dict(name="Ours INT8 + QCert (board OM)", map50=97.98,
                     latency_ms_gpu=34.68, note="E0/E8 board INT8 OM", **common))
    (RES / "sota_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(json.dumps(rows, indent=1, ensure_ascii=False))


def bench(model, n=50):
    imgs = sorted(SSDD_IMG.glob("*.jpg"))[:n]
    for p in imgs[:5]:
        model.predict(str(p), imgsz=640, verbose=False, device=0)
    t = time.perf_counter()
    for p in imgs:
        model.predict(str(p), imgsz=640, verbose=False, device=0)
    return (time.perf_counter() - t) / len(imgs) * 1000


if __name__ == "__main__":
    models = load_models()
    print("loaded:", list(models))
    extra = advantage_scene(models) if "--no-hard" not in sys.argv else None
    print("advantage scene:", extra)
    fig_sar(models, extra)
    summary(models)


