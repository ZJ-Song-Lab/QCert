"""E8 补充实验：QCert 运行模式矩阵（含场景自举置信区间）与调优 CA-CFAR。

1. **模式矩阵**：在 232 个真板分数场上，对 {FP16, INT8} × {逐场景, 全局} ×
   {α=1e-3, 1e-4} 四种组合给出合并 P_d / P_fa，并对 P_fa、P_d 做场景级
   自举（按场景重采样，保留场景内相关性）得到 95% 置信区间。
2. **调优 CA-CFAR**：对像素域 CA-CFAR 做窗口网格搜索（保护单元 × 参考窗宽 ×
   三种杂波模型），网格在测试集上直接选取，对基线有利。

    python -m experiments.run_e8_extra
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import norm

from qcert.pfa_eval import boxes_to_letterbox, cell_centers, content_mask
from qcert.cfar import _box_sum, cfar_alpha, ring_kernel

from .common import RESULTS, gt_for, json_dump, load_pairs, read_yolo_xyxy
from .run_e8 import _scene_record

ALPHAS = (1e-3, 1e-4)
ASC = Path(__file__).resolve().parents[2] / "asc-sar"
DEFAULTS = {
    "fp16": ASC / "results" / "scores_ssdd_fp16",
    "int8": ASC / "results" / "scores_ssdd_int8",
    "labels": ASC / "datasets" / "ssdd" / "labels" / "test",
    "images": ASC / "datasets" / "ssdd" / "images" / "test",
}


# ------------------------------------------------------------------ 模式矩阵
def _build_recs(fp16, int8, labels):
    pairs = load_pairs(fp16, int8, verbose=False)
    recs = []
    for i, (stem, f32, q) in enumerate(pairs):
        boxes = gt_for(stem, labels, f32.meta)
        centers = (np.asarray(f32.centers, dtype=np.float64)
                   if f32.centers is not None else
                   cell_centers(f32.head_sizes, int(f32.meta.get("imgsz", 640))))
        lb = boxes_to_letterbox(boxes, f32.meta) if len(boxes) else boxes
        z8 = q.z() if q.is_int8 else f32.z()
        recs.append(_scene_record(centers, lb, f32.z(), z8, i, "all",
                                  keep=0.5, valid_mask=content_mask(centers, f32.meta)))
    return recs


def _per_scene_counts(recs, alpha, key, mode):
    lam_g = float(np.quantile(np.concatenate([r[key][r["cal"]] for r in recs]), 1.0 - alpha))
    rows = []
    for r in recs:
        z = r[key]
        lam = lam_g if mode == "global" else float(np.quantile(z[r["cal"]], 1.0 - alpha))
        det = z > lam
        rows.append((int((det & r["meas"]).sum()), int(r["n_meas"]),
                     int(sum(int((det & bm).any()) for bm in r["box_masks"])), int(r["n_boxes"])))
    return np.asarray(rows, dtype=np.int64)


def _boot(rows, n_boot, rng):
    pfa, pd = [], []
    n = len(rows)
    for _ in range(n_boot):
        s = rows[rng.integers(0, n, n)].sum(0)
        pfa.append(s[0] / s[1])
        pd.append(s[2] / s[3])
    return np.asarray(pfa), np.asarray(pd)


def mode_matrix(recs, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for key in ("z_fp16", "z_int8"):
        for mode in ("per_scene", "global"):
            for ai, alpha in enumerate(ALPHAS):
                rows = _per_scene_counts(recs, alpha, key, mode)
                s = rows.sum(0)
                bp, bd = _boot(rows, n_boot, rng)
                out[f"{key}|{mode}|{alpha:g}"] = {
                    "pfa": float(s[0] / s[1]), "pfa_lo": float(np.quantile(bp, 0.025)),
                    "pfa_hi": float(np.quantile(bp, 0.975)), "pfa_over_alpha": float(s[0] / s[1] / alpha),
                    "pd": float(s[2] / s[3]), "pd_lo": float(np.quantile(bd, 0.025)),
                    "pd_hi": float(np.quantile(bd, 0.975)),
                    "n_fa": int(s[0]), "n_meas": int(s[1]), "n_hit": int(s[2]), "n_box": int(s[3]),
                }
    return out


# ------------------------------------------------------------------ 调优 CFAR
def _load_pixels(images, labels, stems):
    import cv2
    pix = []
    for s in stems:
        cand = sorted(Path(images).glob(f"{s}.*"))
        if not cand:
            continue
        img = cv2.imread(str(cand[0]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        boxes = read_yolo_xyxy(Path(labels) / f"{s}.txt", img.shape[1], img.shape[0])
        if not len(boxes):
            continue
        pix.append({"img": img.astype(np.float64), "boxes": boxes})
    return pix


def _score(det, boxes, shape, margin):
    """P_fa 只在杂波像素（GT 框外扩）上统计；判决区剔除参考窗不完整的图像边界。"""
    h, w = shape
    valid = np.zeros((h, w), dtype=bool)
    valid[margin:h - margin, margin:w - margin] = True
    clutter = valid.copy()
    for b in boxes:
        x1, y1 = max(0, int(np.floor(b[0])) - margin), max(0, int(np.floor(b[1])) - margin)
        x2, y2 = min(w - 1, int(np.ceil(b[2])) + margin), min(h - 1, int(np.ceil(b[3])) + margin)
        clutter[y1:y2 + 1, x1:x2 + 1] = False
    hit = sum(int(det[int(np.floor(b[1])):int(np.ceil(b[3])) + 1,
                      int(np.floor(b[0])):int(np.ceil(b[2])) + 1].any()) for b in boxes)
    return int((det & clutter).sum()), int(clutter.sum()), hit, len(boxes)


def tune_cfar(pix, alphas, guards, trains, min_area_note=None):
    """三种杂波模型 × (guard, train) 网格。积分图与阈值无关，每个窗口组合只算一次。"""
    out = []
    for g in guards:
        for t in trains:
            k = ring_kernel(g, t)
            n_train = int(k.sum())
            margin = g + t
            acc = {v: {a: [0, 0, 0, 0] for a in alphas} for v in ("exp", "rayleigh", "loggauss")}
            for p in pix:
                img, boxes, shape = p["img"], p["boxes"], p["img"].shape
                x = np.log1p(img)
                sums = {"exp": (_box_sum(img, k), None),
                        "rayleigh": (_box_sum(img * img, k), None),
                        "loggauss": (_box_sum(x, k), _box_sum(x * x, k))}
                for a in alphas:
                    dets = {
                        "exp": img > cfar_alpha(n_train, a) * sums["exp"][0] / n_train,
                        "rayleigh": img > np.sqrt(-np.log(a) * sums["rayleigh"][0] / n_train),
                    }
                    mu = sums["loggauss"][0] / n_train
                    var = np.maximum(sums["loggauss"][1] / n_train - mu * mu, 1e-12)
                    dets["loggauss"] = x > mu + norm.ppf(1.0 - a) * np.sqrt(var)
                    for v, d in dets.items():
                        s = _score(d, boxes, shape, margin)
                        acc[v][a] = [m + n for m, n in zip(acc[v][a], s)]
            for v in acc:
                for a in alphas:
                    nfa, ncl, hit, nb = acc[v][a]
                    out.append({"variant": v, "guard": g, "train": t, "n_train": n_train,
                                "alpha": a, "pfa": nfa / ncl, "pfa_over_alpha": nfa / ncl / a,
                                "pd": hit / nb, "n_hit": hit, "n_box": nb})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fp16", default=str(DEFAULTS["fp16"]))
    ap.add_argument("--int8", default=str(DEFAULTS["int8"]))
    ap.add_argument("--labels", default=str(DEFAULTS["labels"]))
    ap.add_argument("--images", default=str(DEFAULTS["images"]))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--skip-cfar", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "e8"))
    args = ap.parse_args(argv)

    recs = _build_recs(args.fp16, args.int8, args.labels)
    print(f"[e8-extra] {len(recs)} 个场景")
    modes = mode_matrix(recs, args.n_boot)
    json_dump({"n_scene": len(recs), "n_boot": args.n_boot, "modes": modes},
              Path(args.out) / "e8_mode_matrix.json")
    print("\n== 模式矩阵（P_fa 的 95% 场景自举 CI，单位 α 的倍数）==")
    for name, m in modes.items():
        a = float(name.split("|")[-1])
        print(f"{name:28s} P_d {m['pd']:.4f} [{m['pd_lo']:.4f},{m['pd_hi']:.4f}]  "
              f"P_fa {m['pfa_over_alpha']:.3f}α "
              f"[{m['pfa_lo'] / a:.3f},{m['pfa_hi'] / a:.3f}]α")

    if args.skip_cfar:
        return
    stems = sorted(p.stem for p in Path(args.fp16).glob("*.npz"))
    pix = _load_pixels(args.images, args.labels, stems)
    print(f"\n[e8-extra] CA-CFAR：{len(pix)} 张真图")
    grid = tune_cfar(pix, ALPHAS, guards=(0, 1, 2, 4, 6), trains=(2, 4, 8, 16, 32))
    best = {}
    for a in ALPHAS:
        cand = [r for r in grid if r["alpha"] == a and r["pfa"] <= 2.0 * a]
        best[f"{a:g}"] = max(cand, key=lambda r: r["pd"]) if cand else None
    legacy = [r for r in grid if r["guard"] == 2 and r["train"] == 8 and r["variant"] == "exp"]
    json_dump({"n_image": len(pix), "grid": grid, "best_in_band": best, "legacy_setting": legacy},
              Path(args.out) / "e8_cfar_tuned.json")
    print("\n== 调优 CA-CFAR（P_fa ≤ 2α 内取 P_d 最大）==")
    for a, r in best.items():
        print(f"α={a}: {r}")
    print("旧设置（exp, guard=2, train=8，含边界剔除）:")
    for r in legacy:
        print(f"  α={r['alpha']:g}: P_d {r['pd']:.4f}  P_fa {r['pfa_over_alpha']:.3f}α")


if __name__ == "__main__":
    main()
