"""E8-HRSID：第二数据集（HRSID，高分三号）上的 QCert 运行模式矩阵与调优 CA-CFAR。

协议与 ``run_e8_extra`` 相同（Omega 划分、全局/逐场景 λ、场景级自举 CI、
CA-CFAR 25 组窗口 × 3 种杂波模型网格）。差异只在分数场来源：HRSID 模型未上板，
分数场由主机端 onnxruntime dump（``board.dump_scores_ort``，letterbox 预处理与板级
一致）给出——``--fp32`` 取 FP32 ONNX 的 dump，``--int8`` 取 INT8（ORT 静态量化）ONNX 的 dump。
ORT dump 不带整数域原始码 ``s_q``，故 INT8 列直接取 ``--int8`` 目录的 z。

用法（在 code/ 目录下）::

    python -m experiments.run_e8_hrsid --fp32 <dir> --int8 <dir> --labels <dir> \\
        --images <dir> --out results/e8_hrsid [--skip-cfar]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qcert.pfa_eval import boxes_to_letterbox, cell_centers, content_mask

from .common import RESULTS, gt_for, json_dump, load_pairs
from .run_e8 import _scene_record
from .run_e8_extra import ALPHAS, _load_pixels, _per_scene_counts, _boot, tune_cfar

ASC = Path(__file__).resolve().parents[2] / "asc-sar"
HRSID = Path("D:/SAR datasetS/HRSID")
DEFAULTS = {
    "fp32": ASC / "results" / "scores_hrsid_fp32",
    "int8": ASC / "results" / "scores_hrsid_int8",
    "labels": HRSID / "labels" / "test",
    "images": HRSID / "images" / "test",
}


DUP_STEM = "P0116_4200_5000_9000_9800"   # 与训练集切片 P0115_... 像素内容重复，剔除


def export_and_dump(weights: Path, fp32_dir: Path, int8_dir: Path, images: str, labels: str):
    """导出无 NMS 的 FP32 ONNX 与 INT8（ORT 静态量化，训练集校准）ONNX，各 dump 一份分数场。"""
    import subprocess
    import sys

    from ultralytics import YOLO

    common = dict(format="onnx", imgsz=640, batch=1, half=False, nms=False,
                  simplify=True, opset=12, dynamic=False, device="cpu")
    wdir = weights.parent
    # INT8 导出内部会先写出 FP32 的 best.onnx 再原地量化，故 INT8 必须先导出
    int8_p, fp32_p = wdir / "best_int8.onnx", wdir / "best.onnx"
    if not int8_p.exists():
        Path(YOLO(str(weights)).export(data=str(ASC / "datasets" / "hrsid.yaml"),
                                       split="train", int8=True, **common))
    if not fp32_p.exists():
        Path(YOLO(str(weights)).export(**common))
    for onnx, out in ((fp32_p, fp32_dir), (int8_p, int8_dir)):
        if (out / "manifest.json").exists():
            continue
        subprocess.run([sys.executable, "-m", "board.dump_scores_ort", "--model", str(onnx),
                        "--images", images, "--labels", labels, "--out", str(out)],
                       cwd=str(ASC.parent / "code"), check=True)
        (out / f"{DUP_STEM}.npz").unlink(missing_ok=True)


def _build_recs(fp32, int8, labels):
    pairs = load_pairs(fp32, int8, verbose=False)
    recs = []
    for i, (stem, f32, q) in enumerate(pairs):
        boxes = gt_for(stem, labels, f32.meta)
        centers = (np.asarray(f32.centers, dtype=np.float64)
                   if f32.centers is not None else
                   cell_centers(f32.head_sizes, int(f32.meta.get("imgsz", 640))))
        lb = boxes_to_letterbox(boxes, f32.meta) if len(boxes) else boxes
        recs.append(_scene_record(centers, lb, f32.z(), q.z(), i, "all",
                                  keep=0.5, valid_mask=content_mask(centers, f32.meta)))
    return recs


def mode_matrix(recs, n_boot, seed=0):
    """合并 P_d / P_fa + 场景自举 CI + 逐场景 P_fa 离散度（>2α 违约场景占比）。"""
    rng = np.random.default_rng(seed)
    out = {}
    for key in ("z_fp16", "z_int8"):
        for mode in ("per_scene", "global"):
            for alpha in ALPHAS:
                rows = _per_scene_counts(recs, alpha, key, mode)
                s = rows.sum(0)
                bp, bd = _boot(rows, n_boot, rng)
                ok = rows[:, 1] > 0
                pfa_s = rows[ok, 0] / rows[ok, 1]
                out[f"{key}|{mode}|{alpha:g}"] = {
                    "pfa": float(s[0] / s[1]), "pfa_over_alpha": float(s[0] / s[1] / alpha),
                    "pfa_lo": float(np.quantile(bp, 0.025)),
                    "pfa_hi": float(np.quantile(bp, 0.975)),
                    "pd": float(s[2] / s[3]),
                    "pd_lo": float(np.quantile(bd, 0.025)),
                    "pd_hi": float(np.quantile(bd, 0.975)),
                    "scene_pfa_median": float(np.median(pfa_s)),
                    "scene_pfa_max": float(pfa_s.max()),
                    "frac_scene_over_2alpha": float((pfa_s > 2 * alpha).mean()),
                    "n_fa": int(s[0]), "n_meas": int(s[1]),
                    "n_hit": int(s[2]), "n_box": int(s[3]),
                }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", default=str(v))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--skip-cfar", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "e8_hrsid"))
    ap.add_argument("--weights", default=None,
                    help="best.pt：给定且 dump 目录无 manifest 时先导出 ONNX 并 dump 分数场")
    args = ap.parse_args(argv)

    if args.weights:
        export_and_dump(Path(args.weights), Path(args.fp32), Path(args.int8),
                        args.images, args.labels)

    recs = _build_recs(args.fp32, args.int8, args.labels)
    print(f"[e8-hrsid] {len(recs)} 个场景, {sum(r['n_boxes'] for r in recs)} 艘舰船")
    modes = mode_matrix(recs, args.n_boot)
    json_dump({"dataset": "HRSID", "n_scene": len(recs), "n_boot": args.n_boot,
               "modes": modes}, Path(args.out) / "e8_mode_matrix.json")
    print("\n== 模式矩阵（合并 P_d / P_fa，P_fa 单位 α）==")
    for name, m in modes.items():
        a = float(name.split("|")[-1])
        print(f"{name:26s} P_d {m['pd']:.4f} [{m['pd_lo']:.4f},{m['pd_hi']:.4f}]  "
              f"P_fa {m['pfa_over_alpha']:.3f}α "
              f"[{m['pfa_lo'] / a:.3f},{m['pfa_hi'] / a:.3f}]α  "
              f"场景>2α {m['frac_scene_over_2alpha']:.1%}  "
              f"场景中位 {m['scene_pfa_median'] / a:.2f}α")

    if args.skip_cfar:
        return
    stems = sorted(p.stem for p in Path(args.fp32).glob("*.npz"))
    pix = _load_pixels(args.images, args.labels, stems)
    print(f"\n[e8-hrsid] CA-CFAR：{len(pix)} 张图")
    grid = tune_cfar(pix, ALPHAS, guards=(0, 1, 2, 4, 6), trains=(2, 4, 8, 16, 32))
    best = {}
    for a in ALPHAS:
        cand = [r for r in grid if r["alpha"] == a and r["pfa"] <= 2.0 * a]
        best[f"{a:g}"] = max(cand, key=lambda r: r["pd"]) if cand else None
    json_dump({"n_image": len(pix), "grid": grid, "best_in_band": best},
              Path(args.out) / "e8_cfar_tuned_grid.json")
    for a, r in best.items():
        print(f"α={a}: " + (f"P_d {r['pd']:.4f}  P_fa {r['pfa_over_alpha']:.3f}α  "
                           f"({r['variant']}, guard={r['guard']}, train={r['train']})" if r else "none"))


if __name__ == "__main__":
    main()
