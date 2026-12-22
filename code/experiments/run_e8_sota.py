"""E8-SOTA：在同划分复现的公开检测器上重跑 E8 的检测力/误警协议。

每个检测器先导出无 NMS 的 FP32 ONNX，用 ``board.dump_scores_ort`` 产出与板级 dump
同格式的密集分数场（.npz），再复用 ``run_e8._dump_scenes`` / ``_eval_thresholding``：
- mode="global"     : 全 232 图杂波池的 (1-α) 分位，单一 λ（E8「全局阈值」行口径）
- mode="qcert_fp16" : 逐场景 λ(x)（QCert 逐场景模式，此处为 FP32 分数场）
输出 code/results/e8_sota/<model>.json。

用法（在 code/ 目录下）::

    python -m experiments.run_e8_sota --models yolov8n yolo12n
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
CODE = HERE.parents[1]          # code/
ASC = CODE.parent / "asc-sar"
RESULTS = CODE / "results" / "e8_sota"
IMAGES = ASC / "datasets" / "ssdd" / "images" / "test"
LABELS = ASC / "datasets" / "ssdd" / "labels" / "test"
RUNS = ASC / "runs" / "sota_compare"
ALPHAS = (1e-3, 1e-4)

sys.path.insert(0, str(CODE))
from experiments.run_e8 import _dump_scenes, _eval_thresholding  # noqa: E402
from experiments.common import json_dump  # noqa: E402


def export_onnx(weights: Path) -> Path:
    from ultralytics import YOLO
    out = weights.with_suffix(".onnx")
    if out.exists():
        return out
    YOLO(str(weights)).export(format="onnx", imgsz=640, batch=1, half=False, nms=False,
                              simplify=True, opset=12, dynamic=False, device="cpu")
    return out


def dump(onnx: Path, out_dir: Path) -> None:
    if (out_dir / "manifest.json").exists():
        return
    subprocess.run([sys.executable, "-m", "board.dump_scores_ort", "--model", str(onnx),
                    "--images", str(IMAGES), "--labels", str(LABELS), "--out", str(out_dir)],
                   cwd=CODE, check=True)


def evaluate(model: str) -> dict:
    weights = RUNS / model / "weights" / "best.pt"
    onnx = export_onnx(weights)
    dump_dir = ASC / "results" / f"scores_ssdd_{model}_fp32"
    dump(onnx, dump_dir)
    recs = _dump_scenes(dump_dir, dump_dir, LABELS)
    res = {"model": model, "n_scenes": len(recs), "n_boxes": int(sum(r["n_boxes"] for r in recs)),
           "alpha": {}}
    for alpha in ALPHAS:
        res["alpha"][str(alpha)] = {
            "global": _eval_thresholding(recs, alpha, "global"),
            "qcert_per_scene": _eval_thresholding(recs, alpha, "qcert_fp16"),
        }
    json_dump(res, RESULTS / f"{model}.json")
    g, q = res["alpha"]["0.001"]["global"], res["alpha"]["0.001"]["qcert_per_scene"]
    print(f"[{model}] global: Pd={g['pd']:.4f} Pfa={g['pfa']:.3e} | "
          f"qcert: Pd={q['pd']:.4f} Pfa={q['pfa']:.3e}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolov8n", "yolo12n"])
    args = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        evaluate(m)


if __name__ == "__main__":
    main()
