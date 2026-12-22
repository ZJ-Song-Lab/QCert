"""SOTA 同划分复现：在与本文基线相同的 SSDD 划分/超参下训练公开检测器。

协议与 asc-sar/runs/yolo11n_ssdd/args.yaml 一致：
  epochs=100, batch=8, imgsz=640, seed=0, workers=4, patience=30, close_mosaic=10
差异仅两处工程项：amp=True（原基线关 AMP 只为避免联网下载校验权重）、cache=True（818 张小数据集常驻内存）。
为使对照严格同协议，YOLO11n 也用本脚本重训一遍（name=yolo11n），表中以该行为"本文基座（同协议）"。
RT-DETR-L 在 4 GB 显存下若 OOM，自动退到 batch=4（记录在 args.yaml 中，论文表格注明）。

用法：python train_sota.py --models yolo11n yolov8n yolov10n yolo12n rtdetr-l
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

MODELS = {
    "yolo11n": "yolo11n.pt",
    "yolov8n": "yolov8n.pt",
    "yolov10n": "yolov10n.pt",
    "yolo12n": "yolo12n.pt",
    "rtdetr-l": "rtdetr-l.pt",
}
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "ssdd.yaml"
OUT = ROOT / "runs" / "sota_compare"


def train_one(name, epochs, device, resume=False):
    weights = MODELS[name]
    common = dict(data=str(DATA), epochs=epochs, imgsz=640, device=device, workers=4,
                  seed=0, patience=30, close_mosaic=10, project=str(OUT), name=name,
                  exist_ok=True, plots=True, cache=True)
    amp = True
    batch = 8
    last = OUT / name / "weights" / "last.pt"
    if resume and last.exists():  # 断点续训：沿用原 run 的 args（含 epochs）
        print(f"[{name}] resume from {last}")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        try:
            model = YOLO(str(ROOT / weights) if (ROOT / weights).exists() else weights)
            model.train(batch=batch, amp=amp, **common)
        except RuntimeError as e:  # CUDA OOM
            if "out of memory" not in str(e).lower():
                raise
            print(f"[{name}] OOM at batch={batch}; retry with batch=4 + AMP")
            import torch
            torch.cuda.empty_cache()
            model = YOLO(str(ROOT / weights) if (ROOT / weights).exists() else weights)
            batch, amp = 4, True
            model.train(batch=batch, amp=amp, **common)
    metrics = model.val(data=str(DATA), split="test", project=str(OUT), name=name, exist_ok=True)
    from ultralytics.utils.torch_utils import get_flops
    n_params = sum(p.numel() for p in model.model.parameters())
    gflops = float(get_flops(model.model, 640))
    res = dict(model=name, weights=weights, batch=batch, amp=amp, epochs=epochs,
               map50=float(metrics.box.map50), map5095=float(metrics.box.map),
               precision=float(metrics.box.mp), recall=float(metrics.box.mr),
               params_M=float(n_params) / 1e6, gflops=gflops,
               best=str(OUT / name / "weights" / "best.pt"))
    (OUT / f"{name}_test_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{name}] test mAP50={res['map50']:.4f} mAP50-95={res['map5095']:.4f} "
          f"P={res['precision']:.4f} R={res['recall']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true", help="存在 last.pt 的模型断点续训")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        train_one(name, args.epochs, args.device, resume=args.resume)


if __name__ == "__main__":
    main()
