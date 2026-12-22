"""HRSID 第二数据集：与 SSDD 基线同协议训练 YOLO11n（泛化实验用）。

协议与 train_sota.py 一致：epochs=100, batch=8, imgsz=640, seed=0, workers=4,
patience=30, close_mosaic=10, amp=True。仅 cache=False（HRSID 训练集 3922 张 800x800，
常驻内存约 7.5 GB）。数据划分沿用数据集现有的 train/val/test = 3922/561/1121。

用法：python train_hrsid.py [--resume]
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "hrsid.yaml"
OUT = ROOT / "runs" / "hrsid"
NAME = "yolo11n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    last = OUT / NAME / "weights" / "last.pt"
    if args.resume and last.exists():
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(str(ROOT / "yolo11n.pt"))
        model.train(data=str(DATA), epochs=args.epochs, batch=8, imgsz=640,
                    device=args.device, workers=4, seed=0, patience=30, close_mosaic=10,
                    amp=True, cache=False, project=str(OUT), name=NAME, exist_ok=True)
    metrics = model.val(data=str(DATA), split="test", project=str(OUT), name=NAME, exist_ok=True)
    res = dict(model=NAME, data="hrsid", batch=8, amp=True, epochs=args.epochs,
               map50=float(metrics.box.map50), map5095=float(metrics.box.map),
               precision=float(metrics.box.mp), recall=float(metrics.box.mr),
               best=str(OUT / NAME / "weights" / "best.pt"))
    (OUT / f"{NAME}_test_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{NAME}] HRSID test mAP50={res['map50']:.4f} mAP50-95={res['map5095']:.4f} "
          f"P={res['precision']:.4f} R={res['recall']:.4f}")


if __name__ == "__main__":
    main()
