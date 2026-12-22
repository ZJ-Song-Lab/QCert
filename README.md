<div align="center">

# QCert: Making False-Alarm Guarantees Survive Integer Quantization for On-Board SAR Ship Detection

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Detector](https://img.shields.io/badge/Detector-YOLO11n-green)
![Hardware](https://img.shields.io/badge/Hardware-Ascend%20310B-red)
![Datasets](https://img.shields.io/badge/Datasets-SSDD%20%7C%20HRSID-lightgrey)
![Status](https://img.shields.io/badge/Paper-Under%20Review-orange)

**We do not propose a new detector; we make existing detectors dare to promise their false-alarm rate on fixed-point hardware.**

</div>

<p align="center">
  <img src="paper/figs/graphical_abstract.png" width="92%" alt="QCert graphical abstract">
</p>

---

## 中文简介

可部署的 SAR 舰船检测器在浮点域标定、在定点 NPU 上执行，而验收口径 mAP 恰好看不见这一错配：mAP 是对全排序的积分，误警率 $P_{fa}=10^{-3}$ 是 99.9% 分位——int8 量化恰好只扰动尾部。**QCert 把误警率契约搬进整数算术**：① 闭式界（Prop.2）把逐层 scale 传播为 $P_{fa}$ 漂移；② 无除法整数判决层使契约在部署图上按构造成立、host 退出推理回路；③ 免数据阈值搬运——仅凭两份 scale 表把整数阈值在量化配置/校准集间搬运，零数据、零重标定。在 Atlas 200I DK A2（Ascend 310B）上的板级实测：搬运后 $P_{fa}$ 漂移 0.03–0.08 dex（不换算高达 2.56 dex，约 366 倍）；同 `.om` 逐 bit 可复现；40 min 热稳态 P99 跨窗极差 0.69%/1.76%；粗糙海况候选负载降 4.7–4.9 倍；INT8 提速 1.31×；检测兼容无损（$P_d$ 0.989，约为全网格调优像素域 CA-CFAR 0.498 的 2 倍）；同一对照在第二数据集 HRSID（高分三号）上复核成立（$P_d$ 0.980 对 0.774，$P_{fa}$ $1.015\alpha$）。**阈值应当活在它被执行的那个数域里。**

## Abstract

Deployable SAR ship detectors are calibrated in floating point but executed on fixed-point NPUs — and the acceptance metric, mAP, is blind to the mismatch: mAP integrates over the full ranking, whereas the false-alarm rate $P_{fa}=10^{-3}$ lives at the 99.9th percentile, exactly the region that int8 quantization perturbs through denominator granularity, accumulated rounding, and potential output saturation. We move the false-alarm contract into integer arithmetic. First, we derive a closed-form bound (Prop. 2) that propagates per-layer scale factors to $P_{fa}$ drift. Second, we give a division-free integer decision rule and a histogram-based integer quantile estimator, so the contract holds by construction on the deployed graph and the host leaves the inference loop. Third, thresholds are transported across quantization configurations and calibration sets using only two scale tables — **zero data, zero re-calibration**; this transport is a pure function between integer lattices and is therefore *nowhere defined on floating-point GPUs*. On an Atlas 200I DK A2 (Ascend 310B) board we report: transported-threshold $P_{fa}$ drift of 0.03–0.08 dex versus 2.56 dex (~366×) without conversion; bit-exact reruns of the deployed graph; P99-latency cross-window spread of 0.69%/1.76% over 40-minute continuous loads; a 4.7–4.9× candidate-load reduction under rough seas; a 1.31× INT8 speedup; and end-to-end compatibility with $P_d=0.989$ (about 2× the fully grid-tuned pixel-domain CA-CFAR at 0.498). The same comparison holds on a second dataset, HRSID (Gaofen-3), using host-side score fields ($P_d=0.980$ versus 0.774, $P_{fa}=1.015\alpha$).

## Highlights

- A closed-form bound propagates int8 scale factors into false-alarm drift
- A division-free integer rule keeps the false-alarm contract on the NPU graph
- Thresholds move across quantization configs with no data or re-calibration
- On Ascend 310B, false-alarm drift is 0.03–0.08 dex versus 2.56 dex unconverted
- Bit-exact reruns and 1.31× INT8 speedup with detection accuracy preserved

## Key Results at a Glance

| Claim | Number | Paper section |
|---|---|---|
| mAP is blind to the tail | ΔmAP50 = −0.29 pt vs $R=1.0255$ | §4.2 |
| Threshold transport | converted: 676 background crossings vs 229,857 when reusing old codes ($P_{fa}$ 0.3656 ≈ 366× nominal); $D_{fa}$ 0.03–0.08 dex vs 2.56 dex | §4.4 / Tables 8–9 |
| Integer determinism | bit-exact rate 1.0; cross-implementation disagreement 5.8×10⁻⁴ | §4.3 |
| Thermal stability | 40 min continuous replay, P99 max drift 0.69%/1.76% (INT8/FP16), 8 windows zero alarm-count change | §4.5 / Tables 10–11 |
| Load coupling | per-image quantiles cut high-texture candidate load 4.67×/4.93×; decision layer 0.024 ms; INT8 speedup 1.31× | §4.5 / Table 14 |
| Compatibility | $P_d$ 0.987–0.989 vs 0.498 grid-tuned CA-CFAR; ΔmAP −0.29 | §4.6 / Tables 15–16 |
| Second dataset | HRSID (Gaofen-3): INT8 global $P_d$ 0.980 vs tuned CA-CFAR 0.774, $P_{fa}$ $1.015\alpha$ | §4.6 / Table 19 |
| Bound & scaling | Prop. 2 closed-form bound and $\Delta\ln P_{fa}\sim\varepsilon_\sigma^2$ scaling verified | §4.3 |

## Method Overview

QCert attaches an integer-only decision layer to the detector output. Calibration is done in the source configuration; on configuration switch, only the integer threshold is re-encoded from the two scale tables; inference runs the target configuration only.

<table>
  <tr>
    <td align="center"><img src="paper/figs/01_architecture.png" width="100%"><br><b>Fig. 1</b> Overall architecture: source-side calibration, configuration switch, per-position integer decision.</td>
    <td align="center"><img src="paper/figs/02_scale_transfer.png" width="100%"><br><b>Fig. 2</b> Cross-configuration threshold re-encoding (Eq. 3.26).</td>
    <td align="center"><img src="paper/figs/03_integer_gate.png" width="100%"><br><b>Fig. 3</b> Division-free integer decision over three aligned scales (Eq. 3.21).</td>
  </tr>
</table>

## Key Figures

<table>
  <tr>
    <td align="center"><img src="paper/figs/sample_transport.png" width="100%"><br>Threshold transport, three-way per-scene comparison (E5, scene 000561): transported (1 FA) vs reused (17 FA) vs oracle (14 FA).</td>
    <td align="center"><img src="paper/figs/fig33_sota_compare.png" width="100%"><br>Comparison with SOTA / related work: (a) SSDD mAP50, (b) audit-dimension coverage, (c) $P_d@10^{-3}$ on board.</td>
  </tr>
  <tr>
    <td align="center"><img src="paper/figs/fig32_ablation_summary.png" width="100%"><br>Ablation summary (E9): normalization $h_0$, stratified calibration, global vs per-scene calibration.</td>
    <td align="center"><img src="paper/figs/sample_det_mosaic.png" width="100%"><br>Detections under the per-scene integer threshold (E0, INT8 OM, $\alpha=10^{-3}$): hits in GT boxes, single-digit false alarms.</td>
  </tr>
</table>

## Repository Layout

```
.
├── code/                          # Core library + all experiments
│   ├── qcert/                     # QCert core: audit / cfar / decision / pfa_eval / qint /
│   │                              #   scale_table / scores / seastate / thermal / transfer
│   ├── experiments/               # E0–E9 scripts (run_e*.py) + all figure generators
│   ├── board/                     # Board dump / latency / stress scripts (Atlas 200I DK A2)
│   ├── tests/                     # Unit & smoke tests
│   ├── config/  specs/  dumps/    # E5 calibration configs, scale tables, layer dumps
│   └── results/                   # ★ All experiment results (CSV/JSON/MD), one folder per E
├── asc-sar/                       # Deployment chain (train → ONNX → AMCT INT8 → ATC → board)
│   ├── train.py  train_hrsid.py  train_sota.py  export_onnx.py
│   ├── datasets/                  # SSDD / HRSID preparation + yaml (ssdd.yaml, hrsid.yaml)
│   ├── deploy/                    # amct_ptq.py, atc_convert.sh, acl_infer.py, probes
│   ├── models/                    # INT8/sim ONNX + scale JSONs
│   ├── runs/                      # Trained weights + val/test metrics (SSDD / HRSID / SOTA)
│   └── results/                   # Score-field dumps, quantization logs, saturation audits
├── paper/                         # Paper sources, figures, LaTeX pipeline, compiled PDFs
│   ├── 10_方法章节.md … 16_参考文献.md    # Chapter sources (Chinese)
│   ├── 20_论文全文_插图版.md              # Compilation input (figures embedded)
│   ├── 实验总结.md                        # Experiment logbook (all numbers + provenance)
│   ├── figs/                             # All paper figures (PNG + vector PDF)
│   ├── latex/                            # build_paper.py + elsarticle main.tex
│   └── QCert论文_AppliedSoftComputing格式.pdf   # Compiled submission PDF
└── elsarticle/                    # elsarticle template + English chapter drafts + references.bib
```

## Reproducibility

### 0. Requirements

```bash
# Host experiments (Windows / Linux, Python 3.12)
pip install ultralytics==8.4.189 onnxruntime==1.19.2 numpy scipy pandas matplotlib pyyaml tqdm
```

- **Board**: Atlas 200I DK A2 (Ascend 310B), CANN 7.0.RC1, AMCT + ATC toolchain.
- **Paper build**: MiKTeX (XeLaTeX) + pandoc 3.11 + Windows fonts (SimSun / Segoe UI Symbol).

### 1. Datasets

| Dataset | Source | Prep |
|---|---|---|
| SSDD (1160 SAR images, RadarSat-2 / TerraSAR-X / Sentinel-1) | [official release](https://github.com/Tian-Zhang-2021/SSDD) | `python asc-sar/datasets/prepare_ssdd.py` → `ssdd.yaml` |
| HRSID (5604 high-res Gaofen-3 slices) | [official release](https://github.com/chaozhong2010/HRSID) | `python asc-sar/datasets/prepare_hrsid.py` → `hrsid.yaml` |

Both yaml files assume the dataset folders are placed under `D:\SAR datasetS\` (configurable).

### 2. Training (same protocol everywhere: 100 epochs, imgsz=640, batch=8, seed=0, AMP)

```bash
python asc-sar/train.py          # YOLO11n on SSDD  (928 train / 232 test)
python asc-sar/train_hrsid.py    # YOLO11n on HRSID (3922 / 561 / 1121 local split)
python asc-sar/train_sota.py     # YOLOv8n / YOLOv10n / YOLO12n / RT-DETR-L / YOLO11n, same split
```

Trained weights and test metrics: `asc-sar/runs/`.

### 3. ONNX export + INT8 quantization (board)

```bash
python asc-sar/export_onnx.py            # FP32 ONNX (no NMS, three dense heads)
python asc-sar/deploy/amct_ptq.py        # AMCT static INT8 calibration → _scale.json
bash asc-sar/deploy/atc_convert.sh       # ATC → single static .om (decision layer fused)
python asc-sar/deploy/acl_infer.py       # board inference + score dumps
```

### 4. Experiments E0–E9

Every script writes its outputs under `code/results/<exp>/` (CSV + JSON + MD triplets). No board is required for E0/E1/E4/E9 (dumps or synthetic data); E2/E3/E5/E6/E7/E8 consume the provided board dumps.

| Experiment | Script | Output folder | Paper section |
|---|---|---|---|
| E0 existence | `run_e0.py` | `code/results/e0/` | §4.2 quantization itself is safe; mAP vs $P_{fa}$ decoupling |
| E1 error bound | `run_e1.py` | `code/results/e1/` | §4.3 Prop. 2 closed-form bound holds on all error levels |
| E2 saturation audit | `run_e2.py` | `code/results/e2/` | §4.3 score layer never saturates (int32 lattice) |
| E3 bit-exact / cross-impl | `run_e3.py` | `code/results/e3/` | §4.3 A1 holds; A2 disagreement ≈ 5.8×10⁻⁴ |
| E4 σ-granularity | `run_e4.py` | `code/results/e4/` | §4.3 $\Delta\ln P_{fa}\sim\varepsilon_\sigma^2$ scaling law |
| E5 threshold transport | `run_e5.py` | `code/results/e5*/` | §4.4 transport vs reuse vs oracle (the core C1 evidence) |
| E6 thermal stability | `run_e6.py` | `code/results/e6/` | §4.5 40 min, 8 windows, P99 drift 0.69%/1.76% |
| E7 load coupling | `run_e7.py` | `code/results/e7/` | §4.5 per-image quantiles → 4.67×/4.93× candidate reduction |
| E8 compatibility | `run_e8.py` | `code/results/e8/` | §4.6 $P_d$ ≈ 2× grid-tuned CA-CFAR |
| E8 SOTA re-run | `run_e8_sota.py` | `code/results/e8_sota/` | §4.6 same-split re-training of 5 detectors |
| E8 HRSID | `run_e8_hrsid.py` | `code/results/e8_hrsid/` | §4.6 Table 19: second-dataset confirmation |
| E9 ablation | `run_e9.py` | `code/results/e9/` | §4.7 keep-ratio, calibration size, mode split, $h_0$, stratification |

### 5. Rebuild the paper

```bash
cd paper/latex
python build_paper.py all          # sync §4, extract body.md, pandoc → body.tex
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex   # twice to settle references
```

The compiled submission PDF is `paper/latex/main.pdf` (Applied Soft Computing format); ready-made copies are kept at `paper/QCert论文_AppliedSoftComputing格式.pdf`.

### 6. Raw board dumps (large files)

Score-field dumps that are not practical to keep in git (per-layer board dumps, stress sets, calibration image packs) are attached to the [Releases](../../releases) page of this repository, together with the compressed copies also referenced in `paper/实验总结.md`. Regenerating them requires the physical Atlas 200I DK A2 board; all downstream numbers (tables/figures of the paper) are reproducible from the CSV/JSON artifacts in `code/results/`.

## Citation

```bibtex
@article{song2026qcert,
  title  = {QCert: Making False-Alarm Guarantees Survive Integer Quantization
            for On-Board SAR Ship Detection},
  author = {Song, Zijing and Zhang, Xiaoyu},
  journal= {Applied Soft Computing (under review)},
  year   = {2026},
  note   = {Code and data: https://github.com/ZJ-Song-Lab/QCert}
}
```

## License

Code is released under the MIT License; paper text, figures, and data under CC-BY-4.0.
