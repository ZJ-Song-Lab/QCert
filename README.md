<div align="center">

# QCert: Making False-Alarm Guarantees Survive Integer Quantization for On-Board SAR Ship Detection

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Detector](https://img.shields.io/badge/Detector-YOLO11n-green)
![Hardware](https://img.shields.io/badge/Hardware-Ascend%20310B-red)
![Datasets](https://img.shields.io/badge/Datasets-SSDD%20%7C%20HRSID-lightgrey)
![Status](https://img.shields.io/badge/Paper-Under%20Review-orange)

**We do not propose a new detector; we make existing detectors dare to promise their false-alarm rate on fixed-point hardware.**

</div>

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

## Authenticity & Provenance

Every number in the paper can be traced to a committed artifact and, where host-only, regenerated by one command. No result in the paper is synthesized: board-level numbers come from the archived board dumps (Releases), host-level numbers come from scripts in this repository.

**Paper section → artifact → command**

| Paper content | Source artifact | Regenerate with |
|---|---|---|
| §4.2 quantization vs tail decoupling | `code/results/e0/` (`table1_e0.json`, `e0_per_scene.json`) | `python code/experiments/run_e0.py` |
| §4.3 bound verification / σ-granularity scaling | `code/results/e1/`, `code/results/e4/` | `python code/experiments/run_e1.py`, `run_e4.py` |
| §4.3 saturation audit, integer lattice | `code/results/e2/`, `code/results/e3/` | `run_e2.py`, `run_e3.py` (needs board dumps) |
| §4.4 threshold transport (Tables 8–9, Figs. 10–19) | `code/results/e5/`, `e5_real/` (`table4_e5.json`) | `run_e5.py` (needs board dumps) |
| §4.5 40-min thermal replay, candidate load | `code/results/e6/`, `e7/` (`summary.json`, `table5a_e7_v2.csv`), `e8/latency.json` | `run_e6.py`, `run_e7.py` (needs board dumps) |
| §4.6 P_d / ρ matrix, grid-tuned CA-CFAR (Table 15) | `code/results/e8/` (`e8_mode_matrix.json`, `e8_cfar_tuned.json`) | `run_e8.py` (needs board dumps) |
| §4.6 same-split detector re-training (Table 17) | `code/results/e8_sota/sota_summary.json`, `asc-sar/runs/sota_compare/` | `run_e8_sota.py` |
| §4.6 cross-detector score fields (Table 18) | `code/results/e8_x_v8n/`, `e8_x_y12n/` | `run_e8.py` with v8n / y12n weights |
| §4.6 HRSID second dataset (Table 19) | `code/results/e8_hrsid/` + `asc-sar/results/scores_hrsid_*` (npz committed in git) | `run_e8_hrsid.py` (host-only: ONNX Runtime dumps) |
| §4.7 calibration sensitivity (Table 20) | `code/results/e9/`, `e9_real/` (`table3_e9.json`) | `run_e9.py` |
| §4.8 nearshore/offshore split | `code/results/e7/e7_scene_type.csv` | `code/experiments/classify_scene_type.py` |

Core math (Eqs. 3.13–3.29 of the paper) is covered by unit tests: `python -m pytest code/tests/test_qcert_math.py`.

**Protocol constants (kept fixed everywhere)**

- Training: YOLO11n, imgsz=640, batch=8, seed=0, 100 epochs, AMP, best-on-validation weights.
- SSDD split: official 928 train / 232 test (file-name suffix 1/9 protocol); $n_{\mathrm{meas}}=628{,}745$ background positions.
- HRSID split: local 3922 / 561 / 1121; one test slice with pixel-identical training duplicate (`P0116_4200_5000_9000_9800`) removed → 1120 images / 3577 boxes; $n_{\mathrm{meas}}=4{,}626{,}454$.
- Background protocol: GT boxes dilated by $g=8$ px excluded, $64\times64$ px blocks, calibration/measurement halves split per image, keep=0.5.
- Bootstrap: 2000 scene-level resamples for all 95% CIs; $\alpha\in\{10^{-3}, 10^{-4}\}$.

**Evidence levels (what is board vs host)**

| Level | Experiments | Where the evidence lives |
|---|---|---|
| Board (Atlas 200I DK A2, CANN 7.0.RC1) | E0/E2/E3/E5/E6/E7/E8 latency & dumps | `code/results/e*/` aggregates + Release v1.0 raw archives |
| Host (ONNX Runtime, same letterbox pre-processing) | HRSID FP32/INT8 score fields (Table 19), cross-detector score fields (Table 18) | `asc-sar/results/scores_hrsid_*` (committed npz) |
| Synthetic | E1/E4/E9 synthetic items | `code/results/e1|e4|e9/` |

The paper states these levels explicitly; HRSID numbers are *not* presented as board measurements.

**Release archive checksums (SHA-256, Release v1.0)**

| Archive | SHA-256 |
|---|---|
| calib_ab256.tar.gz | `785b00cbfe85889976de14396fd1f37428429126b4adcc7127198628fa190fb2` |
| stress.tgz | `02c13bcee48f8920d8bc65a02389c1c9e4ed1d7b94b2d2127c94b1380f9a6d6d` |
| stress_v2.tgz | `3dc450e8ac02764d2fac27779629a34d97c9b035a663bf4f04477845231da5e7` |
| layers_int8.tgz | `226195da3b979e9b626c8e4ecfd9e18ae4dfc094256cd98a7430c81316fbcb67` |
| layers_int8_hp.tgz | `2bf4bc01610b599a9f04396704a49805c8f69d266de8d28adba39681c78f91f4` |
| cv3_stress.tgz | `82c123397c37fc044de7aaeac1debb85a9f5bbfe0115d26e4edcfc177b0b7329` |
| dumps_stress.tgz | `b8adefb6f953b6f7a579623799a36b8c9f3f9645b679ba56c4c5c3f8770c1f68` |
| scores_stress_v2.tgz | `eb19ee152b10542f8d6aff4d83c9ef1e49b780f97992fb500082ddb8d7910b4b` |
| ssdd_scores.tgz | `20945da0908547d38d9b8a98e37d6b2a8c7cfe4596e375f987de1feb2cfa56a6` |
| e5s1_dumps.tgz | `73e35eddc12a91fb7cf9cba1caf0294179830373e8139e5351a9f2ba5ba02a13` |
| cv3_hw.tar.gz | `d71c7087364df9053f072c4583b5f069af3455682f13aa8a360d0ead2cd643d4` |

## Reproducibility

### 0. Requirements

```bash
# Host experiments — the exact environment used for every committed result
# Python 3.12 (Windows x64); Linux also works for all host-only scripts
pip install ultralytics==8.4.189 onnxruntime==1.19.2 numpy==2.5.3 scipy==1.18.1 \
            pandas==3.0.6 matplotlib==3.11.1 pyyaml==6.0.3 tqdm==4.70.0
```

- **Board**: Atlas 200I DK A2 (Ascend 310B, 8 TOPS INT8 / 4 TFLOPS FP16, ~24 W board power), CANN 7.0.RC1, AMCT + ATC toolchain (Huawei Ascend). Board steps require the physical kit; all board outputs used by the paper are archived (see Authenticity & Provenance).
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

Score-field dumps that are not practical to keep in git (per-layer board dumps, stress sets, calibration image packs) are attached to the [Releases](../../releases) page of this repository (SHA-256 checksums in the Authenticity & Provenance section). Regenerating them requires the physical Atlas 200I DK A2 board; all downstream numbers (tables/figures of the paper) are reproducible from the CSV/JSON artifacts in `code/results/`.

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
