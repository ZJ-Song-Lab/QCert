"""E5 · 阈值搬运（双目录版：A 域标定 → B 域部署）。

与 ``run_e5.run_dumps`` 的区别：A（标定域）与 B（部署域）来自**两个** dump 目录，
后者只支持单目录自迁移。两个实跑设置都走这里：

* 设置1 同设备换校准集：A = dumps/e5s1/int8_calmA，B = dumps/e5s1/int8_roughB
* FP16→INT8：           A = asc-sar/results/scores_ssdd_fp16，B = .../scores_ssdd_int8

分数域：``logit(prob)``（OM 输出 prob 的反变换，与 spec 的 domain 一致；npz 里的
``logit`` 键是 sigmoid 前的卷积原值，不可混用）。

Ω 几何与 E0 完全一致（keep=0.5, block=64, guard=8, seed=0），且只取 letterbox
**内容区**——padding 不是 SAR 杂波，既不进 Ω_cal/Ω_meas，也不计作虚警。

    python -m experiments.run_e5_pair --a dumps/e5s1/int8_calmA --b dumps/e5s1/int8_roughB \
        --old specs/e5s1_calmA_spec.json --new specs/e5s1_roughB_spec.json \
        --setting "A→B 同设备换校准集（设置1）" --out results/e5_s1
    python -m experiments.run_e5_pair --a ../asc-sar/results/scores_ssdd_fp16 \
        --b ../asc-sar/results/scores_ssdd_int8 \
        --old specs/e5_fp16.json --new specs/e5_int8.json \
        --setting "FP16→INT8" --out results/e5_real
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from qcert.pfa_eval import (boxes_to_letterbox, build_omega, calibrate_lambda,  # noqa: F401
                            cell_centers, content_mask)
from qcert.scores import load_score_npz
from qcert.transfer import (compare_pfa, lambda_int_from_float,  # noqa: F401
                            lambda_float_from_int, transport_lambda_int)

from .common import ensure_dir, gt_for, json_dump, save_table
from .run_e5 import _mu_sigma, _spec


def _logit_prob(prob):
    """OM 输出 prob -> logit 域（e5_s1 / e5_real 实跑的分数域）。"""
    p = np.asarray(prob, dtype=np.float64)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


class _LogitView:
    """让 run_e5._mu_sigma 看到 z()=logit(prob) 的分数场视图（其余属性透传）。"""

    def __init__(self, field):
        self._f = field
        self._z = _logit_prob(field.prob)

    def __getattr__(self, k):
        return getattr(self._f, k)

    def z(self):
        return self._z


def _load_spec(path):
    d = json.loads(open(path, encoding="utf-8").read())
    return _spec(d["delta_s"], d["delta_sigma"], name=d.get("name", ""))


def _counts(z, mask, lam):
    v = np.asarray(z, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    hits = int((v > float(lam)).sum())
    return {"hits": hits, "n": int(v.size),
            "pfa": float(hits / v.size) if v.size else float("nan")}


def run_pair(a_dir, b_dir, old, new, setting, alpha, guard_px, block_px, keep, seed,
             labels=None):
    """逐场景：A 域标定 λ_int → 搬运 → B 域测 P_fa（三列对照）。"""
    a_files = {p.stem: p for p in sorted(a_dir.glob("*.npz"))}
    b_files = {p.stem: p for p in sorted(b_dir.glob("*.npz"))}
    stems = sorted(set(a_files) & set(b_files))
    missing = sorted(set(a_files) ^ set(b_files))
    if missing:
        print(f"[warn] A/B 不对称 {len(missing)} 个（忽略）: {missing[:5]} ...")
    rows = []
    for stem in stems:
        fa = load_score_npz(a_files[stem])
        fb = load_score_npz(b_files[stem])
        for k in ("iw", "ih", "ratio", "pad", "imgsz"):
            if fa.meta.get(k) != fb.meta.get(k):
                raise ValueError(f"{stem}: A/B 的 letterbox 几何不一致 ({k})")
        centers = cell_centers(fa.head_sizes, int(fa.meta.get("imgsz", 640)))
        boxes = gt_for(stem, labels, fa.meta) if labels else \
            np.asarray(fa.meta.get("boxes", []), dtype=float).reshape(-1, 4)
        lb = boxes_to_letterbox(boxes, fa.meta) if boxes.size else None
        valid = content_mask(centers, fa.meta)  # 仅内容区，排除 padding
        mc, mm, info = build_omega(centers, lb, guard_px=guard_px, block_px=block_px,
                                   keep=keep, seed=seed, valid_mask=valid)

        va, vb = _LogitView(fa), _LogitView(fb)
        sA, muA, sigA = _mu_sigma(va, block_px)
        sB, muB, sigB = _mu_sigma(vb, block_px)
        zA = (sA - muA) / sigA
        # B 域的 σ 量化到 Δ_σ 网格后再进 z（整数判决层的真实口径）
        sigB_q = np.maximum(np.round(sigB / new.delta_sigma) * new.delta_sigma, 1e-6)
        zB = (sB - muB) / sigB_q

        lam_z_old = calibrate_lambda(zA, mc, alpha)
        lam_int_old = lambda_int_from_float(lam_z_old, old)
        lam_int_new = transport_lambda_int(lam_int_old, old, new)
        lams = {"transport": lambda_float_from_int(lam_int_new, new),
                "recal": calibrate_lambda(zB, mc, alpha),
                "no_convert": lambda_float_from_int(lam_int_old, new)}
        row = {"stem": stem, "setting": setting, "n_images": 1,
               "lambda_z_old": float(lam_z_old), "lambda_int_old": int(lam_int_old),
               "lambda_int_new": int(lam_int_new)}
        for tag, lam in lams.items():
            c = _counts(zB, mm, lam)
            row[f"pfa_{tag}"], row[f"hits_{tag}"], row["n_meas"] = c["pfa"], c["hits"], c["n"]
        rows.append(row)
        print(f"{stem}: n_meas={row['n_meas']} pad_cells={info.get('n_pad_cells', 0)} "
              f"hits t/r/n={row['hits_transport']}/{row['hits_recal']}/{row['hits_no_convert']}")
    return rows


def _agg(rows, setting, alpha):
    sub = [r for r in rows if r["setting"] == setting]
    n = int(sum(r["n_meas"] for r in sub))
    pfa = {t: (sum(r[f"hits_{t}"] for r in sub) / n if n else float("nan"))
           for t in ("transport", "recal", "no_convert")}
    c = compare_pfa(pfa["transport"], pfa["recal"], pfa["no_convert"], alpha)
    insufficient = bool(n * float(alpha) < 10.0)
    main = {
        "setting": setting, "n_images": len(sub), "n_meas": n,
        "pfa_transport": pfa["transport"], "pfa_recal": pfa["recal"],
        "pfa_no_convert": pfa["no_convert"], "alpha": alpha,
        "drift_transport": c["drift_transport"], "drift_recal": c["drift_recal"],
        "drift_no_convert": c["drift_no_convert"],
        "insufficient": insufficient,
        "pass": bool(c["pass"] and not insufficient),
        "better_than_no_convert": bool(c["better_than_no_convert"]),
    }
    upper = {  # 重标定上界：只有 recal 一列有意义
        "setting": "重标定上界", "n_images": len(sub), "n_meas": n,
        "pfa_transport": None, "pfa_recal": pfa["recal"], "pfa_no_convert": None,
        "alpha": alpha, "drift_transport": None, "drift_recal": c["drift_recal"],
        "drift_no_convert": None, "insufficient": insufficient,
        "pass": None, "better_than_no_convert": None,
    }
    return main, upper


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="标定域 dump 目录（A）")
    ap.add_argument("--b", required=True, help="部署域 dump 目录（B）")
    ap.add_argument("--old", required=True, help="A 域量化配置 json")
    ap.add_argument("--new", required=True, help="B 域量化配置 json")
    ap.add_argument("--setting", required=True)
    ap.add_argument("--labels", default=None, help="GT 标签目录（缺省用 dump meta 里的 boxes）")
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--guard-px", type=float, default=8.0)
    ap.add_argument("--block-px", type=float, default=64.0)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = ensure_dir(args.out)
    old, new = _load_spec(args.old), _load_spec(args.new)
    rows = run_pair(Path(args.a), Path(args.b), old, new, args.setting, args.alpha,
                    args.guard_px, args.block_px, args.keep, args.seed, args.labels)
    if not rows:
        raise SystemExit("A/B 没有公共场景")
    main_row, upper_row = _agg(rows, args.setting, args.alpha)
    summary = {"alpha": args.alpha, "n_rows": len(rows), "rows": [main_row, upper_row],
               "keep": args.keep, "guard_px": args.guard_px, "block_px": args.block_px,
               "source": "dump", "all_pass": bool(main_row["pass"]),
               "old_spec": {"delta_s": old.delta_s, "delta_sigma": old.delta_sigma},
               "new_spec": {"delta_s": new.delta_s, "delta_sigma": new.delta_sigma},
               "setting": args.setting,
               "note": "Omega 仅取 letterbox 内容区（排除 padding）；B 域 sigma 量化到 Δ_σ 网格"}
    save_table(rows, out, "e5_per_scene", "E5 逐场景搬运（双目录）")
    save_table([main_row], out, "table4_e5", "Table 4 · E5 阈值搬运")
    json_dump(summary, out / "summary.json")

    print(f"\n=== E5 · {args.setting} ===")
    print(f"n_scenes={main_row['n_images']} n_meas={main_row['n_meas']}")
    print(f"P_fa transport={main_row['pfa_transport']:.4e}  recal={main_row['pfa_recal']:.4e}"
          f"  no_convert={main_row['pfa_no_convert']:.4e}")
    print(f"drift t={main_row['drift_transport']:.4f} r={main_row['drift_recal']:.4f}"
          f" n={main_row['drift_no_convert']:.4f}  pass={main_row['pass']}"
          f"  better_than_no_convert={main_row['better_than_no_convert']}")
    print(f"产物: {out}")
    return summary


if __name__ == "__main__":
    main()
