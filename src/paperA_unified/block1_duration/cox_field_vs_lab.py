"""
block1_duration/cox_field_vs_lab.py  —  Paper A · Bloco 1
==========================================================
H2c: The body-size effect is directionally larger in the field than in the lab.
     (extrinsic mortality amplifies intrinsic physiological advantages)

Key results (already obtained):
  HR_field = 0.627  p<0.001
  HR_lab   = 0.733  p=0.222   (CIs overlapping)
  |β_field| / |β_lab| ≈ 1.51×
  Spearman ρ(Φ_field, Φ_lab) = 0.41  p=0.088  (directional)

Outputs → outputs/paperA/tables/  |  outputs/paperA/figures/block1/
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.common.load import load_field, load_lab
from src.common.viz  import save_fig

OUT_TAB = ROOT / "outputs" / "paperA" / "tables"
OUT_FIG = ROOT / "outputs" / "paperA" / "figures" / "block1"
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>   {m}")
def _ok(m):     print(f"  [OK]  {m}")


def fit_h2c() -> dict:
    """H2c — field vs. lab Cox HR comparison."""
    from lifelines import CoxPHFitter
    _header("H2c — Field vs. Lab: body-size HR comparison")

    field = load_field()
    lab   = load_lab()

    field["logw_c"] = field["logw_mass"] - field["logw_mass"].mean()

    # Field Cox
    sub_f = field[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()
    cph_f = CoxPHFitter()
    cph_f.fit(sub_f, duration_col="Day", event_col="event_wd",
              formula="logw_c + maxt + C(SF)",
              cluster_col="cohort_id", robust=True)
    sf = cph_f.summary.loc["logw_c"]

    # Lab Cox
    lab = lab.dropna(subset=["logw_mass","time","event"]).copy()
    lab["logw_c"] = lab["logw_mass"] - lab["logw_mass"].mean()
    sub_l = lab[["time","event","colony","SF","logw_c"]].copy()
    cph_l = CoxPHFitter()
    cph_l.fit(sub_l, duration_col="time", event_col="event",
              formula="logw_c + C(SF)",
              cluster_col="colony", robust=True)
    sl = cph_l.summary.loc["logw_c"]

    _result(f"HR_field = {sf['exp(coef)']:.4f} [{sf['exp(coef) lower 95%']:.4f}–{sf['exp(coef) upper 95%']:.4f}]  p={sf['p']:.5f}")
    _result(f"HR_lab   = {sl['exp(coef)']:.4f} [{sl['exp(coef) lower 95%']:.4f}–{sl['exp(coef) upper 95%']:.4f}]  p={sl['p']:.5f}")
    ratio = abs(sf["coef"]) / abs(sl["coef"]) if sl["coef"] != 0 else np.nan
    _result(f"|β_field|/|β_lab| = {ratio:.3f}×  (field advantage larger: {ratio > 1})")

    # Spearman Φ_field vs Φ_lab at species level
    src = ROOT / "DRYAD_DATA" / "DATA" / "figures" / "source" / "figS3_points.csv"
    if src.exists():
        pts = pd.read_csv(src)
        fc  = [c for c in pts.columns if "field" in c.lower() or "phi" in c.lower()]
        lc  = [c for c in pts.columns if "lab" in c.lower()]
        if fc and lc:
            r, p = stats.spearmanr(pts[fc[0]].dropna(), pts[lc[0]].dropna())
            _result(f"Spearman ρ(Φ_field, Φ_lab) = {r:.3f}  p={p:.4f}")

    out = pd.DataFrame([
        {"environment":"field","coef":sf["coef"],"HR":sf["exp(coef)"],
         "HR_lo":sf["exp(coef) lower 95%"],"HR_hi":sf["exp(coef) upper 95%"],"p":sf["p"]},
        {"environment":"lab","coef":sl["coef"],"HR":sl["exp(coef)"],
         "HR_lo":sl["exp(coef) lower 95%"],"HR_hi":sl["exp(coef) upper 95%"],"p":sl["p"]},
    ])
    out.to_csv(OUT_TAB / "a1_h2c_field_vs_lab.csv", index=False)
    _ok("Saved a1_h2c_field_vs_lab.csv")

    # Forest plot comparison (for Fig A2 forest panel)
    fig, ax = plt.subplots(figsize=(6,3))
    colors = {"field":"#1565c0","lab":"#e53935"}
    for i, row in out.iterrows():
        c = colors[row["environment"]]
        ax.errorbar(row["HR"], i,
                    xerr=[[row["HR"]-row["HR_lo"]],[row["HR_hi"]-row["HR"]]],
                    fmt="o", color=c, ms=9, lw=2, capsize=5,
                    label=row["environment"].capitalize())
    ax.axvline(1, color="grey", ls="--", lw=1)
    ax.set_yticks([0,1]); ax.set_yticklabels(["Field","Lab"], fontsize=12)
    ax.set_xlabel("HR body size (95% CI)", fontsize=11)
    ax.set_title("H2c: Field vs Lab body-size hazard ratio", fontsize=11, loc="left")
    ax.invert_yaxis()
    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a1_fig_h2c_field_vs_lab")
    _ok("Saved a1_fig_h2c_field_vs_lab")
    return {"cph_field": cph_f, "cph_lab": cph_l, "ratio": ratio}


def main() -> None:
    _header("PAPER A · BLOCK 1 · H2c field vs lab")
    fit_h2c()


if __name__ == "__main__":
    main()
