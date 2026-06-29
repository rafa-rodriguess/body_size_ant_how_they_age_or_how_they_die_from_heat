"""
block3_thermal/subfamily_vuln.py  —  Paper A · Bloco 3
=======================================================
H9: Thermal sensitivity differs across subfamilies (phylogenetically structured)
    → Confirmed: Ectatomminae HR_extra=1.050/°C, p=0.015
    → Heat event >30°C: Ectatomminae +66%, p=0.014

Outputs → outputs/paperA/tables/  |  outputs/paperA/figures/block3/
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.common.load import load_field
from src.common.viz  import save_fig

OUT_TAB = ROOT / "outputs" / "paperA" / "tables"
OUT_FIG = ROOT / "outputs" / "paperA" / "figures" / "block3"
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

SF_PALETTE = {
    "Dolichoderinae": "#e53935", "Ectatomminae":  "#8e24aa",
    "Formicinae":     "#f57c00", "Myrmeciinae":   "#039be5",
    "Myrmicinae":     "#43a047",
}


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>   {m}")
def _ok(m):     print(f"  [OK]  {m}")


def fit_h9(df: pd.DataFrame) -> dict:
    """H9 — subfamily × temperature interaction."""
    from lifelines import CoxPHFitter
    _header("H9 — Subfamily × temperature (thermal vulnerability)")

    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()
    df["maxt_c"] = df["maxt"]      - df["maxt"].mean()
    df["heat30"] = (df["maxt"] > 30).astype(float)

    sfs     = sorted(df["SF"].unique())
    ref     = sfs[0]   # Dolichoderinae
    sf_cols = [f"maxt_x_{sf[:5]}" for sf in sfs[1:]]
    h30_cols = [f"h30_x_{sf[:5]}" for sf in sfs[1:]]

    for sf in sfs[1:]:
        df[f"maxt_x_{sf[:5]}"] = df["maxt_c"] * (df["SF"] == sf).astype(float)
        df[f"h30_x_{sf[:5]}"]  = df["heat30"] * (df["SF"] == sf).astype(float)

    # Continuous interaction
    sub = df[["Day","event_wd","cohort_id","SF","logw_c","maxt_c"] + sf_cols].copy()
    cph = CoxPHFitter()
    cph.fit(sub, duration_col="Day", event_col="event_wd",
            formula="logw_c + maxt_c + " + " + ".join(sf_cols) + " + C(SF)",
            cluster_col="cohort_id", robust=True)

    # Baseline (no interaction) for LRT
    sub0 = df[["Day","event_wd","cohort_id","SF","logw_c","maxt_c"]].copy()
    cph0 = CoxPHFitter()
    cph0.fit(sub0, duration_col="Day", event_col="event_wd",
             formula="logw_c + maxt_c + C(SF)",
             cluster_col="cohort_id", robust=True)
    LR = 2*(cph.log_likelihood_ - cph0.log_likelihood_)
    p_joint = chi2.sf(LR, df=len(sf_cols))
    _result(f"Joint LRT χ²({len(sf_cols)})={LR:.3f}  p={p_joint:.5f}  ΔAIC={cph.AIC_partial_-cph0.AIC_partial_:.2f}")

    cont_rows = []
    for sf, col in zip(sfs[1:], sf_cols):
        r = cph.summary.loc[col]
        _result(f"  {sf:25s}: HR_extra={r['exp(coef)']:.4f}  p={r['p']:.5f}"
                + ("  ✱" if r["p"] < 0.05 else ""))
        cont_rows.append({"subfamily": sf, "vs_ref": ref,
                          "HR_extra": r["exp(coef)"],
                          "HR_lo": r["exp(coef) lower 95%"],
                          "HR_hi": r["exp(coef) upper 95%"],
                          "p": r["p"]})
    cont_df = pd.DataFrame(cont_rows)

    # Heat event ×30°C interaction
    sub2 = df[["Day","event_wd","cohort_id","SF","logw_c","heat30"] + h30_cols].copy()
    cph2 = CoxPHFitter()
    cph2.fit(sub2, duration_col="Day", event_col="event_wd",
             formula="logw_c + heat30 + " + " + ".join(h30_cols) + " + C(SF)",
             cluster_col="cohort_id", robust=True)
    heat_rows = []
    print("\n  Heat event >30°C × subfamily:")
    for sf, col in zip(sfs[1:], h30_cols):
        r = cph2.summary.loc[col]
        _result(f"  {sf:25s}: HR_heat30_extra={r['exp(coef)']:.3f}  p={r['p']:.5f}"
                + ("  ✱" if r["p"] < 0.05 else ""))
        heat_rows.append({"subfamily": sf,
                          "HR_heat30_extra": r["exp(coef)"],
                          "HR_lo": r["exp(coef) lower 95%"],
                          "HR_hi": r["exp(coef) upper 95%"],
                          "p": r["p"]})
    heat_df = pd.DataFrame(heat_rows)

    cont_df.to_csv(OUT_TAB / "a3_h9_sf_continuous.csv", index=False)
    heat_df.to_csv(OUT_TAB / "a3_h9_sf_heat30.csv",     index=False)

    # Export joint LRT summary for downstream use in A_tables.py / manuscript
    lrt_summary = pd.DataFrame([{
        "model":     "H9_continuous_interaction",
        "chi2":      round(LR, 4),
        "df":        len(sf_cols),
        "p_joint":   round(p_joint, 6),
        "n_sf_terms": len(sf_cols),
        "ref_SF":    ref,
        "Delta_AIC": round(cph.AIC_partial_ - cph0.AIC_partial_, 3),
    }])
    lrt_summary.to_csv(OUT_TAB / "a3_h9_lrt_summary.csv", index=False)
    _ok("Saved a3_h9_sf_continuous.csv + a3_h9_sf_heat30.csv + a3_h9_lrt_summary.csv")

    # Effective HR per subfamily plot (Fig A component for fig 5)
    b_base = cph.summary.loc["maxt_c","coef"]
    var_base = cph.variance_matrix_.loc["maxt_c","maxt_c"]
    eff_rows = [{"subfamily": ref, "HR_eff": np.exp(b_base),
                 "HR_lo": None, "HR_hi": None}]
    for sf, col in zip(sfs[1:], sf_cols):
        r    = cph.summary.loc[col]
        b_eff = b_base + r["coef"]
        se_eff = np.sqrt(var_base + cph.variance_matrix_.loc[col, col]
                         + 2*cph.variance_matrix_.loc["maxt_c", col])
        eff_rows.append({"subfamily": sf, "HR_eff": np.exp(b_eff),
                         "HR_lo": np.exp(b_eff - 1.96*se_eff),
                         "HR_hi": np.exp(b_eff + 1.96*se_eff)})
    eff_df = pd.DataFrame(eff_rows).sort_values("HR_eff", ascending=False)

    # Build a 2-panel figure: A = continuous temp interaction, B = heat event >30°C
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # ── Panel A: continuous temperature ──────────────────────────────────────
    ax = axes[0]
    for i, row in eff_df.iterrows():
        yi  = eff_df.index.get_loc(i)
        col = SF_PALETTE.get(row["subfamily"], "grey")
        if row["HR_lo"] is not None:
            ax.plot([row["HR_lo"], row["HR_hi"]], [yi, yi], color=col, lw=2, alpha=0.8)
        ax.scatter(row["HR_eff"], yi, color=col, s=90, zorder=5)
        ax.text(row["HR_eff"] + 0.002, yi, row["subfamily"],
                va="center", fontsize=9.5, color=col)
    ax.axvline(1, color="grey", lw=1, ls="--")
    ax.set_yticks([])
    ax.set_xlabel("Effective HR per °C  (cluster-robust 95% CI)", fontsize=10)
    ax.set_title(
        f"A  Thermal sensitivity by subfamily (ref: {ref})\n"
        f"Joint LRT: chi2({len(sf_cols)}) = {LR:.2f}, p = {p_joint:.4f}",
        fontsize=9.5, loc="left",
    )

    # ── Panel B: heat event >30°C ─────────────────────────────────────────────
    ax = axes[1]
    heat_eff = pd.DataFrame(heat_rows).sort_values("HR_heat30_extra", ascending=False)
    for i, row in heat_eff.iterrows():
        yi  = i   # sequential index works here since we reset below
        col = SF_PALETTE.get(row["subfamily"], "grey")

    # Rebuild with proper positional index
    heat_eff = heat_eff.reset_index(drop=True)
    for yi, row in heat_eff.iterrows():
        col = SF_PALETTE.get(row["subfamily"], "grey")
        ax.plot([row["HR_lo"], row["HR_hi"]], [yi, yi], color=col, lw=2, alpha=0.8)
        ax.scatter(row["HR_heat30_extra"], yi, color=col, s=90, zorder=5)
        pstr = "<0.001" if row["p"] < 0.001 else f"{row['p']:.3f}"
        ax.text(row["HR_hi"] + 0.05, yi,
                f"{row['subfamily']}  p={pstr}", va="center", fontsize=9, color=col)
    ax.axvline(1, color="grey", lw=1, ls="--")
    ax.set_yticks([])
    ax.set_xlabel("HR extra per heat event >30 °C  (95% CI)", fontsize=10)
    ax.set_title(
        "B  Heat event (>30°C) interaction by subfamily\n"
        "(interaction vs. ref subfamily Dolichoderinae)",
        fontsize=9.5, loc="left",
    )

    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a3_fig5_subfamily_vuln")
    _ok("Saved a3_fig5_subfamily_vuln (2-panel)")

    return {"cont_df": cont_df, "heat_df": heat_df,
            "LRT_p": p_joint, "ref_SF": ref}


def main() -> dict:
    _header("PAPER A · BLOCK 3 · H9 subfamily thermal vulnerability")
    field = load_field()
    return fit_h9(field)


if __name__ == "__main__":
    main()
