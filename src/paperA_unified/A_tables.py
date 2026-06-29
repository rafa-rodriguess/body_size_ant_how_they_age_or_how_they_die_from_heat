"""
paperA_unified/A_tables.py  —  Paper A Unified Tables
======================================================
Assembles all Paper A publication tables in a single sequential numbering.

Tab 1  — Descriptive statistics (18 species)
Tab 2  — Cox model comparison (H1, H2, H3a)  ← includes M0_fr + M2 foraging models
Tab 3  — M0 main-effects coefficients (H1, H7)
Tab 4  — Interaction models: social + body×temp (H2, H3a)
Tab 5  — Weibull ρ by species, circadian group, KW test (H5)
Tab 6  — Δρ lab vs field (H6)
Tab 7  — Spline knot grid + best model (H8)
Tab 8  — Subfamily × temperature (H9, continuous + heat_30°C)
TabS1  — Full Cox M2 social model (H2b, supplementary)
TabS2  — Schoenfeld residuals (M4: PH assumption test)
TabS3  — Davies permutation test summary (M3: breakpoint robustness)

Outputs → outputs/paperA/tables/
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common.load     import load_field, load_lab
from src.common.aggregate import to_cohort, to_species

OUT_TAB = ROOT / "outputs" / "paperA" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

# Fallback: look in old locations too
def _find(filename: str) -> Path | None:
    candidates = [
        OUT_TAB / filename,
        ROOT / "outputs" / "tables" / filename,
        ROOT / "outputs" / "tables" / "paper1" / filename,
        ROOT / "outputs" / "tables" / "paper2" / filename,
        ROOT / "outputs" / "tables" / "paper4" / filename,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _warn(m): print(f"  [WARN]  {m}")
def _ok(m):   print(f"  [OK]    {m}")


# ── Tab 1: Descriptive statistics ────────────────────────────────────────────

def tab1_descriptive() -> None:
    field   = load_field()
    cohorts = to_cohort(field)
    sp      = to_species(cohorts)
    sp = sp.sort_values(["SF","logw_mass"], ascending=[True,False])
    sp["logw_mass"]  = sp["logw_mass"].round(3)
    sp["total_days"] = sp["total_days"].round(1)
    sp.rename(columns={"SPEC":"species","n_cohorts":"N_cohorts",
                        "n_colonies":"N_colonies","total_days":"median_days"
                        }).to_csv(OUT_TAB / "Tab1_descriptive_stats.csv", index=False)
    _ok("Tab1_descriptive_stats.csv")


# ── Tab 2: Cox model comparison ──────────────────────────────────────────────

def tab2_model_comparison() -> None:
    """Fit nested Cox models and compare by AIC and LRT.

    Models compared:
      M0      — logw_c + maxt + C(SF)                 [baseline for all tests]
      M0_fr   — M0 + fr_c                             [additive foraging; H2b step 1]
      M2      — M0_fr + logw_c × fr_c                 [interaction; H2b test]
      M1_temp — M0 + logw_c × maxt                    [thermal buffer; H3a null test]

    Note: using raw maxt (not maxt_c) to match the primary analysis in
    block1_duration/cox_body_size.py (centring does not change LRT or AIC).
    """
    from lifelines import CoxPHFitter
    from scipy.stats import chi2

    field = load_field()
    field["logw_c"]      = field["logw_mass"] - field["logw_mass"].mean()
    field["fr_c"]        = field["forage_rate"].fillna(field["forage_rate"].median()) - \
                           field["forage_rate"].fillna(field["forage_rate"].median()).mean()
    field["logw_fr"]     = field["logw_c"] * field["fr_c"]
    field["logw_x_maxt"] = field["logw_c"] * field["maxt"]

    def fit(df, formula, base=None):
        cph = CoxPHFitter()
        cph.fit(df, duration_col="Day", event_col="event_wd",
                formula=formula, cluster_col="cohort_id", robust=True)
        k = len(cph.params_)
        aic = cph.AIC_partial_
        row = {"formula": formula, "k": k, "loglik": round(cph.log_likelihood_, 4),
               "AIC": round(aic, 3), "concordance": round(cph.concordance_index_, 4)}
        if base:
            LR = 2*(cph.log_likelihood_ - base.log_likelihood_)
            row["LRT_chi2"] = round(LR, 4)
            row["LRT_p"]    = round(chi2.sf(LR, df=1), 5)
            row["ΔAIC"]     = round(aic - base.AIC_partial_, 3)
        return cph, row

    rows = []

    # M0 — body size + temperature + subfamily (primary model for H1, H7, H8)
    sub0 = field[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()
    m0, r0 = fit(sub0, "logw_c + maxt + C(SF)")
    rows.append({**r0, "model": "M0 (logw_c + maxt + C(SF))",
                 "hypothesis": "H1,H7 — baseline", "LRT_base": "—"})

    # M0_fr — M0 + fr_c (additive foraging rate; tests if fr_c adds anything)
    sub_fr = field[["Day","event_wd","cohort_id","SF","logw_c","maxt","fr_c"]].copy()
    m0_fr, r0_fr = fit(sub_fr, "logw_c + maxt + fr_c + C(SF)", base=m0)
    rows.append({**r0_fr, "model": "M0_fr (M0 + fr_c)",
                 "hypothesis": "H2b step 1 — fr_c additive", "LRT_base": "vs M0"})

    # M2 — M0_fr + logw_c × fr_c (full foraging interaction; H2b test)
    sub2 = field[["Day","event_wd","cohort_id","SF","logw_c","maxt","fr_c","logw_fr"]].copy()
    m2, r2 = fit(sub2, "logw_c + maxt + fr_c + logw_fr + C(SF)", base=m0_fr)
    rows.append({**r2, "model": "M2 (M0_fr + logw_c × fr_c)",
                 "hypothesis": "H2b — foraging interaction", "LRT_base": "vs M0_fr"})

    # M1_temp — M0 + logw_c × maxt (thermal buffer null test; H3a)
    sub_temp = field[["Day","event_wd","cohort_id","SF","logw_c","maxt","logw_x_maxt"]].copy()
    m1_temp, r1_temp = fit(sub_temp, "logw_c + maxt + logw_x_maxt + C(SF)", base=m0)
    rows.append({**r1_temp, "model": "M1_temp (M0 + logw_c × maxt)",
                 "hypothesis": "H3a — thermal buffer (null)", "LRT_base": "vs M0"})

    pd.DataFrame(rows).to_csv(OUT_TAB / "Tab2_model_comparison.csv", index=False)
    _ok("Tab2_model_comparison.csv")


# ── Tab 3: M0 main-effects ────────────────────────────────────────────────────

def tab3_main_effects() -> None:
    src = _find("a1_h1_cox_main.csv") or _find("Tab2_M0_main_effects.csv")
    if src is None:
        _warn("Tab3: a1_h1_cox_main.csv not found — run block1/cox_body_size.py first")
        return
    df = pd.read_csv(src)
    label_map = {
        "logw_c":                "Body size (log mass)",
        "maxt":                  "Max temperature (°C)",
        "maxt_c":                "Max temperature (°C, centred)",
        "C(SF)[T.Ectatomminae]": "Subfamily: Ectatomminae",
        "C(SF)[T.Formicinae]":   "Subfamily: Formicinae",
        "C(SF)[T.Myrmeciinae]":  "Subfamily: Myrmeciinae",
        "C(SF)[T.Myrmicinae]":   "Subfamily: Myrmicinae",
    }
    covariate_col = "covariate" if "covariate" in df.columns else df.columns[0]
    df["label"] = df[covariate_col].map(label_map).fillna(df[covariate_col])
    for ec in ["exp(coef)","exp(coef) lower 95%","exp(coef) upper 95%"]:
        if ec in df.columns:
            df[ec] = df[ec].round(4)
    if "p" in df.columns:
        df["p_fmt"] = df["p"].map(lambda x: "<0.001" if x < 0.001 else f"{x:.4f}")
    df.to_csv(OUT_TAB / "Tab3_main_effects.csv", index=False)
    _ok("Tab3_main_effects.csv")


# ── Tab 4: Interaction models ─────────────────────────────────────────────────

def tab4_interactions() -> None:
    social_src = _find("a1_h2b_cox_social.csv")
    temp_src   = _find("a1_h3a_body_x_temp.csv")
    parts = []
    if social_src:
        s = pd.read_csv(social_src)
        s["interaction"] = "logw × forage_rate (H2b)"
        parts.append(s)
    if temp_src:
        t = pd.read_csv(temp_src)
        t["interaction"] = "logw × maxt (H3a)"
        parts.append(t)
    if not parts:
        _warn("Tab4: interaction CSVs not found — run block1 scripts first")
        return
    pd.concat(parts, ignore_index=True).to_csv(
        OUT_TAB / "Tab4_interaction_models.csv", index=False)
    _ok("Tab4_interaction_models.csv")


# ── Tab 5: Weibull ρ + KW test ───────────────────────────────────────────────

def tab5_weibull_rho() -> None:
    src = (_find("paper2_weibull_species.csv") or
           _find("Tab1_species_circadian.csv"))
    if src is None:
        _warn("Tab5: Weibull species CSV not found — run block2/weibull_lab.py first")
        return
    df = pd.read_csv(src)
    # Ensure CI columns are present (generated by updated weibull_lab.py)
    if "rho" in df.columns:
        df["rho"] = df["rho"].round(4)
    for ci_col in ["rho_lab_ci_lo", "rho_lab_ci_hi"]:
        if ci_col in df.columns:
            df[ci_col] = df[ci_col].round(4)
    # Ensure n_obs column is surfaced (rename from n_events if needed)
    if "n_obs" not in df.columns and "n_events" in df.columns:
        df = df.rename(columns={"n_events": "n_obs"})
    # Canonical column order for readers
    core_cols = ["SPEC", "SF", "temp_niche", "logw_mass",
                 "rho", "rho_lab_ci_lo", "rho_lab_ci_hi",
                 "lambda_", "median_lab", "n_obs", "n_events"]
    col_order = [c for c in core_cols if c in df.columns]
    remaining = [c for c in df.columns if c not in col_order]
    df = df[col_order + remaining]
    df.to_csv(OUT_TAB / "Tab5_weibull_rho.csv", index=False)
    _ok("Tab5_weibull_rho.csv")


# ── Tab 6: Δρ lab vs field ────────────────────────────────────────────────────

def tab6_delta_rho() -> None:
    src = (_find("paper2_delta_rho.csv") or _find("Tab7_delta_rho.csv"))
    if src is None:
        _warn("Tab6: delta_rho CSV not found — run block2/weibull_field.py first")
        return
    df = pd.read_csv(src)
    df.to_csv(OUT_TAB / "Tab6_delta_rho.csv", index=False)
    _ok("Tab6_delta_rho.csv")


# ── Tab 7: Spline knot grid ───────────────────────────────────────────────────

def tab7_spline() -> None:
    src = (_find("a3_h8_spline_knots.csv") or
           _find("Tab4_H3_spline_knots.csv") or
           _find("Tab4_H3_spline_fmt.csv"))
    if src is None:
        _warn("Tab7: spline knot CSV not found — run block3/spline_plateau.py first")
        return
    df = pd.read_csv(src)
    # Ensure ΔAIC column uses plain ASCII name for maximum compatibility
    delta_col_variants = ["ΔAIC_vs_linear", "ΔAIC", "delta_AIC", "delta_aic_vs_linear"]
    for dv in delta_col_variants:
        if dv in df.columns:
            df = df.rename(columns={dv: "Delta_AIC_vs_linear"})
            break
    for col in ["HR_below", "HR_above", "Delta_AIC_vs_linear", "LRT_p",
                "β_below", "β_above_knot"]:
        if col in df.columns:
            df[col] = df[col].round(4)
    # Highlight best knot
    if "Delta_AIC_vs_linear" in df.columns:
        df["best_knot"] = df["Delta_AIC_vs_linear"] == df["Delta_AIC_vs_linear"].min()
    df.to_csv(OUT_TAB / "Tab7_spline_plateau.csv", index=False)
    _ok("Tab7_spline_plateau.csv")


# ── Tab 8: Subfamily thermal vulnerability ────────────────────────────────────

def tab8_subfamily() -> None:
    cont_src = (_find("a3_h9_sf_continuous.csv") or _find("Tab6_Hsf_continuous_fmt.csv"))
    heat_src = (_find("a3_h9_sf_heat30.csv")    or _find("Tab7_Hsf_heat30_fmt.csv"))
    lrt_src  = _find("a3_h9_lrt_summary.csv")   # exported by updated subfamily_vuln.py
    if cont_src is None:
        _warn("Tab8: subfamily CSV not found — run block3/subfamily_vuln.py first")
        return

    cont = pd.read_csv(cont_src)
    cont["panel"] = "A: Continuous temperature (HR_extra per °C)"

    # Rename columns for clarity in manuscript table
    col_rename = {
        "HR_extra":    "HR_extra",
        "HR_lo":       "HR_extra_CI_lo",
        "HR_hi":       "HR_extra_CI_hi",
        "p":           "p_value",
    }
    cont = cont.rename(columns={k: v for k, v in col_rename.items() if k in cont.columns})

    parts = [cont]
    if heat_src:
        heat = pd.read_csv(heat_src)
        heat["panel"] = "B: Heat event >30 °C (HR_extra per event)"
        heat = heat.rename(columns={
            "HR_heat30_extra": "HR_extra",
            "HR_lo":           "HR_extra_CI_lo",
            "HR_hi":           "HR_extra_CI_hi",
            "p":               "p_value",
        })
        parts.append(heat)

    tab8 = pd.concat(parts, ignore_index=True)

    # Round numeric columns
    for col in ["HR_extra", "HR_extra_CI_lo", "HR_extra_CI_hi"]:
        if col in tab8.columns:
            tab8[col] = tab8[col].round(4)
    if "p_value" in tab8.columns:
        tab8["p_fmt"] = tab8["p_value"].map(
            lambda x: "<0.001" if x < 0.001 else f"{x:.4f}"
        )

    # Attach joint LRT summary row as a footer note column
    if lrt_src is not None:
        lrt = pd.read_csv(lrt_src)
        if len(lrt):
            lrt_str = (f"Joint LRT chi2({int(lrt.iloc[0].get('df', 4))}) = "
                       f"{lrt.iloc[0].get('chi2', float('nan')):.3f}, "
                       f"p = {lrt.iloc[0].get('p_joint', float('nan')):.5f}")
            tab8["joint_LRT_note"] = lrt_str
    else:
        tab8["joint_LRT_note"] = "Run subfamily_vuln.py to get LRT; currently unavailable"

    tab8.to_csv(OUT_TAB / "Tab8_subfamily_thermal.csv", index=False)
    _ok("Tab8_subfamily_thermal.csv")


# ── TabS1: Full social Cox model ─────────────────────────────────────────────

def tabS1_social_full() -> None:
    src = (_find("a1_h2b_cox_social.csv") or _find("Tab3_cox_h1b_coefficients.csv"))
    if src is None:
        _warn("TabS1: social Cox CSV not found")
        return
    df = pd.read_csv(src)
    df.to_csv(OUT_TAB / "TabS1_social_cox_full.csv", index=False)
    _ok("TabS1_social_cox_full.csv")


# ── TabS2: Schoenfeld residuals (M4) ─────────────────────────────────────────

def tabS2_schoenfeld() -> None:
    src = _find("a_m4_schoenfeld.csv")
    if src is None:
        _warn("TabS2: a_m4_schoenfeld.csv not found — run block1/cox_body_size.py first")
        return
    df = pd.read_csv(src)
    df.to_csv(OUT_TAB / "TabS2_schoenfeld.csv", index=False)
    _ok("TabS2_schoenfeld.csv")


# ── TabS3: Davies permutation summary (M3) ───────────────────────────────────

def tabS3_davies() -> None:
    src = _find("a3_m3_bootstrap_summary.csv")
    if src is None:
        _warn("TabS3: a3_m3_bootstrap_summary.csv not found — run block3/spline_plateau.py first")
        return
    df = pd.read_csv(src)
    df.to_csv(OUT_TAB / "TabS3_davies_permutation.csv", index=False)
    _ok("TabS3_davies_permutation.csv")


# ── TabS4: Species frailty robustness check (M1-A, G3) ───────────────────────

def tabS4_frailty() -> None:
    src = _find("a1_m1a_frailty_check.csv")
    if src is None:
        _warn("TabS4: a1_m1a_frailty_check.csv not found — run block1/cox_body_size.py first")
        return
    df = pd.read_csv(src)
    df.to_csv(OUT_TAB / "TabS4_frailty_check.csv", index=False)
    _ok("TabS4_frailty_check.csv")


# ── TabS5: PGLS subfamily thermal sensitivity (M1-B, G3) ─────────────────────

def tabS5_pgls() -> None:
    src = _find("a3_m1b_pgls_results.csv")
    if src is None:
        _warn("TabS5: a3_m1b_pgls_results.csv not found — run block3/pgls_subfamily.py first")
        return
    pgls_df  = pd.read_csv(src)
    betas_src = _find("a3_m1b_pgls_species_betas.csv")
    if betas_src is not None:
        betas_df = pd.read_csv(betas_src)
        betas_df.to_csv(OUT_TAB / "TabS5b_pgls_species_betas.csv", index=False)
        _ok("TabS5b_pgls_species_betas.csv")
    pagel_src = _find("a3_m1b_pagel_lambda.csv")
    if pagel_src is not None:
        pd.read_csv(pagel_src).to_csv(OUT_TAB / "TabS5c_pagel_lambda.csv", index=False)
        _ok("TabS5c_pagel_lambda.csv")
    pgls_df.to_csv(OUT_TAB / "TabS5_pgls_results.csv", index=False)
    _ok("TabS5_pgls_results.csv")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 65)
    print("PAPER A — UNIFIED TABLES (Tab 1–8 + TabS1–TabS5)")
    print("=" * 65)
    tab1_descriptive()
    tab2_model_comparison()
    tab3_main_effects()
    tab4_interactions()
    tab5_weibull_rho()
    tab6_delta_rho()
    tab7_spline()
    tab8_subfamily()
    tabS1_social_full()
    tabS2_schoenfeld()
    tabS3_davies()
    tabS4_frailty()
    tabS5_pgls()
    print(f"\nAll Paper A tables saved to {OUT_TAB}")


if __name__ == "__main__":
    main()
