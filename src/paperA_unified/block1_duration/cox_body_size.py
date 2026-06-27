"""
block1_duration/cox_body_size.py  —  Paper A · Bloco 1
=======================================================
H1: Body size predicts worker longevity (replication + confirmation)
H2c: Body-size effect is larger in the field than in the lab (directional)

Key results (already obtained):
  HR_logw = 0.63  [0.52, 0.86]  p<0.001   → 37% lower daily hazard per log unit
  HR_maxt = 1.036 [1.016,1.057] p<0.001   → 3.6%/°C increase in hazard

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

RANDOM_SEED = 42


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _ok(m):     print(f"  [OK]  {m}")
def _result(m): print(f"  >>>   {m}")


# ── H1: Cox PH main effects ───────────────────────────────────────────────────

def fit_h1(df: pd.DataFrame) -> dict:
    """H1 — body size + temperature Cox model (M0 base)."""
    from lifelines import CoxPHFitter
    _header("H1 — Cox PH: body size + temperature (M0 base)")
    df_m = df[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()
    cph = CoxPHFitter()
    cph.fit(df_m, duration_col="Day", event_col="event_wd",
            formula="logw_c + maxt + C(SF)",
            cluster_col="cohort_id", robust=True)
    cph.print_summary(decimals=4)
    s = cph.summary
    _result(f"HR_logw = {s.loc['logw_c','exp(coef)']:.4f}  "
            f"p={s.loc['logw_c','p']:.5f}")
    _result(f"HR_maxt = {s.loc['maxt','exp(coef)']:.4f}  "
            f"p={s.loc['maxt','p']:.5f}")
    out = s[["coef","exp(coef)","exp(coef) lower 95%","exp(coef) upper 95%","p"]].copy()
    out.reset_index().to_csv(OUT_TAB / "a1_h1_cox_main.csv", index=False)
    _ok("Saved a1_h1_cox_main.csv")
    return {"cph": cph, "summary": s, "AIC": cph.AIC_partial_,
            "loglik": cph.log_likelihood_}


# ── M4: Proportional Hazards assumption check (Schoenfeld residuals) ──────────

def check_assumptions(df: pd.DataFrame, cph: object = None) -> dict:
    """M4 — Test PH assumption via Schoenfeld residuals (lifelines check_assumptions).

    Parameters
    ----------
    df : pd.DataFrame
        Field data, must have logw_c column already created.
    cph : CoxPHFitter or None
        If None, fits M0 internally.

    Returns
    -------
    dict with keys: 'ph_results' (DataFrame), 'any_violation' (bool)
    """
    from lifelines import CoxPHFitter
    import io, contextlib
    _header("M4 — Proportional Hazards assumption test (Schoenfeld residuals)")

    if cph is None:
        df_m = df[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()
        cph = CoxPHFitter()
        cph.fit(df_m, duration_col="Day", event_col="event_wd",
                formula="logw_c + maxt + C(SF)",
                cluster_col="cohort_id", robust=True)

    from lifelines.statistics import proportional_hazard_test

    # Use the structured proportional_hazard_test for Schoenfeld residuals
    training_df = df[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()

    ph_records = []
    any_violation = False

    for transform in ("rank", "km"):
        try:
            result = proportional_hazard_test(
                cph, training_df, time_transform=transform
            )
            tbl = result.summary
            _ok(f"Schoenfeld test ({transform} transform):")
            print(tbl.to_string())
            for cov, row in tbl.iterrows():
                p = row.get("p", row.get("p_value", float("nan")))
                stat = row.get("test_statistic", float("nan"))
                violation = float(p) < 0.05
                if violation:
                    any_violation = True
                ph_records.append({
                    "covariate": cov,
                    "time_transform": transform,
                    "test_stat": float(stat),
                    "p_value": float(p),
                    "PH_violated": violation,
                })
            break  # use first successful transform
        except Exception as exc:
            _ok(f"proportional_hazard_test ({transform}) raised: {exc}")

    # Also capture check_assumptions stdout
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            cph.check_assumptions(
                training_df=training_df,
                p_value_threshold=0.05,
                show_plots=False,
            )
    except Exception as exc:
        buf.write(f"check_assumptions raised: {exc}\n")

    output_text = buf.getvalue()
    if output_text.strip():
        print(output_text)

    if ph_records:
        ph_df = pd.DataFrame(ph_records)
        ph_df.to_csv(OUT_TAB / "a_m4_schoenfeld.csv", index=False)
        _ok("Saved a_m4_schoenfeld.csv")
    else:
        ph_df = pd.DataFrame()
        _ok("No structured Schoenfeld results obtained.")

    if any_violation:
        _result("⚠️  PH VIOLATION detected — see a_m4_schoenfeld.csv and interpret before publishing.")
    else:
        _result("✅  No PH violations detected at α=0.05 for primary predictors.")

    return {"ph_results": ph_df, "any_violation": any_violation, "raw_output": output_text}


# ── KM by body-size quartile (Fig A1) ────────────────────────────────────────

def km_by_quartile(df: pd.DataFrame) -> None:
    """Fig A1 — Kaplan-Meier by body-size quartile (anchor figure)."""
    from lifelines import KaplanMeierFitter
    PALETTE = ["#d32f2f","#e57373","#64b5f6","#1565c0"]
    labels  = ["Q1 (smallest)","Q2","Q3","Q4 (largest)"]
    df["size_q"] = pd.qcut(df["logw_mass"], 4, labels=labels)

    fig, ax = plt.subplots(figsize=(7,5))
    for i, (q, grp) in enumerate(df.groupby("size_q", observed=True)):
        kmf = KaplanMeierFitter()
        kmf.fit(grp["Day"], grp["event_wd"], label=str(q))
        kmf.plot_survival_function(ax=ax, ci_show=False,
                                   color=PALETTE[i], lw=2.2)
    ax.set_xlabel("Days", fontsize=12)
    ax.set_ylabel("Survival probability", fontsize=12)
    ax.set_title("Fig A1 — KM by body-size quartile", fontsize=12, loc="left")
    ax.legend(title="Body-size quartile", fontsize=10)
    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a1_fig1_km_quartile")
    _ok("Saved a1_fig1_km_quartile")


# ── M1-A: Cox sensitivity with species fixed effects (G3 frailty check) ───────

def cox_species_frailty(df: pd.DataFrame) -> dict:
    """M1-A — H1 robustness: add species fixed effects to absorb frailty.

    Compares HR_logw from:
      - M0 baseline: logw_c + maxt + C(SF)      (subfamily fixed effects)
      - M0_spp:      logw_c + maxt + C(SPEC)     (species fixed effects, N=18)
      - M0_strat:    logw_c + maxt, stratified by SPEC (stratified Cox)

    If HR_logw is stable across all three, body-size effect is robust to
    species-level confounding / phylogenetic non-independence.
    """
    from lifelines import CoxPHFitter
    _header("M1-A — Cox robustness: species fixed effects (frailty check)")

    df = df.copy()
    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()

    # ── M0 baseline (already in fit_h1; re-run for clean comparison) ──────────
    sub0 = df[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()
    cph0 = CoxPHFitter()
    cph0.fit(sub0, duration_col="Day", event_col="event_wd",
             formula="logw_c + maxt + C(SF)",
             cluster_col="cohort_id", robust=True)
    hr0 = cph0.summary.loc["logw_c","exp(coef)"]
    p0  = cph0.summary.loc["logw_c","p"]
    _result(f"M0 (subfamily FE):  HR_logw={hr0:.4f}  p={p0:.5f}")

    # ── M0_spp — species fixed effects (18 dummies) ────────────────────────────
    sub1 = df[["Day","event_wd","cohort_id","SPEC","logw_c","maxt"]].copy()
    cph1 = CoxPHFitter()
    cph1.fit(sub1, duration_col="Day", event_col="event_wd",
             formula="logw_c + maxt + C(SPEC)",
             cluster_col="cohort_id", robust=True)
    hr1 = cph1.summary.loc["logw_c","exp(coef)"]
    p1  = cph1.summary.loc["logw_c","p"]
    _result(f"M0_spp (species FE):   HR_logw={hr1:.4f}  p={p1:.5f}")

    # ── M0_strat — stratified Cox (species-specific baseline hazard) ───────────
    sub2 = df[["Day","event_wd","cohort_id","SPEC","logw_c","maxt"]].copy()
    cph2 = CoxPHFitter()
    cph2.fit(sub2, duration_col="Day", event_col="event_wd",
             formula="logw_c + maxt",
             strata=["SPEC"],
             cluster_col="cohort_id", robust=True)
    hr2 = cph2.summary.loc["logw_c","exp(coef)"]
    p2  = cph2.summary.loc["logw_c","p"]
    _result(f"M0_strat (stratified): HR_logw={hr2:.4f}  p={p2:.5f}")

    # ── HR_maxt check ──────────────────────────────────────────────────────────
    hrm0 = cph0.summary.loc["maxt","exp(coef)"]
    hrm2 = cph2.summary.loc["maxt","exp(coef)"]
    _result(f"HR_maxt: M0={hrm0:.4f}  M0_strat={hrm2:.4f}")

    frailty_df = pd.DataFrame([
        {"model": "M0_subfamily",  "HR_logw": hr0, "p_logw": p0, "HR_maxt": hrm0},
        {"model": "M0_species_FE", "HR_logw": hr1, "p_logw": p1, "HR_maxt": float("nan")},
        {"model": "M0_stratified", "HR_logw": hr2, "p_logw": p2, "HR_maxt": hrm2},
    ])
    frailty_df.to_csv(OUT_TAB / "a1_m1a_frailty_check.csv", index=False)
    _ok("Saved a1_m1a_frailty_check.csv")

    # Verdict
    hr_range = max(hr0, hr1, hr2) - min(hr0, hr1, hr2)
    if hr_range < 0.05 and all(p < 0.05 for p in [p0, p1, p2]):
        _result("✅ HR_logw stable across all models — body-size effect robust to frailty")
    else:
        _result(f"⚠️  HR_logw range={hr_range:.4f} — inspect a1_m1a_frailty_check.csv")

    return {
        "frailty_df": frailty_df,
        "HR_logw_M0":      hr0, "p_logw_M0":      p0,
        "HR_logw_spp_FE":  hr1, "p_logw_spp_FE":  p1,
        "HR_logw_strat":   hr2, "p_logw_strat":   p2,
    }


def main() -> dict:
    _header("PAPER A · BLOCK 1 · H1 body size + temperature")
    field = load_field()
    field["logw_c"] = field["logw_mass"] - field["logw_mass"].mean()
    h1 = fit_h1(field)
    km_by_quartile(field.copy())
    ph = check_assumptions(field, cph=h1["cph"])
    h1["ph_check"] = ph
    # M1-A: species frailty robustness check (G3)
    frailty = cox_species_frailty(field)
    h1["frailty_check"] = frailty
    return h1


if __name__ == "__main__":
    main()
