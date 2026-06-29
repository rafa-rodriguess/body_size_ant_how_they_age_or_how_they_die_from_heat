"""
cox_genus_frailty.py — Paper A · Block 1: Cox stratified by genus
==================================================================
Refits M0 with genus as strata (genus-specific baseline hazard) to
address reviewer concern that species within the same genus share
unmeasured traits that inflate apparent subfamily-level variation.

Genus assignment: first word of SPEC name (e.g. "Rhytidoponera_metallica"
→ genus "Rhytidoponera").

Models compared
---------------
M0_base    : hazard ~ logw_c + maxt + C(SF)          (baseline)
M0_genus   : hazard ~ logw_c + maxt + C(SF),  strata = genus

If HR_logw and HR_maxt are stable across both, the main effects are
robust to genus-level clustering.

Outputs
-------
  outputs/paperA/tables/a1_cox_genus_frailty.csv
    — HR_logw, HR_maxt, p-values for both models + comparison

Author: ant_survival pipeline (A4 reviewer response)
Date  : 2026-06-28
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_HERE    = Path(__file__).resolve().parent
ROOT_SRC = _HERE.parents[3]   # source_files/
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

OUT_TAB = ROOT_SRC / "outputs" / "paperA" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

from src.common.load import load_field


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>  {m}")
def _ok(m):     print(f"  [OK] {m}")
def _warn(m):   print(f"  [WARN] {m}")


def add_genus(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'genus' column = first word of SPEC (before underscore)."""
    df = df.copy()
    df["genus"] = df["SPEC"].str.split("_").str[0]
    return df


def fit_cox_genus_frailty(df: pd.DataFrame) -> pd.DataFrame:
    """Compare M0 baseline vs M0 stratified by genus."""
    from lifelines import CoxPHFitter
    _header("Cox genus frailty: M0_base vs M0_genus_strata")

    df = add_genus(df)
    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()

    genus_counts = df.groupby("genus")["SPEC"].nunique()
    multi_genus  = genus_counts[genus_counts > 1].index.tolist()
    _result(f"Genera with ≥2 species: {multi_genus}  ({len(multi_genus)} genera)")
    _result(f"Total genera: {df['genus'].nunique()}")

    rows = []

    # M0 baseline
    sub0 = df[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()
    cph0 = CoxPHFitter()
    cph0.fit(sub0, duration_col="Day", event_col="event_wd",
             formula="logw_c + maxt + C(SF)",
             cluster_col="cohort_id", robust=True)
    hr0_w = float(cph0.summary.loc["logw_c","exp(coef)"])
    p0_w  = float(cph0.summary.loc["logw_c","p"])
    hr0_t = float(cph0.summary.loc["maxt","exp(coef)"])
    p0_t  = float(cph0.summary.loc["maxt","p"])
    _result(f"M0_base:       HR_logw={hr0_w:.4f}  p={p0_w:.4f}  |  "
            f"HR_maxt={hr0_t:.4f}  p={p0_t:.4f}")
    rows.append({"model": "M0_base",
                 "HR_logw": hr0_w, "p_logw": p0_w,
                 "HR_maxt": hr0_t, "p_maxt": p0_t,
                 "note": "subfamily fixed effects (baseline)"})

    # M0_genus_strata
    sub1 = df[["Day","event_wd","cohort_id","SF","logw_c","maxt","genus"]].copy()
    cph1 = CoxPHFitter()
    try:
        cph1.fit(sub1, duration_col="Day", event_col="event_wd",
                 formula="logw_c + maxt + C(SF)",
                 strata=["genus"],
                 cluster_col="cohort_id", robust=True)
        hr1_w = float(cph1.summary.loc["logw_c","exp(coef)"])
        p1_w  = float(cph1.summary.loc["logw_c","p"])
        hr1_t = float(cph1.summary.loc["maxt","exp(coef)"])
        p1_t  = float(cph1.summary.loc["maxt","p"])
        _result(f"M0_genus_strat: HR_logw={hr1_w:.4f}  p={p1_w:.4f}  |  "
                f"HR_maxt={hr1_t:.4f}  p={p1_t:.4f}")
        rows.append({"model": "M0_genus_strata",
                     "HR_logw": hr1_w, "p_logw": p1_w,
                     "HR_maxt": hr1_t, "p_maxt": p1_t,
                     "note": "genus-stratified (genus-specific baseline hazard)"})

        # Verdict
        hr_range = abs(hr0_w - hr1_w)
        _result(f"HR_logw range (base vs genus-strat): {hr_range:.4f}")
        if hr_range < 0.05:
            _result("✅ HR_logw stable — body-size effect robust to genus clustering")
        else:
            _warn(f"⚠️  HR_logw shifts by {hr_range:.4f} under genus stratification — discuss")

        hr_t_range = abs(hr0_t - hr1_t)
        _result(f"HR_maxt range: {hr_t_range:.4f}")
        if hr_t_range < 0.01:
            _result("✅ HR_maxt stable under genus stratification")

    except Exception as exc:
        _warn(f"M0_genus_strata fit failed: {exc}")
        rows.append({"model": "M0_genus_strata",
                     "HR_logw": float("nan"), "p_logw": float("nan"),
                     "HR_maxt": float("nan"), "p_maxt": float("nan"),
                     "note": f"fit failed: {exc}"})

    result_df = pd.DataFrame(rows)
    result_df.to_csv(OUT_TAB / "a1_cox_genus_frailty.csv", index=False)
    _ok("Saved a1_cox_genus_frailty.csv")
    return result_df


def main() -> pd.DataFrame:
    _header("PAPER A · BLOCK 1 — Cox genus frailty robustness (A4)")
    field = load_field()
    return fit_cox_genus_frailty(field)


if __name__ == "__main__":
    main()
