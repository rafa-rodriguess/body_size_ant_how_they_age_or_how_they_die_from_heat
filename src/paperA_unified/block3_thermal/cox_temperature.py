"""
block3_thermal/cox_temperature.py  —  Paper A · Bloco 3
========================================================
H7: Temperature increases worker mortality (HR_maxt > 1)
    → Already confirmed: HR=1.036/°C, p<0.001

This script re-runs H7 standalone and saves the clean output.
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.common.load import load_field

OUT_TAB = ROOT / "outputs" / "paperA" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>   {m}")
def _ok(m):     print(f"  [OK]  {m}")


def fit_h7(df: pd.DataFrame) -> dict:
    """H7 — temperature main effect on worker mortality."""
    from lifelines import CoxPHFitter
    _header("H7 — Temperature main effect (HR_maxt > 1)")

    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()
    sub = df[["Day","event_wd","cohort_id","SF","logw_c","maxt"]].copy()
    cph = CoxPHFitter()
    cph.fit(sub, duration_col="Day", event_col="event_wd",
            formula="logw_c + maxt + C(SF)",
            cluster_col="cohort_id", robust=True)

    s = cph.summary
    row = s.loc["maxt"]
    _result(f"HR_maxt = {row['exp(coef)']:.4f}  "
            f"95%CI [{row['exp(coef) lower 95%']:.4f}, {row['exp(coef) upper 95%']:.4f}]  "
            f"p={row['p']:.6f}")
    _result(f"Per 10°C increase: HR = {row['exp(coef)']**10:.3f}×")

    s[["coef","exp(coef)","exp(coef) lower 95%","exp(coef) upper 95%","p"]].reset_index()\
      .to_csv(OUT_TAB / "a3_h7_temperature_main.csv", index=False)
    _ok("Saved a3_h7_temperature_main.csv")
    return {"cph": cph, "HR_maxt": row["exp(coef)"],
            "p_maxt": row["p"], "AIC": cph.AIC_partial_,
            "loglik": cph.log_likelihood_}


def main() -> dict:
    _header("PAPER A · BLOCK 3 · H7 temperature main effect")
    field = load_field()
    return fit_h7(field)


if __name__ == "__main__":
    main()
