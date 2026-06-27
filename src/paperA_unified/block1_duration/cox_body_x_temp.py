"""
block1_duration/cox_body_x_temp.py  —  Paper A · Bloco 1
=========================================================
H3a: Body size attenuates the thermal mortality effect? → NULL (Scenario C)

Key results (already obtained):
  HR_body×maxt = 1.004  p=0.724  LRT p=0.457  ΔAIC=+1.45
  → Body size does NOT buffer thermal mortality

Outputs → outputs/paperA/tables/
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.common.load import load_field

OUT_TAB = ROOT / "outputs" / "paperA" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>   {m}")
def _ok(m):     print(f"  [OK]  {m}")


def fit_h3a(df: pd.DataFrame) -> dict:
    """H3a — body size × temperature interaction (null test)."""
    from lifelines import CoxPHFitter
    _header("H3a — Cox: body × maxt interaction (H2 null test)")

    df["logw_c"]      = df["logw_mass"] - df["logw_mass"].mean()
    df["maxt_c"]      = df["maxt"]      - df["maxt"].mean()
    df["logw_x_maxt"] = df["logw_c"]   * df["maxt_c"]

    sub0 = df[["Day","event_wd","cohort_id","SF","logw_c","maxt_c"]].copy()
    cph0 = CoxPHFitter()
    cph0.fit(sub0, duration_col="Day", event_col="event_wd",
             formula="logw_c + maxt_c + C(SF)",
             cluster_col="cohort_id", robust=True)

    sub1 = df[["Day","event_wd","cohort_id","SF","logw_c","maxt_c","logw_x_maxt"]].copy()
    cph1 = CoxPHFitter()
    cph1.fit(sub1, duration_col="Day", event_col="event_wd",
             formula="logw_c + maxt_c + logw_x_maxt + C(SF)",
             cluster_col="cohort_id", robust=True)

    LR    = 2*(cph1.log_likelihood_ - cph0.log_likelihood_)
    p_lrt = chi2.sf(LR, df=1)
    row   = cph1.summary.loc["logw_x_maxt"]
    _result(f"HR_body×maxt = {row['exp(coef)']:.5f}  p={row['p']:.5f}")
    _result(f"LRT χ²(1)={LR:.4f}  p={p_lrt:.4f}  ΔAIC={cph1.AIC_partial_-cph0.AIC_partial_:.3f}")
    verdict = ("✅ H3a SUPPORTED" if row["exp(coef)"] < 1 and row["p"] < 0.05
               else "☐  H3a NULL — size-independent thermal risk")
    _result(verdict)

    cph1.summary[["coef","exp(coef)","exp(coef) lower 95%","exp(coef) upper 95%","p"]].reset_index()\
        .to_csv(OUT_TAB / "a1_h3a_body_x_temp.csv", index=False)
    _ok("Saved a1_h3a_body_x_temp.csv")
    return {"cph": cph1, "HR_interact": row["exp(coef)"],
            "p_interact": row["p"], "LRT_p": p_lrt,
            "ΔAIC": cph1.AIC_partial_ - cph0.AIC_partial_}


def main() -> None:
    _header("PAPER A · BLOCK 1 · H3a body × temperature (null)")
    field = load_field()
    fit_h3a(field)


if __name__ == "__main__":
    main()
