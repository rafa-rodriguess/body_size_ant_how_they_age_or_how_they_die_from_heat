"""
block1_duration/cox_social.py  —  Paper A · Bloco 1
====================================================
H2a: Colony size moderates body-size effect? (OLS, N=35 colonies) → NULL
H2b: Forage rate moderates body-size effect? (Cox PH interaction) → NULL

Key results (already obtained):
  H2a: OLS logw×colony_size  p=0.776  → null
  H2b: Cox HR_logw×fr = 0.915  p=0.148  (LRT p=0.014 directional)
  → Reportar em 1 parágrafo nos Results

Outputs → outputs/paperA/tables/
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.common.load import load_field, load_lab
from src.common.aggregate import to_cohort, to_colony

OUT_TAB = ROOT / "outputs" / "paperA" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>   {m}")
def _ok(m):     print(f"  [OK]  {m}")


# ── H2b: Cox PH interaction with forage_rate ──────────────────────────────────

def fit_h2b(df: pd.DataFrame) -> dict:
    """H2b — foraging rate moderates body-size benefit (Cox PH)."""
    from lifelines import CoxPHFitter
    _header("H2b — Cox interaction: logw_c × forage_rate")

    df = df.dropna(subset=["forage_rate"]).copy()
    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()
    df["fr_c"]   = df["forage_rate"] - df["forage_rate"].mean()
    df["maxt_c"] = df["maxt"] - df["maxt"].mean()
    df["logw_fr"] = df["logw_c"] * df["fr_c"]

    # M1 — main effects
    sub1 = df[["Day","event_wd","cohort_id","SF","logw_c","fr_c","maxt_c"]].copy()
    cph1 = CoxPHFitter()
    cph1.fit(sub1, duration_col="Day", event_col="event_wd",
             formula="logw_c + fr_c + maxt_c + C(SF)",
             cluster_col="cohort_id", robust=True)

    # M2 — interaction
    sub2 = df[["Day","event_wd","cohort_id","SF","logw_c","fr_c","maxt_c","logw_fr"]].copy()
    cph2 = CoxPHFitter()
    cph2.fit(sub2, duration_col="Day", event_col="event_wd",
             formula="logw_c + fr_c + maxt_c + logw_fr + C(SF)",
             cluster_col="cohort_id", robust=True)

    LR  = 2*(cph2.log_likelihood_ - cph1.log_likelihood_)
    p_lrt = chi2.sf(LR, df=1)
    row   = cph2.summary.loc["logw_fr"]
    _result(f"HR_logw×fr = {row['exp(coef)']:.4f}  p={row['p']:.4f}")
    _result(f"LRT χ²(1)={LR:.3f}  p={p_lrt:.4f}  ΔAIC={cph2.AIC_partial_-cph1.AIC_partial_:.2f}")

    out = cph2.summary[["coef","exp(coef)","exp(coef) lower 95%","exp(coef) upper 95%","p"]]
    out.reset_index().to_csv(OUT_TAB / "a1_h2b_cox_social.csv", index=False)
    _ok("Saved a1_h2b_cox_social.csv")
    return {"cph_full": cph2, "LRT_p": p_lrt,
            "HR_interact": row["exp(coef)"], "p_interact": row["p"]}


# ── H2a: OLS colony level ─────────────────────────────────────────────────────

def fit_h2a(field: pd.DataFrame) -> dict:
    """H2a — colony size moderates body-size benefit (OLS, N=35)."""
    import statsmodels.formula.api as smf
    _header("H2a — OLS colony level: total_days ~ logw × colony_size")

    cohorts = to_cohort(field)
    colony  = to_colony(cohorts)
    colony  = colony.dropna(subset=["colony_size","logw_mass","total_days"])
    colony["logw_c"] = colony["logw_mass"] - colony["logw_mass"].mean()
    colony["cs_c"]   = np.log10(colony["colony_size"]) - np.log10(colony["colony_size"]).mean()
    colony["logw_cs"] = colony["logw_c"] * colony["cs_c"]

    m = smf.ols("total_days ~ logw_c + cs_c + logw_cs + C(SF)",
                data=colony).fit(cov_type="HC3")
    _result(f"N colonies = {len(colony)}")
    _result(f"p(logw×cs) = {m.pvalues.get('logw_cs', float('nan')):.4f}")
    m.summary2().tables[1].to_csv(OUT_TAB / "a1_h2a_ols_colony.csv")
    _ok("Saved a1_h2a_ols_colony.csv")
    return {"model": m}


def main() -> None:
    _header("PAPER A · BLOCK 1 · H2 social context (null)")
    field = load_field()
    fit_h2b(field)
    fit_h2a(field)


if __name__ == "__main__":
    main()
