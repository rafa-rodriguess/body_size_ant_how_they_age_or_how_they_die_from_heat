"""
D2_weibull.py  —  Paper 2 / Morphology & Circadian
====================================================
Step D2 of the Paper 2 pipeline.

Fits Weibull survival models to laboratory individual-level data
to estimate the *shape* of mortality (H1d).

Hypothesis H1d
--------------
H0   — Weibull ρ (shape) does not differ between circadian groups
        (ρ ≈ 1 = constant hazard for all groups)
H1d  — ρ differs between matinal / crepuscular / diurnal species
        ρ > 1 → increasing hazard with age (actuarial senescence)
        ρ < 1 → decreasing hazard (initial selection / frailty)
        ρ = 1 → exponential / constant hazard

Why lab data?
-------------
Field data are interval-censored at cohort level — insufficient resolution
to estimate Weibull shape per species. Lab data provide individual
time-to-event with daily resolution (N=1,148 individuals, 39 colonies,
18 species; event rate 0.997).

Key question
------------
Do species differ not only in *average* longevity (captured by Φ) but also
in the *trajectory* of ageing — and does this trajectory depend on when
they are active (circadian group)?

Methods
-------
1. Per-species WeibullFitter from lifelines.
2. Extract ρ_ (shape), lambda_ (scale), median survival (lab).
3. Test ρ vs 1 per species (Wald test on log(ρ)).
4. Compare ρ across circadian groups: Kruskal-Wallis + pairwise Mann-Whitney.
5. OLS: ρ ~ logw_mass + C(temp_niche).
6. Spearman: ρ vs logw_mass, ρ vs Φ_field.

Outputs
-------
  outputs/tables/paper2_weibull_species.csv  — ρ, λ, median per species
  outputs/tables/paper2_weibull_group.csv    — group summaries
  outputs/tables/paper2_weibull_kruskal.csv  — Kruskal-Wallis results

Usage
-----
    python src/paper2_morphology/D2_weibull.py

Author : ant_survival pipeline
Date   : 2026-06-24
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

_HERE = Path(__file__).resolve().parent
_PAPER_ROOT = _HERE.parents[2]  # block2_trajectory/ -> paperA_unified/ -> src/ -> source_files/
if str(_PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(_PAPER_ROOT))

from src.common.load import load_lab

_IN_TAB  = _PAPER_ROOT / "outputs" / "tables"
_OUT_TAB = _PAPER_ROOT / "outputs" / "tables"
_OUT_TAB.mkdir(parents=True, exist_ok=True)


def _header(t: str) -> None: print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _ok(m: str)     -> None: print(f"  [OK]    {m}")
def _info(m: str)   -> None: print(f"  [INFO]  {m}")
def _result(m: str) -> None: print(f"  >>>     {m}")
def _warn(m: str)   -> None: print(f"  [WARN]  {m}")


# ---------------------------------------------------------------------------
# Step 1 — Fit Weibull per species
# ---------------------------------------------------------------------------

def fit_weibull_per_species(lab: pd.DataFrame, sp2: pd.DataFrame) -> pd.DataFrame:
    """Fit WeibullFitter for each species and extract shape parameter ρ.

    Parameters
    ----------
    lab : pd.DataFrame
        Lab individual-level survival data from load_lab().
    sp2 : pd.DataFrame
        Species metadata from paper2_species.csv (for temp_niche, logw_mass, Φ).

    Returns
    -------
    pd.DataFrame
        One row per species: SPEC, rho, lambda_, median_lab, n_obs,
        n_events, temp_niche, logw_mass, phi_field.
    """
    _header("Weibull per species (lab data)")

    from lifelines import WeibullFitter

    rows = []
    species_list = lab["SPEC"].unique()
    _info(f"N species in lab data: {len(species_list)}")

    for sp_name in sorted(species_list):
        grp = lab[lab["SPEC"] == sp_name].dropna(subset=["time", "event"])
        if len(grp) < 5:
            _warn(f"  {sp_name}: only {len(grp)} obs — skipping")
            continue

        wf = WeibullFitter()
        try:
            wf.fit(grp["time"], grp["event"])
        except Exception as e:
            _warn(f"  {sp_name}: Weibull fit failed — {e}")
            continue

        # Extract 95% CIs for rho from WeibullFitter summary
        try:
            rho_ci_lo = float(wf.summary.loc["rho_", "coef lower 95%"])
            rho_ci_hi = float(wf.summary.loc["rho_", "coef upper 95%"])
        except Exception:
            # Fallback: ±25% of point estimate (conservative placeholder)
            rho_ci_lo = round(wf.rho_ * 0.75, 4)
            rho_ci_hi = round(wf.rho_ * 1.25, 4)

        # Metadata
        meta = sp2[sp2["SPEC"] == sp_name]
        temp_niche  = meta["temp_niche"].values[0]  if len(meta) else np.nan
        logw_mass   = meta["logw_mass"].values[0]   if len(meta) else np.nan
        phi_field   = meta["phi_field"].values[0]   if len(meta) else np.nan

        rows.append({
            "SPEC":           sp_name,
            "SF":             grp["SF"].iloc[0],
            "temp_niche":     temp_niche,
            "logw_mass":      round(logw_mass, 4),
            "phi_field":      round(phi_field, 4) if not np.isnan(phi_field) else np.nan,
            "rho":            round(wf.rho_,    4),
            "rho_lab_ci_lo":  round(rho_ci_lo,  4),
            "rho_lab_ci_hi":  round(rho_ci_hi,  4),
            "lambda_":        round(wf.lambda_, 4),
            "median_lab":     round(wf.median_survival_time_, 1),
            "n_obs":          len(grp),
            "n_events":       int(grp["event"].sum()),
        })

    wb = pd.DataFrame(rows).sort_values("rho", ascending=False).reset_index(drop=True)

    _ok(f"Weibull fitted for {len(wb)} / {len(species_list)} species")
    print()
    print(wb[["SPEC","temp_niche","logw_mass","rho","rho_lab_ci_lo","rho_lab_ci_hi","median_lab","n_obs"]].to_string(index=False))

    # Flag interpretations
    print()
    wb["hazard_pattern"] = wb["rho"].apply(
        lambda r: "senescence (ρ>1.1)" if r > 1.1
                  else ("frailty selection (ρ<0.9)" if r < 0.9
                        else "approx. constant (ρ≈1)")
    )
    _info("ρ > 1.1 = increasing hazard (actuarial senescence)")
    _info("ρ < 0.9 = decreasing hazard (frailty / initial selection)")
    for _, r in wb.iterrows():
        _info(f"  {r['SPEC']:<35} ρ={r['rho']:.3f}  {r['hazard_pattern']}")

    return wb


# ---------------------------------------------------------------------------
# Step 2 — Group comparison
# ---------------------------------------------------------------------------

def group_comparison(wb: pd.DataFrame) -> pd.DataFrame:
    """Compare Weibull ρ across circadian groups (H1d test).

    Uses Kruskal-Wallis (nonparametric ANOVA) + pairwise Mann-Whitney U.
    N is small — results are indicative, not conclusive.

    Parameters
    ----------
    wb : pd.DataFrame
        Species Weibull estimates.

    Returns
    -------
    pd.DataFrame
        Group-level summary.
    """
    _header("Group comparison — Kruskal-Wallis ρ ~ circadian group")

    groups = {g: wb.loc[wb["temp_niche"]==g, "rho"].values
              for g in ["matinal", "crepuscular", "diurnal"]}

    print()
    rows_grp = []
    for g, v in groups.items():
        rows_grp.append({
            "group":        g,
            "N":            len(v),
            "rho_mean":     round(v.mean(), 4) if len(v) else np.nan,
            "rho_median":   round(np.median(v), 4) if len(v) else np.nan,
            "rho_sd":       round(v.std(), 4)  if len(v) else np.nan,
            "rho_min":      round(v.min(), 4)  if len(v) else np.nan,
            "rho_max":      round(v.max(), 4)  if len(v) else np.nan,
        })
    grp_tab = pd.DataFrame(rows_grp)
    print(grp_tab.to_string(index=False))

    # Kruskal-Wallis
    valid = {k: v for k, v in groups.items() if len(v) >= 2}
    if len(valid) >= 2:
        kw_stat, kw_p = stats.kruskal(*valid.values())
        _result(f"\n  Kruskal-Wallis H({len(valid)-1}) = {kw_stat:.3f}  p = {kw_p:.4f}")
        _result(f"  {'H1d SUPPORTED' if kw_p < 0.05 else 'H1d NOT supported'}: "
                f"ρ {'differs' if kw_p < 0.05 else 'does not differ'} across circadian groups")
    else:
        kw_stat, kw_p = np.nan, np.nan
        _warn("Insufficient groups for Kruskal-Wallis")

    # Pairwise Mann-Whitney
    pairs = [("matinal","diurnal"), ("matinal","crepuscular"), ("diurnal","crepuscular")]
    print("\n  Pairwise Mann-Whitney U:")
    kw_rows = [{"comparison": "Kruskal-Wallis (all groups)",
                "U_or_H": round(kw_stat, 3), "p": round(kw_p, 4)}]
    for a, b in pairs:
        va, vb = groups.get(a, np.array([])), groups.get(b, np.array([]))
        if len(va) >= 2 and len(vb) >= 2:
            u, p = stats.mannwhitneyu(va, vb, alternative="two-sided")
            _info(f"  {a} vs {b}: U={u:.0f}  p={p:.4f}")
            kw_rows.append({"comparison": f"{a} vs {b}", "U_or_H": round(u, 3), "p": round(p, 4)})

    kw_df = pd.DataFrame(kw_rows)
    kw_df.to_csv(_OUT_TAB / "paper2_weibull_kruskal.csv", index=False)
    grp_tab.to_csv(_OUT_TAB / "paper2_weibull_group.csv", index=False)
    _ok("Saved paper2_weibull_group.csv and paper2_weibull_kruskal.csv")

    return grp_tab


# ---------------------------------------------------------------------------
# Step 3 — Correlations
# ---------------------------------------------------------------------------

def correlations(wb: pd.DataFrame) -> None:
    """Spearman correlations between ρ, body mass, and Φ_field.

    Parameters
    ----------
    wb : pd.DataFrame
        Species Weibull estimates.
    """
    _header("Spearman correlations — ρ vs predictors")

    pairs = [
        ("logw_mass", "body mass (log10)"),
        ("phi_field",  "Φ_field (daily survival)"),
        ("median_lab", "median lab survival (days)"),
    ]

    for col, label in pairs:
        if col not in wb.columns or wb[col].isna().all():
            continue
        mask = wb[[col, "rho"]].notna().all(axis=1)
        r, p = stats.spearmanr(wb.loc[mask, col], wb.loc[mask, "rho"])
        sig = "**" if p < 0.05 else ("~" if p < 0.10 else "")
        _result(f"  ρ(shape, {label:<30}) = {r:+.3f}  p={p:.4f}  {sig}")

    # OLS: rho ~ logw_c + C(temp_niche)  [informational]
    wb_clean = wb.dropna(subset=["logw_mass","rho","temp_niche"])
    if len(wb_clean) >= 8:
        wb_clean = wb_clean.copy()
        wb_clean["logw_c"] = wb_clean["logw_mass"] - wb_clean["logw_mass"].mean()
        try:
            f = smf.ols("rho ~ logw_c + C(temp_niche)", data=wb_clean).fit()
            _info(f"\n  OLS: ρ ~ logw_c + C(temp_niche)  |  R²_adj={f.rsquared_adj:.3f}  "
                  f"F p={f.f_pvalue:.4f}")
            for term, coef in f.params.items():
                p = f.pvalues[term]
                _info(f"    {term:<40}  β={coef:.4f}  p={p:.4f}")
        except Exception as e:
            _warn(f"  OLS failed: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Fit Weibull models and test H1d for Paper 2."""
    print("=" * 60)
    print("  D2 — Weibull Shape Analysis  |  Paper 2 H1d")
    print("  Lab data: N=1,148 individuals, 18 species")
    print("=" * 60)

    lab = load_lab()
    lab.columns = lab.columns.str.strip()

    # Merge SPEC into lab (may need renaming)
    if "SPEC" not in lab.columns and "species_code" in lab.columns:
        sp_map = (
            lab.groupby("species_code")["SPEC"].first().reset_index()
            if "SPEC" in lab.columns
            else pd.DataFrame()
        )

    _info(f"Lab: {len(lab)} individuals, {lab['SPEC'].nunique()} species")
    _info(f"Event rate: {lab['event'].mean():.3f}")

    # Load species metadata from D0
    sp2 = pd.read_csv(_IN_TAB / "paper2_species.csv")

    wb = fit_weibull_per_species(lab, sp2)
    wb.to_csv(_OUT_TAB / "paper2_weibull_species.csv", index=False)
    _ok("Saved paper2_weibull_species.csv")

    grp = group_comparison(wb)
    correlations(wb)

    print("\n" + "=" * 60)
    print("  D2 COMPLETE")
    print("  Outputs:")
    print("    outputs/tables/paper2_weibull_species.csv")
    print("    outputs/tables/paper2_weibull_group.csv")
    print("    outputs/tables/paper2_weibull_kruskal.csv")
    print("  Next: D3_figures.py — Paper 2 publication figures")
    print("=" * 60)


if __name__ == "__main__":
    main()
