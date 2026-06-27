"""
D1_models.py  —  Paper 2 / Morphology & Circadian
===================================================
Step D1 of the Paper 2 pipeline.

Tests H1a: does peak activity hour (peak_niche) predict daily survival
probability (Φ_field) beyond what body mass already explains?

Hypothesis H1a
--------------
H0   — ΔR²_adj(peak_niche | body_mass) ≈ 0
H1a  — ΔR²_adj(peak_niche | body_mass) > 0
       Mechanism: diurnal species (active at peak heat) face higher
       thermal stress and accumulate oxidative damage faster.

Model sequence
--------------
M1  — phi_field ~ logw_c + C(SF)
      Baseline: body mass + subfamily (replicates Riskas et al.)

M2  — phi_field ~ peak_c + C(SF)
      Peak hour only (body mass absent)

M3  — phi_field ~ logw_c + peak_c + C(SF)
      Additive: both predictors

M4  — phi_field ~ logw_c + C(temp_niche) + C(SF)
      Categorical circadian group instead of continuous peak_c

M5  — phi_field ~ logw_c + C(temp_niche) + logw_c:C(temp_niche) + C(SF)
      Interaction: does body-size effect differ between circadian groups?

Key metric: ΔR²_adj = R²_adj(M3) − R²_adj(M1)  → H1a test
            ΔR²_adj_cat = R²_adj(M4) − R²_adj(M1)  → categorical version

Response variable
-----------------
Primary:   phi_field  (arcsine-sqrt transformed for OLS)
Secondary: phi_field  (untransformed, for comparison)

Data
----
N = 18 species. Input: outputs/tables/paper2_species.csv (from D0).

Outputs
-------
  outputs/tables/paper2_model_comparison.csv   — AIC, BIC, R²adj, ΔR² per model
  outputs/tables/paper2_coefficients_m3.csv    — M3 coefficient table
  outputs/tables/paper2_coefficients_m4.csv    — M4 coefficient table
  outputs/tables/paper2_r2_decomposition.csv   — ΔR² components for figure

Usage
-----
    python src/paper2_morphology/D1_models.py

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

_IN_TAB  = _PAPER_ROOT / "outputs" / "tables"
_OUT_TAB = _PAPER_ROOT / "outputs" / "tables"
_OUT_TAB.mkdir(parents=True, exist_ok=True)


def _header(t: str) -> None: print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _ok(m: str)     -> None: print(f"  [OK]    {m}")
def _info(m: str)   -> None: print(f"  [INFO]  {m}")
def _result(m: str) -> None: print(f"  >>>     {m}")
def _warn(m: str)   -> None: print(f"  [WARN]  {m}")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """Load prepared species table from D0.

    Returns
    -------
    pd.DataFrame
        Species dataset with arcsine-sqrt transformed Φ_field.
    """
    path = _IN_TAB / "paper2_species.csv"
    sp = pd.read_csv(path)

    # Arcsine-square-root transformation (variance-stabilising for proportions)
    sp["phi_asin"] = np.arcsin(np.sqrt(sp["phi_field"]))

    _ok(f"Loaded paper2_species.csv — {len(sp)} species × {len(sp.columns)} cols")
    _info(f"  Φ_field range: [{sp['phi_field'].min():.4f}, {sp['phi_field'].max():.4f}]")
    _info(f"  phi_asin range: [{sp['phi_asin'].min():.4f}, {sp['phi_asin'].max():.4f}]")
    return sp


# ---------------------------------------------------------------------------
# Fit all models
# ---------------------------------------------------------------------------

def fit_models(sp: pd.DataFrame) -> dict:
    """Fit OLS models M1–M5 on arcsine-transformed Φ_field.

    Parameters
    ----------
    sp : pd.DataFrame
        Species table with predictors.

    Returns
    -------
    dict
        Mapping of model name → fitted OLS result.
    """
    _header("OLS Models M1–M5  (response = arcsine-sqrt Φ_field)")

    formulas = {
        "M1_body":        "phi_asin ~ logw_c + C(SF)",
        "M2_peak":        "phi_asin ~ peak_c + C(SF)",
        "M3_additive":    "phi_asin ~ logw_c + peak_c + C(SF)",
        "M4_cat":         "phi_asin ~ logw_c + C(temp_niche) + C(SF)",
        "M5_interaction": "phi_asin ~ logw_c + C(temp_niche) + logw_c:C(temp_niche) + C(SF)",
    }

    fits = {}
    for name, formula in formulas.items():
        try:
            f = smf.ols(formula, data=sp).fit()
            fits[name] = f
        except Exception as e:
            _warn(f"  {name}: {e}")

    return fits, formulas


# ---------------------------------------------------------------------------
# Model comparison table
# ---------------------------------------------------------------------------

def model_comparison(fits: dict, formulas: dict) -> pd.DataFrame:
    """Build model comparison table.

    Parameters
    ----------
    fits : dict
        Fitted models from fit_models().
    formulas : dict
        Formula strings for display.

    Returns
    -------
    pd.DataFrame
        Comparison table with R²adj, AIC, BIC per model.
    """
    _header("Model comparison")

    rows = []
    r2_m1 = fits["M1_body"].rsquared_adj if "M1_body" in fits else np.nan

    for name, f in fits.items():
        rows.append({
            "Model":      name,
            "Formula":    formulas[name],
            "n_params":   len(f.params),
            "R2_adj":     round(f.rsquared_adj, 4),
            "delta_R2":   round(f.rsquared_adj - r2_m1, 4),
            "AIC":        round(f.aic, 3),
            "BIC":        round(f.bic, 3),
            "F_p":        round(f.f_pvalue, 4),
        })

    mc = pd.DataFrame(rows)

    print()
    print(mc[["Model", "n_params", "R2_adj", "delta_R2", "AIC", "F_p"]].to_string(index=False))

    # H1a test: ΔR² for peak_c (additive, M3 vs M1)
    dr2_cont = mc.loc[mc.Model=="M3_additive", "delta_R2"].values[0]
    dr2_cat  = mc.loc[mc.Model=="M4_cat",      "delta_R2"].values[0]

    print()
    _result(f"ΔR²_adj (peak_c linear,  M3−M1) = {dr2_cont:+.4f}")
    _result(f"ΔR²_adj (temp_niche cat, M4−M1) = {dr2_cat:+.4f}")

    if dr2_cont > 0:
        _result("H1a: peak_niche adds predictive value beyond body mass (positive ΔR²)")
    else:
        _result("H1a: peak_niche does NOT add predictive value (non-positive ΔR²)")

    mc.to_csv(_OUT_TAB / "paper2_model_comparison.csv", index=False)
    _ok("Saved paper2_model_comparison.csv")
    return mc


# ---------------------------------------------------------------------------
# Coefficient tables
# ---------------------------------------------------------------------------

def coef_table(fit, name: str, label_map: dict | None = None) -> pd.DataFrame:
    """Extract publication-ready coefficient table from OLS fit.

    Parameters
    ----------
    fit : OLS result
        Fitted statsmodels OLS.
    name : str
        Model name for saving.
    label_map : dict, optional
        Mapping of raw term names to display labels.

    Returns
    -------
    pd.DataFrame
        Coefficient table.
    """
    label_map = label_map or {}
    rows = []
    for term, coef in fit.params.items():
        se  = fit.bse[term]
        t   = fit.tvalues[term]
        p   = fit.pvalues[term]
        ci  = fit.conf_int().loc[term]
        p_fmt = "<0.001" if p < 0.001 else f"{p:.3f}"
        rows.append({
            "Term":             label_map.get(str(term), str(term)),
            "beta":             round(coef, 4),
            "SE":               round(se, 4),
            "t":                round(t, 3),
            "p":                p_fmt,
            "95CI":             f"[{ci.iloc[0]:.4f}, {ci.iloc[1]:.4f}]",
            "Significant_0.05": "Yes" if p < 0.05 else "No",
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(_OUT_TAB / f"paper2_coefficients_{name.lower()}.csv", index=False)
    return tab


def print_coef_tables(fits: dict) -> None:
    """Print and save coefficient tables for key models.

    Parameters
    ----------
    fits : dict
        Fitted models.
    """
    _header("Coefficient tables — M3 (additive) and M4 (categorical)")

    labels_m3 = {
        "Intercept":               "Intercept",
        "logw_c":                  "Body size (logw_c, centred)",
        "peak_c":                  "Peak activity hour (centred)",
        "C(SF)[T.Ectatomminae]":   "Subfamily: Ectatomminae",
        "C(SF)[T.Formicinae]":     "Subfamily: Formicinae",
        "C(SF)[T.Myrmeciinae]":    "Subfamily: Myrmeciinae",
        "C(SF)[T.Myrmicinae]":     "Subfamily: Myrmicinae",
    }
    labels_m4 = {
        "Intercept":                         "Intercept (diurnal reference)",
        "logw_c":                            "Body size (logw_c, centred)",
        "C(temp_niche)[T.crepuscular]":      "Circadian: crepuscular (ref=diurnal)",
        "C(temp_niche)[T.matinal]":          "Circadian: matinal (ref=diurnal)",
        "C(SF)[T.Ectatomminae]":             "Subfamily: Ectatomminae",
        "C(SF)[T.Formicinae]":              "Subfamily: Formicinae",
        "C(SF)[T.Myrmeciinae]":             "Subfamily: Myrmeciinae",
        "C(SF)[T.Myrmicinae]":              "Subfamily: Myrmicinae",
    }

    for name, labels, key in [
        ("M3 (additive: body + peak_c)", labels_m3, "M3_additive"),
        ("M4 (body + temp_niche cat)",   labels_m4, "M4_cat"),
    ]:
        print(f"\n--- {name} ---")
        print(f"  R²_adj = {fits[key].rsquared_adj:.4f}  |  "
              f"AIC = {fits[key].aic:.2f}  |  F p = {fits[key].f_pvalue:.4f}")
        tab = coef_table(fits[key], key, labels)
        print(tab.to_string(index=False))

    _ok("Saved paper2_coefficients_m3_additive.csv and paper2_coefficients_m4_cat.csv")


# ---------------------------------------------------------------------------
# R² decomposition
# ---------------------------------------------------------------------------

def r2_decomposition(sp: pd.DataFrame, fits: dict) -> pd.DataFrame:
    """Compute ΔR² components for stacked bar figure.

    Uses sequential model comparison:
    - Shared (baseline): R²_adj of intercept-only model
    - Body mass: R²_adj(M1) − baseline
    - Peak_niche: R²_adj(M3) − R²_adj(M1)
    - Subfamily: R²_adj(M1 with SF) − R²_adj(M1 no SF)
    - Unexplained: 1 − R²_adj(M3)

    Parameters
    ----------
    sp : pd.DataFrame
        Species dataset.
    fits : dict
        Fitted models.

    Returns
    -------
    pd.DataFrame
        Component table for figure.
    """
    _header("R² decomposition")

    # Null model (intercept only)
    f_null = smf.ols("phi_asin ~ 1", data=sp).fit()
    f_m1_no_sf = smf.ols("phi_asin ~ logw_c", data=sp).fit()

    r2_null = 0.0   # reference = null
    r2_body_nosf = max(0, f_m1_no_sf.rsquared_adj)
    r2_m1    = max(0, fits["M1_body"].rsquared_adj)
    r2_m3    = max(0, fits["M3_additive"].rsquared_adj)
    r2_m4    = max(0, fits["M4_cat"].rsquared_adj)

    r2_body  = r2_body_nosf
    r2_sf    = r2_m1 - r2_body_nosf
    r2_peak_cont = r2_m3 - r2_m1
    r2_peak_cat  = r2_m4 - r2_m1
    r2_unexpl    = 1.0 - r2_m3

    decomp = pd.DataFrame({
        "Component": ["Body mass (logw_mass)", "Subfamily", "Peak hour (linear)",
                      "Peak group (categorical)", "Unexplained"],
        "R2_contribution": [round(r2_body, 4), round(r2_sf, 4),
                            round(r2_peak_cont, 4), round(r2_peak_cat, 4),
                            round(r2_unexpl, 4)],
        "note": [
            "M1 no-SF vs null",
            "M1 − M1_noSF",
            "M3 − M1 (ΔR², H1a linear)",
            "M4 − M1 (ΔR², H1a categorical)",
            "1 − R²_adj(M3)",
        ],
    })

    print()
    print(decomp.to_string(index=False))

    _result(f"\n  ΔR² peak_c (linear):      {r2_peak_cont:+.4f}")
    _result(f"  ΔR² temp_niche (cat):     {r2_peak_cat:+.4f}")

    if r2_peak_cont > 0.02:
        _result("  H1a: meaningful improvement (ΔR² > 2%)")
    elif r2_peak_cont > 0:
        _result("  H1a: small positive improvement (ΔR² < 2%)")
    else:
        _result("  H1a: no improvement (ΔR² ≤ 0)")

    decomp.to_csv(_OUT_TAB / "paper2_r2_decomposition.csv", index=False)
    _ok("Saved paper2_r2_decomposition.csv")
    return decomp


# ---------------------------------------------------------------------------
# Permutation test for ΔR²
# ---------------------------------------------------------------------------

def permutation_test(sp: pd.DataFrame, n_perm: int = 2000) -> dict:
    """Permutation test for H1a: is ΔR²(peak_c | body_mass) > chance?

    Randomly shuffles peak_c labels and recomputes ΔR² 2000 times to
    build a null distribution. P-value = fraction of permutations with
    ΔR² ≥ observed.

    Parameters
    ----------
    sp : pd.DataFrame
        Species dataset.
    n_perm : int
        Number of permutations.

    Returns
    -------
    dict
        Keys: 'delta_r2_obs', 'p_perm', 'p_perm_cat'.
    """
    _header(f"Permutation test (n={n_perm}) — H1a null: ΔR²=0")

    rng = np.random.default_rng(42)

    def _dr2(df: pd.DataFrame, formula_base: str, formula_full: str) -> float:
        r0 = smf.ols(formula_base, data=df).fit().rsquared_adj
        r1 = smf.ols(formula_full, data=df).fit().rsquared_adj
        return r1 - r0

    obs_cont = _dr2(sp, "phi_asin ~ logw_c + C(SF)",
                       "phi_asin ~ logw_c + peak_c + C(SF)")
    obs_cat  = _dr2(sp, "phi_asin ~ logw_c + C(SF)",
                       "phi_asin ~ logw_c + C(temp_niche) + C(SF)")

    null_cont = np.empty(n_perm)
    null_cat  = np.empty(n_perm)
    for i in range(n_perm):
        sp_perm = sp.copy()
        sp_perm["peak_c"]    = rng.permutation(sp["peak_c"].values)
        sp_perm["temp_niche"] = rng.permutation(sp["temp_niche"].values)
        null_cont[i] = _dr2(sp_perm, "phi_asin ~ logw_c + C(SF)",
                                      "phi_asin ~ logw_c + peak_c + C(SF)")
        null_cat[i]  = _dr2(sp_perm, "phi_asin ~ logw_c + C(SF)",
                                      "phi_asin ~ logw_c + C(temp_niche) + C(SF)")

    p_cont = (null_cont >= obs_cont).mean()
    p_cat  = (null_cat  >= obs_cat).mean()

    _result(f"ΔR² observed (linear  peak_c): {obs_cont:+.4f}  permutation p = {p_cont:.4f}")
    _result(f"ΔR² observed (cat temp_niche): {obs_cat:+.4f}  permutation p = {p_cat:.4f}")

    sig_cont = "**" if p_cont < 0.05 else ("~" if p_cont < 0.10 else "ns")
    sig_cat  = "**" if p_cat  < 0.05 else ("~" if p_cat  < 0.10 else "ns")
    _result(f"Significance: linear={sig_cont}  categorical={sig_cat}")

    # Bootstrap 95% CI for ΔR² (observed)
    boot = np.empty(2000)
    rng2 = np.random.default_rng(43)
    for i in range(2000):
        idx = rng2.integers(0, len(sp), len(sp))
        df_b = sp.iloc[idx].reset_index(drop=True)
        try:
            boot[i] = _dr2(df_b, "phi_asin ~ logw_c + C(SF)",
                                   "phi_asin ~ logw_c + peak_c + C(SF)")
        except Exception:
            boot[i] = np.nan

    ci_lo, ci_hi = np.nanpercentile(boot, [2.5, 97.5])
    _result(f"Bootstrap 95% CI for ΔR² (linear): [{ci_lo:.4f}, {ci_hi:.4f}]")

    return {
        "delta_r2_cont": obs_cont, "p_perm_cont": p_cont, "sig_cont": sig_cont,
        "delta_r2_cat":  obs_cat,  "p_perm_cat":  p_cat,  "sig_cat":  sig_cat,
        "ci_lo": ci_lo, "ci_hi": ci_hi,
    }


# ---------------------------------------------------------------------------
# Print M5 interaction summary
# ---------------------------------------------------------------------------

def summarise_interaction(fits: dict) -> None:
    """Print M5 interaction terms (body × circadian group).

    Parameters
    ----------
    fits : dict
        Fitted models.
    """
    _header("M5 — Interaction: body size × circadian group")
    f = fits.get("M5_interaction")
    if f is None:
        return
    print(f"  R²_adj = {f.rsquared_adj:.4f}  vs M4 R²_adj = {fits['M4_cat'].rsquared_adj:.4f}")
    print(f"  ΔR² (interaction) = {f.rsquared_adj - fits['M4_cat'].rsquared_adj:+.4f}")
    print()
    # Focus on interaction terms
    interact_terms = [t for t in f.params.index if ":" in str(t) or "niche" in str(t)]
    for t in interact_terms:
        p = f.pvalues[t]
        _info(f"  {t:<50}  β={f.params[t]:.4f}  p={p:.4f}")

    coef_table(fits["M5_interaction"], "M5_interaction")
    _ok("Saved paper2_coefficients_M5_interaction.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Fit all Paper 2 OLS models and test H1a."""
    print("=" * 60)
    print("  D1 — OLS Models H1a  |  Paper 2")
    print("  Response: arcsine-sqrt(Φ_field)  |  N=18 species")
    print("=" * 60)

    sp = load_data()
    fits, formulas = fit_models(sp)
    mc   = model_comparison(fits, formulas)
    print_coef_tables(fits)
    decomp = r2_decomposition(sp, fits)
    perm   = permutation_test(sp, n_perm=2000)
    summarise_interaction(fits)

    # Save permutation results
    perm_df = pd.DataFrame([{
        "test":         "H1a_peak_c_linear",
        "delta_R2":     perm["delta_r2_cont"],
        "p_permutation":perm["p_perm_cont"],
        "significance": perm["sig_cont"],
        "CI95_lo":      perm["ci_lo"],
        "CI95_hi":      perm["ci_hi"],
    }, {
        "test":         "H1a_temp_niche_cat",
        "delta_R2":     perm["delta_r2_cat"],
        "p_permutation":perm["p_perm_cat"],
        "significance": perm["sig_cat"],
        "CI95_lo":      np.nan,
        "CI95_hi":      np.nan,
    }])
    perm_df.to_csv(_OUT_TAB / "paper2_h1a_permutation.csv", index=False)
    _ok("Saved paper2_h1a_permutation.csv")

    print("\n" + "=" * 60)
    print("  D1 COMPLETE")
    print("  Outputs:")
    for f in ["paper2_model_comparison.csv",
              "paper2_coefficients_m3_additive.csv",
              "paper2_coefficients_m4_cat.csv",
              "paper2_r2_decomposition.csv",
              "paper2_h1a_permutation.csv"]:
        print(f"    outputs/tables/{f}")
    print("  Next: D2_weibull.py — Weibull shape H1d")
    print("=" * 60)


if __name__ == "__main__":
    main()
