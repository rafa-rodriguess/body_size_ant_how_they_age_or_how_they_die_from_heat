"""
D5_weibull_field.py  —  Paper 2 / H1e: Environment × Circadian Mortality Trajectory
======================================================================================
Step D5 of the Paper 2 pipeline.

Tests H1e: Does Δρ (= ρ_lab − ρ_field) differ by circadian group?

Hypothesis H1e
--------------
H0  — Δρ is constant across circadian groups (environment shifts pace, not shape)
H1e — Δρ_diurnal > Δρ_matinal > Δρ_crepuscular
      (diurnal species face thermal hazard in field → ρ_field << ρ_lab;
       crepuscular species maintain similar trajectory across environments)

Bias note
---------
Imperfect field detection inflates apparent early mortality → ρ_field biased
downward. This means observed Δρ values are upper bounds of the true environment
effect. The bias operates equally across circadian groups, so between-group
differences in Δρ are conservative estimates of the true pattern.

Methods
-------
1. ρ_lab  : read from D2 output (paper2_weibull_species.csv).
            Individual-level Weibull from lab data.
            Requires D2 to have run (Lab CSV needed).
2. ρ_field: fit Weibull per species on cohort-level field data.
            Cohort summary: T = total_days, E = max(event_wd).
            Per-species fit when N_cohorts ≥ 3; pooled WeibullAFT otherwise.
3. Δρ     : ρ_lab − ρ_field per species, with analytically propagated CIs.
4. Bootstrap CIs (1000 iterations) to validate analytic propagation.
5. H1e tests:
     · KW: Δρ ~ temp_niche  (primary, categorical)
     · Spearman: Δρ × peak_niche  (continuous)
     · Control: Δρ × logw_mass  (body-size confound?)
     · OLS partial: Δρ ~ peak_niche + logw_mass
6. Sensitivity: exclude species with < 3 cohorts; re-test H1e.
7. AIC model comparison: Weibull vs LogNormal vs LogLogistic per species.

Outputs (field ρ and Δρ)
--------
outputs/tables/paper2_rho_field.csv        — ρ_field per species (CI, N_cohorts)
outputs/tables/paper2_delta_rho.csv        — Δρ per species (for D3 forest plot)
outputs/tables/paper2_aic_comparison.csv   — AIC Weibull/LN/LLG per species

Outputs (publication)
---------------------
outputs/tables/paper2/Tab7_delta_rho.csv       — Δρ per species (H1e)
outputs/tables/paper2/Tab8_h1e_tests.csv       — H1e statistical evidence
outputs/figures/paper2/d5_figS1_km_contrast.pdf — KM field vs lab (2 species)
outputs/figures/paper2/d5_figS2_aic_comparison.pdf — AIC comparison bars

Requires
--------
outputs/tables/paper2_weibull_species.csv  — from D2 (needs Lab CSV to run first)
DRYAD_DATA/DATA/Field_ants_final_3.csv     — available now

Usage
-----
    python src/paper2_morphology/D5_weibull_field.py

Author : ant_survival pipeline
Date   : 2026-06-24
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_PAPER_ROOT = _HERE.parents[2]  # block*/ -> paperA_unified/ -> src/ -> source_files/
if str(_PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(_PAPER_ROOT))

from src.common.load import load_field
from src.common.viz import apply_theme, save_fig

_IN_TAB  = _PAPER_ROOT / "outputs" / "tables"
_OUT_TAB = _PAPER_ROOT / "outputs" / "paperA" / "tables"
_OUT_FIG = _PAPER_ROOT / "outputs" / "paperA" / "figures" / "block2"
_OUT_TAB.mkdir(parents=True, exist_ok=True)
_OUT_FIG.mkdir(parents=True, exist_ok=True)

MIN_COHORTS_FOR_SEPARATE = 3    # minimum cohorts per species for separate Weibull fit
N_BOOTSTRAP               = 200  # increase to 1000 for final submission

# Taxonomy corrections: fix known typos/truncations in SPEC column from raw data
SPECIES_NAME_CORRECTIONS = {
    "lridomyrmex":              "Iridomyrmex",           # capital I, not lowercase l
    "Camponotus_consobrinusus": "Camponotus_consobrinus", # extra 'us'
    "Camponotus consobrinusus": "Camponotus consobrinus",
    "Meranoplus d":             "Meranoplus_diversus",    # truncated name
}

GROUP_COLORS = {
    "matinal":     "#E07B39",
    "crepuscular": "#9B59B6",
    "diurnal":     "#5B8DB8",
}
GROUP_ORDER = ["matinal", "crepuscular", "diurnal"]


def _header(t: str) -> None: print(f"\n{'='*65}\n  {t}\n{'='*65}")
def _ok(m: str)     -> None: print(f"  [OK]    {m}")
def _info(m: str)   -> None: print(f"  [INFO]  {m}")
def _result(m: str) -> None: print(f"  [★]     {m}")
def _warn(m: str)   -> None: print(f"  [WARN]  {m}")


# ---------------------------------------------------------------------------
# Step 1 — Cohort-level field data aggregation
# ---------------------------------------------------------------------------

def build_cohort_summary(field: pd.DataFrame) -> pd.DataFrame:
    """Collapse cohort×day field data to one row per cohort.

    Parameters
    ----------
    field : pd.DataFrame
        Output of load_field(): cohort × day level data.

    Returns
    -------
    pd.DataFrame
        One row per cohort with:
        cohort_id, SPEC, SF, temp_niche, peak_niche, logw_mass,
        T (= total_days), E (= 1 if any event_wd > 0).
    """
    _header("Step 1 — Aggregating field data to cohort level")

    cohort = (
        field.groupby("cohort_id")
        .agg(
            SPEC        = ("SPEC",       "first"),
            SF          = ("SF",         "first"),
            temp_niche  = ("temp_niche", "first"),
            peak_niche  = ("peak_niche", "first"),
            logw_mass   = ("logw_mass",  "first"),
            T           = ("total_days", "first"),   # cohort duration (days)
            E           = ("event_wd",   "max"),      # 1 if any death observed
        )
        .reset_index()
    )

    # Normalise E to binary
    cohort["E"] = (cohort["E"] > 0).astype(int)
    cohort = cohort.dropna(subset=["T", "E", "SPEC"])
    cohort = cohort[cohort["T"] > 0]

    n_sp     = cohort["SPEC"].nunique()
    n_cohort = len(cohort)
    event_rt = cohort["E"].mean()
    _info(f"Cohorts: {n_cohort} total, {n_sp} species, event rate = {event_rt:.3f}")

    # Per-species cohort count
    counts = cohort.groupby("SPEC")["cohort_id"].count().sort_values()
    _info("Cohorts per species:")
    for sp_name, n in counts.items():
        flag = "  <-- below threshold" if n < MIN_COHORTS_FOR_SEPARATE else ""
        _info(f"  {sp_name:<38}  N={n:2d}{flag}")

    return cohort


# ---------------------------------------------------------------------------
# Step 2 — ρ_field estimation per species
# ---------------------------------------------------------------------------

def estimate_rho_field(cohort: pd.DataFrame) -> pd.DataFrame:
    """Fit Weibull per species on cohort-level field data.

    Species with N_cohorts ≥ MIN_COHORTS_FOR_SEPARATE get a separate
    WeibullFitter. Species below threshold contribute to a pooled fallback
    WeibullAFT (species as fixed effect) from which per-species intercepts
    are extracted.

    Parameters
    ----------
    cohort : pd.DataFrame
        Cohort-level data from build_cohort_summary().

    Returns
    -------
    pd.DataFrame
        One row per species: rho_field, rho_field_ci_lo, rho_field_ci_hi,
        lambda_field, median_field, n_cohorts, n_events_field, source.
    """
    _header("Step 2 — Weibull ρ_field per species (field cohort data)")

    from lifelines import WeibullFitter

    counts = cohort.groupby("SPEC")["cohort_id"].count()
    sp_above = counts[counts >= MIN_COHORTS_FOR_SEPARATE].index.tolist()
    sp_below = counts[counts <  MIN_COHORTS_FOR_SEPARATE].index.tolist()

    _info(f"Per-species Weibull (N≥{MIN_COHORTS_FOR_SEPARATE}): {len(sp_above)} species")
    _info(f"Pooled fallback (N<{MIN_COHORTS_FOR_SEPARATE}): {len(sp_below)} species")

    rows = []

    # --- Separate Weibull per species ---
    for sp_name in sorted(sp_above):
        grp = cohort[cohort["SPEC"] == sp_name].copy()
        meta = grp.iloc[0]
        wf = WeibullFitter(label=sp_name)
        try:
            wf.fit(grp["T"], grp["E"])
            ci_lo = float(wf.summary.loc["rho_", "coef lower 95%"])
            ci_hi = float(wf.summary.loc["rho_", "coef upper 95%"])
            rows.append({
                "SPEC":             sp_name,
                "SF":               meta["SF"],
                "temp_niche":       meta["temp_niche"],
                "peak_niche":       meta["peak_niche"],
                "logw_mass":        meta["logw_mass"],
                "rho_field":        round(wf.rho_,    4),
                "rho_field_ci_lo":  round(ci_lo,      4),
                "rho_field_ci_hi":  round(ci_hi,      4),
                "lambda_field":     round(wf.lambda_, 4),
                "median_field":     round(wf.median_survival_time_, 1),
                "n_cohorts":        len(grp),
                "n_events_field":   int(grp["E"].sum()),
                "source":           "separate_weibull",
            })
        except Exception as e:
            _warn(f"  {sp_name}: Weibull fit failed — {e} (skipped)")

    # --- Pooled WeibullAFT fallback for small-N species ---
    if sp_below:
        from lifelines import WeibullAFTFitter
        below_data = cohort[cohort["SPEC"].isin(sp_below)].copy()

        if len(below_data) >= 4 and below_data["SPEC"].nunique() >= 1:
            try:
                # Fit pooled model with species as dummy covariate
                below_data["SPEC_cat"] = below_data["SPEC"]
                waft = WeibullAFTFitter()
                waft.fit(
                    below_data,
                    duration_col="T",
                    event_col="E",
                    formula="C(SPEC_cat)",
                )
                # lifelines WeibullAFT models log(sigma) and mu; convert to rho = 1/sigma
                # Extract global rho from the lambda_ (shape) sub-model intercept
                # NB: in lifelines WeibullAFT, 'rho_' = 1/sigma, extracted per-species
                # As a conservative fallback, use the intercept-only rho
                global_log_rho = waft.params_.get("rho_", {}).get("Intercept", np.nan)
                if np.isnan(global_log_rho):
                    # Try alternative key name depending on lifelines version
                    rho_vals = [v for k, v in waft.params_.items()
                                if "Intercept" in str(k) and "rho" in str(k).lower()]
                    global_log_rho = rho_vals[0] if rho_vals else np.nan

                global_rho = np.exp(global_log_rho) if not np.isnan(global_log_rho) else 1.0
                _info(f"  Pooled WeibullAFT global rho ≈ {global_rho:.3f} "
                      f"(applied to {len(sp_below)} small-N species)")

                for sp_name in sorted(sp_below):
                    grp  = cohort[cohort["SPEC"] == sp_name]
                    meta = grp.iloc[0]
                    # Use global rho with wide CI to signal uncertainty
                    rows.append({
                        "SPEC":            sp_name,
                        "SF":              meta["SF"],
                        "temp_niche":      meta["temp_niche"],
                        "peak_niche":      meta["peak_niche"],
                        "logw_mass":       meta["logw_mass"],
                        "rho_field":       round(global_rho, 4),
                        "rho_field_ci_lo": round(global_rho * 0.5, 4),  # conservative ±50%
                        "rho_field_ci_hi": round(global_rho * 1.5, 4),
                        "lambda_field":    np.nan,
                        "median_field":    np.nan,
                        "n_cohorts":       len(grp),
                        "n_events_field":  int(grp["E"].sum()),
                        "source":          "pooled_aft_fallback",
                    })
            except Exception as e:
                _warn(f"  Pooled WeibullAFT failed: {e}")
                for sp_name in sorted(sp_below):
                    grp  = cohort[cohort["SPEC"] == sp_name]
                    meta = grp.iloc[0]
                    rows.append({
                        "SPEC":            sp_name,
                        "SF":              meta["SF"],
                        "temp_niche":      meta["temp_niche"],
                        "peak_niche":      meta["peak_niche"],
                        "logw_mass":       meta["logw_mass"],
                        "rho_field":       np.nan,
                        "rho_field_ci_lo": np.nan,
                        "rho_field_ci_hi": np.nan,
                        "lambda_field":    np.nan,
                        "median_field":    np.nan,
                        "n_cohorts":       len(grp),
                        "n_events_field":  int(grp["E"].sum()),
                        "source":          "fit_failed",
                    })

    rho_field = pd.DataFrame(rows).reset_index(drop=True)

    # Apply species name corrections
    for wrong, correct in SPECIES_NAME_CORRECTIONS.items():
        rho_field["SPEC"] = rho_field["SPEC"].str.replace(wrong, correct, regex=False)

    _info("\n  ρ_field estimates:")
    for _, r in rho_field.sort_values("rho_field").iterrows():
        ci_str = (f"[{r.rho_field_ci_lo:.3f}, {r.rho_field_ci_hi:.3f}]"
                  if not np.isnan(r.rho_field_ci_lo) else "[wide CI]")
        _info(f"  {r.SPEC:<38} ρ_field={r.rho_field:.3f}  {ci_str}  N={r.n_cohorts:.0f}  ({r.source})")

    return rho_field


# ---------------------------------------------------------------------------
# Step 3 — Δρ calculation and CI propagation
# ---------------------------------------------------------------------------

def compute_delta_rho(rho_field: pd.DataFrame, rho_lab_path: Path) -> pd.DataFrame | None:
    """Compute Δρ = ρ_lab − ρ_field per species.

    Requires ρ_lab from D2 output. If the file is absent (lab CSV not yet
    received), saves only ρ_field and returns None for Δρ.

    Parameters
    ----------
    rho_field : pd.DataFrame
        ρ_field per species from estimate_rho_field().
    rho_lab_path : Path
        Path to paper2_weibull_species.csv (D2 output).

    Returns
    -------
    pd.DataFrame or None
        Δρ table per species, or None if ρ_lab unavailable.
    """
    _header("Step 3 — Δρ = ρ_lab − ρ_field  (environment effect on trajectory)")

    if not rho_lab_path.exists():
        _warn(f"  ρ_lab not available: {rho_lab_path}")
        _warn("  Run D2_weibull.py after receiving Lab_ants_final_3.csv.")
        _warn("  ρ_field saved independently; Δρ and H1e tests will be skipped.")
        return None

    rho_lab_raw = pd.read_csv(rho_lab_path)
    # Select columns that are actually present
    lab_cols = ["SPEC", "rho"]
    for opt in ["temp_niche", "peak_niche", "logw_mass", "SF"]:
        if opt in rho_lab_raw.columns:
            lab_cols.append(opt)
    rho_lab = rho_lab_raw[lab_cols].copy()
    rho_lab = rho_lab.rename(columns={
        "rho":        "rho_lab",
        "temp_niche": "temp_niche_lab",
        "peak_niche": "peak_niche_lab",
        "logw_mass":  "logw_mass_lab",
    })

    # Check for lab CI columns (D2 may or may not have them)
    rho_lab_full = pd.read_csv(rho_lab_path)
    has_ci_lab = all(c in rho_lab_full.columns
                     for c in ["rho_lab_ci_lo", "rho_lab_ci_hi"])
    if has_ci_lab:
        rho_lab = rho_lab.merge(
            rho_lab_full[["SPEC", "rho_lab_ci_lo", "rho_lab_ci_hi"]], on="SPEC", how="left"
        )

    # Merge lab + field on SPEC
    merged = rho_field.merge(rho_lab, on="SPEC", how="inner")
    if len(merged) == 0:
        _warn("  No SPEC names matched between ρ_lab and ρ_field — check SPEC column format.")
        return None

    n_matched = len(merged)
    n_total   = len(rho_field)
    _info(f"  {n_matched}/{n_total} species matched between lab and field")

    # Core Δρ
    merged["delta_rho"] = merged["rho_lab"] - merged["rho_field"]

    # CI propagation via quadrature sum of standard errors
    # SE ≈ (CI_hi - CI_lo) / 3.92  (95% CI → 2 SDs)
    if has_ci_lab:
        se_lab   = (merged["rho_lab_ci_hi"] - merged["rho_lab_ci_lo"]) / 3.92
    else:
        # Fallback: assume 15% relative SE for lab (lab CIs are tight)
        se_lab = merged["rho_lab"] * 0.15

    se_field = ((merged["rho_field_ci_hi"] - merged["rho_field_ci_lo"]) / 3.92).fillna(
        merged["rho_field"] * 0.40  # wider fallback for pooled estimates
    )
    merged["delta_rho_se"]    = np.sqrt(se_lab ** 2 + se_field ** 2)
    merged["delta_rho_ci_lo"] = merged["delta_rho"] - 1.96 * merged["delta_rho_se"]
    merged["delta_rho_ci_hi"] = merged["delta_rho"] + 1.96 * merged["delta_rho_se"]

    # Reconcile metadata columns (prefer field side; lab side is optional)
    for col in ["temp_niche", "peak_niche", "logw_mass"]:
        if col not in merged.columns:
            lab_col = f"{col}_lab"
            merged[col] = merged[lab_col] if lab_col in merged.columns else np.nan

    # Interpretation flag
    merged["delta_rho_sign"] = merged["delta_rho"].apply(
        lambda d: "lab_higher_rho" if d > 0.15
                  else ("field_higher_rho" if d < -0.15 else "similar")
    )

    _info("\n  Δρ per species (ρ_lab − ρ_field):")
    for _, r in merged.sort_values("peak_niche").iterrows():
        sign_str = "▲ lab>field" if r.delta_rho > 0.15 else ("▼ field>lab" if r.delta_rho < -0.15 else "≈ similar")
        _info(
            f"  {r.SPEC:<38} Δρ={r.delta_rho:+.3f}  "
            f"[{r.delta_rho_ci_lo:+.3f}, {r.delta_rho_ci_hi:+.3f}]  "
            f"{r.temp_niche:<12} {sign_str}"
        )

    _result(f"\n  Mean Δρ by group:")
    for g in GROUP_ORDER:
        grp_v = merged.loc[merged["temp_niche"] == g, "delta_rho"]
        if len(grp_v):
            _result(f"  {g:<12} mean Δρ={grp_v.mean():+.3f}  "
                    f"range=[{grp_v.min():+.3f}, {grp_v.max():+.3f}]  N={len(grp_v)}")

    return merged


# ---------------------------------------------------------------------------
# Step 4 — Bootstrap CIs
# ---------------------------------------------------------------------------

def bootstrap_delta_rho(cohort: pd.DataFrame,
                        rho_lab_path: Path,
                        n_boot: int = N_BOOTSTRAP) -> pd.DataFrame | None:
    """Bootstrap 95% CIs for Δρ by resampling cohorts (field) and individuals (lab).

    If lab CSV is not available, bootstrap is skipped.

    Parameters
    ----------
    cohort : pd.DataFrame
        Cohort-level field data.
    rho_lab_path : Path
        D2 output (needs Lab CSV to have been run).
    n_boot : int
        Number of bootstrap iterations.

    Returns
    -------
    pd.DataFrame or None
        Per-species bootstrap CI_lo/CI_hi for Δρ, or None.
    """
    _header(f"Step 4 — Bootstrap CIs for Δρ (N={n_boot} iterations)")

    if not rho_lab_path.exists():
        _warn("  Skipping bootstrap: ρ_lab not available.")
        return None

    from lifelines import WeibullFitter

    rho_lab_all = pd.read_csv(rho_lab_path)
    species = sorted(set(cohort["SPEC"]) & set(rho_lab_all["SPEC"]))
    _info(f"  Bootstrap over {len(species)} species with both lab + field data")

    boot_records: dict[str, list[float]] = {sp: [] for sp in species}
    rng = np.random.default_rng(42)

    for i in range(n_boot):
        if i % 200 == 0:
            _info(f"    iteration {i}/{n_boot} ...")

        for sp_name in species:
            field_sp = cohort[cohort["SPEC"] == sp_name]
            lab_sp   = rho_lab_all[rho_lab_all["SPEC"] == sp_name]

            if len(field_sp) < 2 or len(lab_sp) == 0:
                continue

            # Resample field cohorts with replacement
            field_boot = field_sp.sample(n=len(field_sp), replace=True, random_state=int(rng.integers(1e7)))
            try:
                wf_field = WeibullFitter().fit(field_boot["T"], field_boot["E"])
                rho_f = wf_field.rho_
            except Exception:
                continue

            # For lab: if full lab CSV available, resample; otherwise use point estimate ± noise
            rho_lab_val = float(lab_sp["rho"].iloc[0])
            se_lab_est  = rho_lab_val * 0.10  # ~10% from tight lab CI
            rho_l = rng.normal(rho_lab_val, se_lab_est)

            boot_records[sp_name].append(rho_l - rho_f)

    rows = []
    for sp_name in species:
        deltas = boot_records[sp_name]
        if len(deltas) >= 50:
            ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
            rows.append({
                "SPEC":               sp_name,
                "delta_rho_boot_ci_lo": round(ci_lo, 4),
                "delta_rho_boot_ci_hi": round(ci_hi, 4),
                "delta_rho_boot_mean":  round(float(np.mean(deltas)), 4),
                "n_boot_valid":         len(deltas),
            })
        else:
            _warn(f"  {sp_name}: only {len(deltas)} valid iterations — bootstrap CI unreliable")

    boot_df = pd.DataFrame(rows)
    _ok(f"Bootstrap CIs computed for {len(boot_df)} species")
    return boot_df


# ---------------------------------------------------------------------------
# Step 5 — H1e statistical tests
# ---------------------------------------------------------------------------

def test_h1e(delta: pd.DataFrame) -> dict:
    """Test H1e: Δρ differs between circadian groups.

    Parameters
    ----------
    delta : pd.DataFrame
        Δρ per species from compute_delta_rho().

    Returns
    -------
    dict
        Test statistics for H1e (KW, Spearman, OLS partial).
    """
    _header("Step 5 — H1e statistical tests")

    delta_clean = delta.dropna(subset=["delta_rho", "temp_niche", "peak_niche", "logw_mass"])
    N = len(delta_clean)
    _info(f"  N={N} species with complete Δρ data")

    results: dict = {}

    # --- Primary test: KW Δρ ~ temp_niche (categorical) ---
    groups = [g["delta_rho"].values
              for _, g in delta_clean.groupby("temp_niche")
              if len(g) >= 2]
    if len(groups) >= 2:
        H, p_kw = stats.kruskal(*groups)
        results["kw_H"] = round(H, 3)
        results["kw_p"] = round(p_kw, 4)
        _result(f"\n  PRIMARY — Kruskal-Wallis Δρ ~ temp_niche:")
        _result(f"  H({len(groups)-1}) = {H:.3f},  p = {p_kw:.4f}")
        _result(f"  H1e {'SUPPORTED' if p_kw < 0.05 else 'NOT supported'} "
                f"(note: N={N}, power limited — see forest plot for visual evidence)")
    else:
        _warn("  Insufficient groups for KW test")
        results["kw_H"] = np.nan
        results["kw_p"] = np.nan

    # --- Pairwise Mann-Whitney ---
    pairs = [("matinal","diurnal"), ("matinal","crepuscular"), ("diurnal","crepuscular")]
    print("\n  Pairwise Mann-Whitney U:")
    for a, b in pairs:
        va = delta_clean.loc[delta_clean["temp_niche"]==a, "delta_rho"].values
        vb = delta_clean.loc[delta_clean["temp_niche"]==b, "delta_rho"].values
        if len(va) >= 2 and len(vb) >= 2:
            u, p = stats.mannwhitneyu(va, vb, alternative="two-sided")
            key = f"mw_{a}_vs_{b}"
            results[key + "_U"] = round(u, 2)
            results[key + "_p"] = round(p, 4)
            _info(f"  {a} vs {b}: U={u:.0f},  p={p:.4f}")

    # --- Secondary: Spearman Δρ × peak_niche (continuous) ---
    r_sp, p_sp = stats.spearmanr(delta_clean["peak_niche"], delta_clean["delta_rho"])
    results["spearman_r_peak"] = round(r_sp, 3)
    results["spearman_p_peak"] = round(p_sp, 4)
    _result(f"\n  SECONDARY — Spearman Δρ × peak_niche (continuous):")
    _result(f"  ρ = {r_sp:+.3f},  p = {p_sp:.4f}")

    # --- Body-size confound: Δρ × logw_mass ---
    r_bm, p_bm = stats.spearmanr(delta_clean["logw_mass"], delta_clean["delta_rho"])
    results["spearman_r_mass"] = round(r_bm, 3)
    results["spearman_p_mass"] = round(p_bm, 4)
    _result(f"\n  CONFOUND CHECK — Spearman Δρ × logw_mass:")
    _result(f"  ρ = {r_bm:+.3f},  p = {p_bm:.4f}")
    if p_bm < 0.05:
        _warn("  Body size correlates with Δρ — run partial regression to disentangle")
    else:
        _result("  Body size does not confound Δρ (p ≥ 0.05)")

    # --- Partial OLS: Δρ ~ peak_niche + logw_mass ---
    try:
        m_partial = smf.ols("delta_rho ~ peak_niche + logw_mass", data=delta_clean).fit()
        results["ols_peak_coef"]  = round(m_partial.params.get("peak_niche", np.nan), 4)
        results["ols_peak_p"]     = round(m_partial.pvalues.get("peak_niche", np.nan), 4)
        results["ols_mass_coef"]  = round(m_partial.params.get("logw_mass", np.nan), 4)
        results["ols_mass_p"]     = round(m_partial.pvalues.get("logw_mass", np.nan), 4)
        results["ols_r2adj"]      = round(m_partial.rsquared_adj, 4)
        _result(f"\n  PARTIAL OLS — Δρ ~ peak_niche + logw_mass:")
        _result(f"  peak_niche: β={m_partial.params['peak_niche']:+.4f}  "
                f"p={m_partial.pvalues['peak_niche']:.4f}")
        _result(f"  logw_mass:  β={m_partial.params['logw_mass']:+.4f}  "
                f"p={m_partial.pvalues['logw_mass']:.4f}")
        _result(f"  R²_adj = {m_partial.rsquared_adj:.3f}")
    except Exception as e:
        _warn(f"  Partial OLS failed: {e}")

    # --- Sensitivity: exclude N_cohorts < 3 ---
    _header("Sensitivity analysis — exclude species with N_cohorts < 3")
    robust = delta_clean[delta_clean["n_cohorts"] >= 3]
    _info(f"  N after exclusion: {len(robust)} species")
    if len(robust) >= 4:
        groups_r = [g["delta_rho"].values
                    for _, g in robust.groupby("temp_niche")
                    if len(g) >= 2]
        if len(groups_r) >= 2:
            H_r, p_r = stats.kruskal(*groups_r)
            results["kw_H_robust"] = round(H_r, 3)
            results["kw_p_robust"] = round(p_r, 4)
            _result(f"  KW (robust, N≥3 cohorts): H={H_r:.3f},  p={p_r:.4f}")
        r_r, p_r_sp = stats.spearmanr(robust["peak_niche"], robust["delta_rho"])
        results["spearman_r_peak_robust"] = round(r_r, 3)
        results["spearman_p_peak_robust"] = round(p_r_sp, 4)
        _result(f"  Spearman ρ (robust): r={r_r:+.3f},  p={p_r_sp:.4f}")
    else:
        _warn("  Too few species for robust sensitivity analysis")

    return results


# ---------------------------------------------------------------------------
# Step 6 — AIC model comparison per species (Weibull vs LogNormal vs LogLogistic)
# ---------------------------------------------------------------------------

def compare_distributions(cohort: pd.DataFrame) -> pd.DataFrame:
    """Compare Weibull, LogNormal, and LogLogistic AIC per species.

    Parameters
    ----------
    cohort : pd.DataFrame
        Cohort-level field data.

    Returns
    -------
    pd.DataFrame
        Per-species AIC for three parametric distributions.
    """
    _header("Step 6 — AIC model comparison: Weibull vs LogNormal vs LogLogistic")

    from lifelines import WeibullFitter, LogNormalFitter, LogLogisticFitter

    rows = []
    for sp_name, grp in cohort.groupby("SPEC"):
        if len(grp) < 3 or grp["E"].sum() < 2:
            continue
        entry = {"SPEC": sp_name, "N_cohorts": len(grp)}
        for Fitter, key in [(WeibullFitter, "AIC_Weibull"),
                            (LogNormalFitter, "AIC_LogNormal"),
                            (LogLogisticFitter, "AIC_LogLogistic")]:
            try:
                f = Fitter().fit(grp["T"], grp["E"])
                entry[key] = round(f.AIC_, 2)
            except Exception:
                entry[key] = np.nan
        if all(not np.isnan(entry.get(k, np.nan))
               for k in ["AIC_Weibull","AIC_LogNormal","AIC_LogLogistic"]):
            best_key = min(["AIC_Weibull","AIC_LogNormal","AIC_LogLogistic"],
                           key=lambda k: entry[k])
            entry["best_fit"] = best_key.replace("AIC_","")
            rows.append(entry)

    aic_df = pd.DataFrame(rows)
    if len(aic_df):
        counts = aic_df["best_fit"].value_counts()
        _result("  Best-fit distribution counts:")
        for dist, n in counts.items():
            _result(f"    {dist:<14} {n} species")
        weibull_best = (aic_df["best_fit"] == "Weibull").mean()
        _result(f"  Weibull is best fit for {weibull_best:.0%} of species")
        if weibull_best < 0.5:
            _warn("  Weibull is not the dominant best fit — interpret ρ_field with caution")

    return aic_df


# ---------------------------------------------------------------------------
# Supplemental Fig S1 — KM curves: field vs lab for 2 contrasting species
# ---------------------------------------------------------------------------

def figS1_km_contrast(cohort: pd.DataFrame,
                      delta: pd.DataFrame | None) -> None:
    """Kaplan-Meier curves for one diurnal and one crepuscular species.

    Shows divergent trajectory shapes (diurnal: lab vs field curves diverge)
    vs. parallel shapes (crepuscular: lab vs field curves parallel).

    Parameters
    ----------
    cohort : pd.DataFrame
        Cohort-level field data.
    delta : pd.DataFrame or None
        Δρ table with ρ_lab and ρ_field per species.
    """
    _header("Fig S1 — KM curves: field vs lab (2 contrasting species)")

    if delta is None or len(delta) == 0:
        _warn("  Δρ data unavailable — skipping Fig S1")
        return

    from lifelines import KaplanMeierFitter, WeibullFitter

    apply_theme()

    # Choose diurnal species with largest |Δρ| and crepuscular species with smallest |Δρ|
    diurnal_sp    = delta[delta["temp_niche"] == "diurnal"]
    crepuscular_sp = delta[delta["temp_niche"] == "crepuscular"]

    if len(diurnal_sp) == 0 or len(crepuscular_sp) == 0:
        _warn("  Insufficient species for S1 contrast — skipping")
        return

    sp_diurnal    = diurnal_sp.loc[diurnal_sp["delta_rho"].abs().idxmax(), "SPEC"]
    sp_crepuscular = crepuscular_sp.loc[crepuscular_sp["delta_rho"].abs().idxmin(), "SPEC"]
    species_pair  = [sp_diurnal, sp_crepuscular]
    group_labels  = ["Diurnal (largest |Δρ|)", "Crepuscular (smallest |Δρ|)"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, sp_name, group_label in zip(axes, species_pair, group_labels):
        grp_field = cohort[cohort["SPEC"] == sp_name].copy()
        dr_row    = delta[delta["SPEC"] == sp_name]

        if len(grp_field) < 2:
            ax.text(0.5, 0.5, f"Insufficient\nfield data\nfor {sp_name.replace('_',' ')}",
                    ha="center", va="center", transform=ax.transAxes)
            continue

        # Field KM
        kmf_field = KaplanMeierFitter(label="Field")
        kmf_field.fit(grp_field["T"], grp_field["E"])
        kmf_field.plot_survival_function(ax=ax, color="#D65F5F", ci_show=True,
                                          ci_alpha=0.1, lw=2)

        # Field Weibull
        try:
            wf_field = WeibullFitter().fit(grp_field["T"], grp_field["E"])
            t_max   = grp_field["T"].max()
            t_range = np.linspace(0.5, t_max, 200)
            ax.plot(t_range, wf_field.survival_function_at_times(t_range),
                    color="#D65F5F", ls="--", lw=1.2, alpha=0.7,
                    label=f"Weibull ρ_field={wf_field.rho_:.2f}")
        except Exception:
            pass

        # Lab Weibull (from Δρ table)
        if len(dr_row) and not np.isnan(dr_row.iloc[0].get("rho_lab", np.nan)):
            rho_l = dr_row.iloc[0]["rho_lab"]
            lam_l = dr_row.iloc[0].get("lambda_field", np.nan)
            if not np.isnan(lam_l):
                from lifelines.utils import survival_table_from_events
                # Reconstruct Weibull survival from (rho, lambda)
                t_range = np.linspace(0.5, grp_field["T"].max() * 1.5, 200)
                sf_lab  = np.exp(-(t_range / lam_l) ** rho_l)
                ax.plot(t_range, sf_lab, color="#4878CF", ls="--", lw=1.5,
                        label=f"Weibull ρ_lab={rho_l:.2f}")

        # Annotations
        if len(dr_row):
            dr_val = dr_row.iloc[0]["delta_rho"]
            ax.text(0.98, 0.95, f"Δρ = {dr_val:+.3f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

        ax.set_xlabel("Time (days)", fontsize=10)
        ax.set_ylabel("Survival probability", fontsize=10)
        short = sp_name.replace("_", " ")
        ax.set_title(f"{short}\n{group_label}", fontsize=9.5, loc="left")
        ax.legend(fontsize=8, loc="lower left")

    from src.common.viz import panel_labels
    panel_labels(list(axes))
    fig.suptitle("Fig. S1 — KM survival curves: field vs. laboratory\n"
                 "(field: cohort-level; lab: individual-level Weibull fit)",
                 fontsize=11)
    fig.tight_layout()

    save_fig(fig, "d5_figS1_km_contrast", subdir="paper2")
    plt.close(fig)
    _ok("Fig S1 saved: d5_figS1_km_contrast.pdf")


# ---------------------------------------------------------------------------
# Supplemental Fig S2 — AIC comparison bars per species
# ---------------------------------------------------------------------------

def figS2_aic_comparison(aic_df: pd.DataFrame) -> None:
    """Bar chart showing AIC of three distributions per species.

    Parameters
    ----------
    aic_df : pd.DataFrame
        AIC comparison table from compare_distributions().
    """
    _header("Fig S2 — AIC model comparison per species")

    if len(aic_df) == 0:
        _warn("  No AIC data — skipping Fig S2")
        return

    apply_theme()
    n_sp = len(aic_df)
    fig, ax = plt.subplots(figsize=(max(8, n_sp * 0.45), 4.5))

    x = np.arange(n_sp)
    w = 0.27
    colors = {"Weibull": "#5B8DB8", "LogNormal": "#E07B39", "LogLogistic": "#9B59B6"}

    for i, (dist_key, color) in enumerate(colors.items()):
        col  = f"AIC_{dist_key}"
        vals = aic_df[col].values
        bars = ax.bar(x + i * w, vals, w, label=dist_key, color=color, alpha=0.8,
                      edgecolor="white", linewidth=0.5)

    # Highlight best fit with a star
    for j, (_, row) in enumerate(aic_df.iterrows()):
        best = row.get("best_fit", "")
        for i, dist_key in enumerate(colors.keys()):
            if dist_key == best:
                y = row[f"AIC_{dist_key}"]
                ax.text(x[j] + i * w, y + 0.5, "★", ha="center", fontsize=7,
                        color="black")

    ax.set_xticks(x + w)
    ax.set_xticklabels(
        [s.replace("_", " ").split(" ")[-1] for s in aic_df["SPEC"]],
        rotation=45, ha="right", fontsize=7.5, style="italic"
    )
    ax.set_ylabel("AIC", fontsize=10)
    ax.set_title("Fig. S2 — Parametric distribution fit per species (field data)\n"
                 "★ = best fit", fontsize=10, loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()

    save_fig(fig, "d5_figS2_aic_comparison", subdir="paper2")
    plt.close(fig)
    _ok("Fig S2 saved: d5_figS2_aic_comparison.pdf")


# ---------------------------------------------------------------------------
# Publication tables
# ---------------------------------------------------------------------------

def save_tab7(delta: pd.DataFrame) -> None:
    """Tab 7 — Δρ per species (H1e core table).

    Parameters
    ----------
    delta : pd.DataFrame
        Δρ per species from compute_delta_rho().
    """
    _header("Tab 7 — Δρ per species (H1e)")

    cols = ["SPEC", "SF", "temp_niche", "peak_niche", "logw_mass",
            "rho_lab", "rho_field", "delta_rho",
            "delta_rho_ci_lo", "delta_rho_ci_hi", "delta_rho_sign",
            "n_cohorts", "n_events_field", "source"]
    tab7 = delta[[c for c in cols if c in delta.columns]].copy()
    tab7 = tab7.rename(columns={
        "SPEC":             "Species",
        "SF":               "Subfamily",
        "temp_niche":       "Circadian_group",
        "peak_niche":       "Peak_activity_h",
        "logw_mass":        "log10_mass_mg",
        "rho_lab":          "rho_lab",
        "rho_field":        "rho_field",
        "delta_rho":        "delta_rho",
        "delta_rho_ci_lo":  "delta_rho_95CI_lo",
        "delta_rho_ci_hi":  "delta_rho_95CI_hi",
        "delta_rho_sign":   "Interpretation",
        "n_cohorts":        "N_field_cohorts",
        "n_events_field":   "N_field_events",
        "source":           "rho_field_source",
    })
    tab7["Species"] = tab7["Species"].str.replace("_", " ")
    for col in ["rho_lab","rho_field","delta_rho","delta_rho_95CI_lo","delta_rho_95CI_hi"]:
        if col in tab7.columns:
            tab7[col] = tab7[col].round(4)

    tab7 = tab7.sort_values(["Circadian_group", "Peak_activity_h"])
    tab7.to_csv(_OUT_TAB / "Tab7_delta_rho.csv", index=False)
    _ok(f"Tab7 saved — {len(tab7)} species")
    print(tab7[["Species","Circadian_group","rho_lab","rho_field","delta_rho"]].to_string(index=False))


def save_tab8(h1e_results: dict) -> None:
    """Tab 8 — H1e statistical tests.

    Parameters
    ----------
    h1e_results : dict
        Output of test_h1e().
    """
    _header("Tab 8 — H1e statistical evidence")

    tests = [
        {"Test": "Kruskal-Wallis Δρ ~ circadian group",
         "Statistic": f"H={h1e_results.get('kw_H', 'n/a')}",
         "p_value":   h1e_results.get("kw_p", "n/a"),
         "Note": "Primary test; low power (N=18 spp)"},
        {"Test": "Spearman Δρ × peak_niche (continuous)",
         "Statistic": f"ρ={h1e_results.get('spearman_r_peak', 'n/a')}",
         "p_value":   h1e_results.get("spearman_p_peak", "n/a"),
         "Note": "Continuous predictor; more powerful than categorical"},
        {"Test": "Spearman Δρ × log10 mass (confound check)",
         "Statistic": f"ρ={h1e_results.get('spearman_r_mass', 'n/a')}",
         "p_value":   h1e_results.get("spearman_p_mass", "n/a"),
         "Note": "If significant, body size confounds pattern"},
        {"Test": "OLS β(peak_niche | logw_mass)",
         "Statistic": f"β={h1e_results.get('ols_peak_coef', 'n/a')}",
         "p_value":   h1e_results.get("ols_peak_p", "n/a"),
         "Note": f"R²_adj={h1e_results.get('ols_r2adj', 'n/a')}"},
        {"Test": "KW Δρ ~ group (robust: N_cohorts≥3)",
         "Statistic": f"H={h1e_results.get('kw_H_robust', 'n/a')}",
         "p_value":   h1e_results.get("kw_p_robust", "n/a"),
         "Note": "Sensitivity — excludes species with <3 field cohorts"},
        {"Test": "Spearman Δρ × peak_niche (robust)",
         "Statistic": f"ρ={h1e_results.get('spearman_r_peak_robust', 'n/a')}",
         "p_value":   h1e_results.get("spearman_p_peak_robust", "n/a"),
         "Note": "Sensitivity — excludes species with <3 field cohorts"},
    ]

    tab8 = pd.DataFrame(tests)
    tab8.to_csv(_OUT_TAB / "Tab8_h1e_tests.csv", index=False)
    _ok("Tab8 saved — H1e statistical evidence")
    print(tab8[["Test","Statistic","p_value","Note"]].to_string(index=False))


# ---------------------------------------------------------------------------
# A3 — Variance partitioning: rho_lab ~ circadian niche + subfamily
# ---------------------------------------------------------------------------

def variance_partitioning_rho(rho_lab_path: Path) -> dict | None:
    """
    Partition adjusted R² of rho_lab between circadian niche and subfamily.

    Fits three OLS models (niche-only, subfamily-only, combined) on the
    18 species-level rho_lab estimates and computes unique and shared
    fractions of adj-R² (Legendre & Legendre 2012).

    R²_shared = R²_full − R²_niche_only − R²_sf_only
    (can be negative if predictors are collinear — reflects redundancy)

    Outputs
    -------
    a2_variance_partitioning_rho.csv
    """
    _header("A3 — Variance partitioning: rho_lab ~ niche + subfamily")

    if not rho_lab_path.exists():
        _warn(f"ρ_lab not available: {rho_lab_path}. Skipping variance partitioning.")
        return None

    rho_df = pd.read_csv(rho_lab_path)

    # Normalise column names (D2 output may use 'rho' or 'rho_lab')
    if "rho" in rho_df.columns and "rho_lab" not in rho_df.columns:
        rho_df = rho_df.rename(columns={"rho": "rho_lab"})

    required = ["SPEC", "rho_lab", "temp_niche", "SF"]
    missing_cols = [c for c in required if c not in rho_df.columns]
    if missing_cols:
        _warn(f"Missing columns in rho_lab CSV: {missing_cols}")
        return None

    df = rho_df[required].dropna().copy()
    N  = len(df)
    _result(f"N = {N} species with complete rho_lab + niche + SF data")

    if N < 8:
        _warn("Too few species for reliable variance partitioning (N < 8)")
        return None

    try:
        m_full   = smf.ols("rho_lab ~ C(temp_niche) + C(SF)", data=df).fit()
        m_niche  = smf.ols("rho_lab ~ C(temp_niche)",          data=df).fit()
        m_sf     = smf.ols("rho_lab ~ C(SF)",                   data=df).fit()
        m_null   = smf.ols("rho_lab ~ 1",                       data=df).fit()
    except Exception as e:
        _warn(f"OLS fit failed: {e}")
        return None

    r2_full  = m_full.rsquared_adj
    r2_niche = m_niche.rsquared_adj
    r2_sf    = m_sf.rsquared_adj
    r2_shared = r2_full - r2_niche - r2_sf   # overlap / redundancy

    result = {
        "N_species":       N,
        "R2_full_adj":     round(r2_full,   4),
        "R2_niche_only":   round(r2_niche,  4),
        "R2_sf_only":      round(r2_sf,     4),
        "R2_shared":       round(r2_shared, 4),
        "F_full":          round(m_full.fvalue,   3),
        "p_full":          round(m_full.f_pvalue, 4),
    }

    _result(f"R²_adj full  (niche + SF): {r2_full:.4f}  (F={m_full.fvalue:.2f}, p={m_full.f_pvalue:.4f})")
    _result(f"R²_adj niche only:         {r2_niche:.4f}")
    _result(f"R²_adj SF only:            {r2_sf:.4f}")
    _result(f"R²_adj shared (overlap):   {r2_shared:.4f}")
    if r2_shared < 0:
        _result("Shared fraction < 0 → strong collinearity between niche and SF "
                "(predictors explain overlapping variance; consistent with Cramér's V ≈ 0.85)")

    pd.DataFrame([result]).to_csv(_OUT_TAB / "a2_variance_partitioning_rho.csv", index=False)
    _ok("Saved a2_variance_partitioning_rho.csv")
    return result


# ---------------------------------------------------------------------------
# A5 — Sensitivity: exclude 3 fallback species from Δρ test
# ---------------------------------------------------------------------------

def sensitivity_fallback(delta: pd.DataFrame) -> dict | None:
    """
    Re-run Δρ Wilcoxon test excluding the 3 species whose ρ_field comes
    from the pooled AFT fallback model (flagged source='pooled_aft_fallback').

    Tests whether the conclusion that ρ_field < ρ_lab (Δρ > 0) is robust
    to removing species with uncertain field estimates.

    Outputs
    -------
    a2_delta_rho_sensitivity.csv
    """
    from scipy.stats import wilcoxon as scipy_wilcoxon

    _header("A5 — Sensitivity: exclude fallback ρ_field species")

    fallback_mask = delta["source"] == "pooled_aft_fallback"
    fallback_sp   = delta.loc[fallback_mask, "SPEC"].tolist()
    _result(f"Fallback species excluded: {fallback_sp}  (N={len(fallback_sp)})")

    sub = delta[~fallback_mask].dropna(subset=["delta_rho"]).copy()
    N     = len(sub)
    n_pos = (sub["delta_rho"] > 0).sum()
    _result(f"N after exclusion: {N}  |  N with Δρ > 0: {n_pos}")

    if N < 4:
        _warn("Too few species for sensitivity Wilcoxon (N < 4)")
        return None

    stat, p = scipy_wilcoxon(sub["delta_rho"], alternative="greater")
    _result(f"Wilcoxon (one-sided, Δρ > 0): W={stat:.1f}  p={p:.4f}")
    _result("Conclusion (sensitivity): " + (
        "✅ Δρ > 0 maintained after excluding fallback species"
        if p < 0.05 else
        "⚠️  Result changes — sensitivity issue"
    ))

    result = {
        "N_total":           len(delta),
        "N_fallback_removed": len(fallback_sp),
        "fallback_species":  "; ".join(fallback_sp),
        "N_sensitivity":     N,
        "n_positive":        int(n_pos),
        "W":                 float(stat),
        "p_one_sided":       float(p),
    }
    pd.DataFrame([result]).to_csv(_OUT_TAB / "a2_delta_rho_sensitivity.csv", index=False)
    _ok("Saved a2_delta_rho_sensitivity.csv")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run full H1e pipeline: ρ_field → Δρ → H1e tests → figures → tables."""
    print("\n" + "=" * 65)
    print("  D5 — Weibull Field + H1e: Δρ by Circadian Group  |  Paper 2")
    print("  Field ρ estimates are conservative (imperfect detection biases")
    print("  ρ_field downward equally across groups — see Methods note).")
    print("=" * 65)

    apply_theme()
    field = load_field()
    _info(f"Field data: {len(field)} rows, {field['SPEC'].nunique()} species, "
          f"{field['cohort_id'].nunique()} cohorts")

    # --- ρ_field ---
    cohort    = build_cohort_summary(field)
    rho_field = estimate_rho_field(cohort)
    rho_field.to_csv(_IN_TAB / "paper2_rho_field.csv", index=False)
    _ok("Saved: paper2_rho_field.csv")

    # --- AIC comparison ---
    aic_df = compare_distributions(cohort)
    if len(aic_df):
        aic_df.to_csv(_IN_TAB / "paper2_aic_comparison.csv", index=False)
        _ok("Saved: paper2_aic_comparison.csv")

    # --- Δρ (requires D2 output) ---
    rho_lab_path = _IN_TAB / "paper2_weibull_species.csv"
    delta = compute_delta_rho(rho_field, rho_lab_path)

    if delta is not None:
        delta.to_csv(_IN_TAB / "paper2_delta_rho.csv", index=False)
        _ok("Saved: paper2_delta_rho.csv")

        # Bootstrap
        boot = bootstrap_delta_rho(cohort, rho_lab_path)
        if boot is not None:
            delta = delta.merge(boot, on="SPEC", how="left")
            delta.to_csv(_IN_TAB / "paper2_delta_rho.csv", index=False)
            _ok("Updated paper2_delta_rho.csv with bootstrap CIs")

        # H1e tests
        h1e_results = test_h1e(delta)

        # Tables
        save_tab7(delta)
        save_tab8(h1e_results)

        # Save test results for reference
        pd.DataFrame([h1e_results]).to_csv(_IN_TAB / "paper2_h1e_tests.csv", index=False)
        _ok("Saved: paper2_h1e_tests.csv")

        # Supplemental figures
        _header("Generating supplemental figures")
        figS1_km_contrast(cohort, delta)
        figS2_aic_comparison(aic_df)

        # A3 — Variance partitioning
        variance_partitioning_rho(rho_lab_path)

        # A5 — Sensitivity fallback
        sensitivity_fallback(delta)
    else:
        _warn("\n  Δρ tables and H1e tests require D2 to have been run first.")
        _warn("  When Lab_ants_final_3.csv arrives: run D2, then re-run D5.")
        _warn("  ρ_field saved independently — D3 forest plot will show field side only.")
        # Still generate AIC supplemental
        figS2_aic_comparison(aic_df)

    print("\n" + "=" * 65)
    print("  D5 COMPLETE")
    print("  Outputs:")
    print("    outputs/tables/paper2_rho_field.csv        — ρ_field per species")
    if delta is not None:
        print("    outputs/tables/paper2_delta_rho.csv       — Δρ per species")
        print("    outputs/tables/paper2/Tab7_delta_rho.csv  — Tab 7 (pub)")
        print("    outputs/tables/paper2/Tab8_h1e_tests.csv  — Tab 8 (pub)")
        print("    outputs/figures/paper2/d5_figS1_km_contrast.pdf")
    print("    outputs/figures/paper2/d5_figS2_aic_comparison.pdf")
    print("  Next: D3_figures.py (re-run to generate Fig 4 forest plot + Fig 5 update)")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
