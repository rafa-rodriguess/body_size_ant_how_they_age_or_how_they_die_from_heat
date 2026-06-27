"""
C0_prepare_species.py  —  Paper A / Species metadata
=====================================================
Step C0 of the Paper A pipeline.

Prepares the species-level dataset for Paper 2 analyses.

Paper 2 Research Questions
--------------------------
RQ3. Is body mass a sufficient proxy for longevity, or does the
     hour of peak activity (peak_niche) predict longevity
     independently of body mass?

RQ4. Do specific morphological traits (AntWeb: head width/length,
     leg/body ratio) explain variance in longevity beyond body mass?
     [Phase B — requires AntWeb data, deferred]

RQ5. Does the *shape* of the survival curve (Weibull ρ) differ
     between circadian groups?

Hypotheses
----------
H0   — ΔR²(peak_niche | body_mass) ≈ 0  (no added information)
H1a  — ΔR²(peak_niche | body_mass) > 0  (peak hour matters)
       Mechanism: diurnal species face greater thermal stress → shorter lives
H1b  — ΔR²(morphology | body_mass) > 0  [Phase B, AntWeb]
H1c  — β(leg_ratio × peak_niche) ≠ 0    [Phase B, AntWeb]
H1d  — Weibull ρ differs between circadian groups
       (ρ > 1 = senescence; ρ < 1 = initial selection)

Response variable choice
------------------------
We use **Φ_field** (published posterior mean daily survival probability,
from figS3_points.csv) rather than total_days as the primary response.
Rationale: Φ_field is a model-based daily probability; total_days is a
raw observation span that confounds survival with field logistics.
total_days is retained as secondary (sensitivity) response.

Data level
----------
Species (N=18). One row per species.

Predictors prepared
-------------------
logw_c        — log10 body mass, grand-mean centred
peak_c        — peak activity hour (0–24), grand-mean centred
peak_cos      — cos(2π × peak_niche / 24): circular encoding
                (0 = noon, π = midnight); captures time-of-day circularity
peak_sin      — sin(2π × peak_niche / 24)
temp_mat      — dummy: 1 if temp_niche == 'matinal'
temp_crep     — dummy: 1 if temp_niche == 'crepuscular'
               (reference: diurnal)

Outputs
-------
  outputs/tables/paper2_species.csv
      Species-level dataset with all predictors for D1.

  outputs/tables/paper2_data_audit.txt
      Data quality audit printed to file and stdout.

Usage
-----
    python src/paper2_morphology/D0_prepare_data.py

Author : ant_survival pipeline
Date   : 2026-06-24
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent   # src/
_PAPER_ROOT = _HERE.parent                # source_files/
if str(_PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(_PAPER_ROOT))

from src.common.aggregate import to_cohort, to_species
from src.common.load import find_raw_dir, load_field, load_lab

_OUT_TAB = _PAPER_ROOT / "outputs" / "tables"
_OUT_TAB.mkdir(parents=True, exist_ok=True)


def _header(t: str) -> None: print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _ok(m: str)     -> None: print(f"  [OK]    {m}")
def _info(m: str)   -> None: print(f"  [INFO]  {m}")
def _warn(m: str)   -> None: print(f"  [WARN]  {m}")
def _result(m: str) -> None: print(f"  >>>     {m}")


# ---------------------------------------------------------------------------
# Step 1 — Build species table
# ---------------------------------------------------------------------------

def build_species_table(raw: Path) -> pd.DataFrame:
    """Build species-level dataset for Paper 2.

    Merges field cohort-level aggregations with published survival
    estimates (Φ_field, Φ_lab) from figS3_points.csv.

    Parameters
    ----------
    raw : Path
        Dryad DATA/ root directory.

    Returns
    -------
    pd.DataFrame
        One row per species with all predictors and response variables.
    """
    _header("Step 1 — Build species table (N=18)")

    field   = load_field()
    cohorts = to_cohort(field)

    # Aggregate to species level
    sp_agg = (
        cohorts.groupby("SPEC")
        .agg(
            SF=("SF", "first"),
            logw_mass=("logw_mass", "mean"),
            peak_niche=("peak_niche", "mean"),      # mean peak hour across cohorts
            temp_niche=("temp_niche", "first"),      # categorical (same within species)
            total_days=("total_days", "mean"),
            n_cohorts=("cohort_id", "nunique"),
            colony_size=("colony_size", "median"),
            forage_rate=("forage_rate", "mean"),
            maxt_mean=("maxt", "mean"),
        )
        .reset_index()
    )

    # Merge published Φ estimates
    phi_path = raw / "figures" / "source" / "figS3_points.csv"
    if phi_path.exists():
        phi = pd.read_csv(phi_path)
        phi_cols = ["Species", "FieldMean", "LabMean"]
        # CI columns are optional (not present in all versions)
        optional = {"FieldLow": "phi_field_lo", "FieldHigh": "phi_field_hi",
                    "LabLow": "phi_lab_lo",   "LabHigh": "phi_lab_hi"}
        for col in optional:
            if col in phi.columns:
                phi_cols.append(col)

        rename_map = {"Species": "SPEC", "FieldMean": "phi_field", "LabMean": "phi_lab"}
        rename_map.update({k: v for k, v in optional.items() if k in phi.columns})

        sp_agg = sp_agg.merge(
            phi[phi_cols].rename(columns=rename_map),
            on="SPEC", how="left",
        )
        # Add missing CI columns as NaN
        for col in optional.values():
            if col not in sp_agg.columns:
                sp_agg[col] = np.nan

        _ok(f"Merged Φ estimates for {sp_agg['phi_field'].notna().sum()} / {len(sp_agg)} species")
    else:
        _warn("figS3_points.csv not found — Φ columns will be NaN")
        for col in ["phi_field","phi_lab","phi_field_lo","phi_field_hi",
                    "phi_lab_lo","phi_lab_hi"]:
            sp_agg[col] = np.nan

    _ok(f"N species: {len(sp_agg)}")
    _info(f"  Columns: {sp_agg.columns.tolist()}")
    return sp_agg


# ---------------------------------------------------------------------------
# Step 2 — Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(sp: pd.DataFrame) -> pd.DataFrame:
    """Add centred predictors and circular encodings for peak_niche.

    Parameters
    ----------
    sp : pd.DataFrame
        Raw species table from build_species_table().

    Returns
    -------
    pd.DataFrame
        Species table with additional feature columns.
    """
    _header("Step 2 — Feature engineering")

    sp = sp.copy()

    # Grand-mean centering
    sp["logw_c"]   = sp["logw_mass"] - sp["logw_mass"].mean()
    sp["peak_c"]   = sp["peak_niche"] - sp["peak_niche"].mean()
    sp["total_c"]  = sp["total_days"] - sp["total_days"].mean()

    # Circular encoding for peak_niche (hour 0–24)
    angle = 2 * np.pi * sp["peak_niche"] / 24
    sp["peak_cos"] = np.cos(angle)   # cos: morning ≈ +1, noon ≈ 0, midnight ≈ −1
    sp["peak_sin"] = np.sin(angle)

    # Temp niche dummies (reference = diurnal)
    sp["temp_mat"]  = (sp["temp_niche"] == "matinal").astype(int)
    sp["temp_crep"] = (sp["temp_niche"] == "crepuscular").astype(int)

    # Interaction: body × circadian (raw, for later use)
    sp["logw_peak"] = sp["logw_c"] * sp["peak_c"]

    _ok("Centred predictors: logw_c, peak_c, total_c")
    _ok("Circular encoding: peak_cos, peak_sin")
    _ok("Temp niche dummies: temp_mat, temp_crep (ref=diurnal)")
    _ok("Interaction term: logw_peak (logw_c × peak_c)")

    return sp


# ---------------------------------------------------------------------------
# Step 3 — Data audit
# ---------------------------------------------------------------------------

def audit_data(sp: pd.DataFrame) -> None:
    """Print and save a data quality audit for Paper 2.

    Checks:
    - Missing values
    - Φ_field range
    - Correlation structure (potential collinearity)
    - Circadian group counts
    - Notable outliers

    Parameters
    ----------
    sp : pd.DataFrame
        Prepared species table.
    """
    _header("Step 3 — Data audit")

    buf = io.StringIO()

    def _both(msg: str = "") -> None:
        print(msg)
        buf.write(msg + "\n")

    _both("=" * 60)
    _both("  Paper 2 — Data Audit  |  Species level (N=18)")
    _both("=" * 60)

    # Missing values
    _both("\n--- Missing values ---")
    missing = sp.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        _both("  None — all columns complete")
    else:
        _both(missing.to_string())

    # Φ_field range
    _both("\n--- Response variable: Φ_field ---")
    _both(f"  Mean:  {sp['phi_field'].mean():.4f}")
    _both(f"  SD:    {sp['phi_field'].std():.4f}")
    _both(f"  Range: [{sp['phi_field'].min():.4f}, {sp['phi_field'].max():.4f}]")
    _both(f"  Note: Φ_field is bound [0,1]; use beta-regression or arcsine-sqrt")
    _both(f"        transform for OLS approximation (conservative).")

    # Circadian group counts
    _both("\n--- Circadian groups (temp_niche) ---")
    counts = sp["temp_niche"].value_counts()
    for g, n in counts.items():
        _both(f"  {g:<12} N={n}")
    _both("  Note: diurnal N=5 is the smallest group — limit interaction power.")

    # Correlation matrix (key predictors)
    _both("\n--- Correlation matrix (Spearman ρ) ---")
    cols = ["logw_mass", "peak_niche", "peak_cos", "colony_size",
            "forage_rate", "maxt_mean", "phi_field", "total_days"]
    corr = sp[cols].corr(method="spearman").round(3)
    _both(corr.to_string())

    # Key pairwise tests
    _both("\n--- Key Spearman tests (predictor → Φ_field) ---")
    preds = [("logw_mass", "body mass"), ("peak_cos",  "peak_cos circular"),
             ("peak_c",    "peak_c linear"), ("maxt_mean", "max temperature")]
    for col, label in preds:
        if col not in sp.columns:
            continue
        r, p = spearmanr(sp[col], sp["phi_field"])
        sig = "**" if p < 0.05 else ("~" if p < 0.10 else "")
        _both(f"  ρ(Φ_field, {label:<22}) = {r:+.3f}  p={p:.4f}  {sig}")

    # Notable outliers
    _both("\n--- Notable species (outliers from body-size rank) ---")
    sp_sorted = sp.sort_values("logw_mass", ascending=False)
    sp_sorted["phi_rank"]  = sp_sorted["phi_field"].rank(ascending=False)
    sp_sorted["mass_rank"] = sp_sorted["logw_mass"].rank(ascending=False)
    sp_sorted["rank_diff"] = (sp_sorted["phi_rank"] - sp_sorted["mass_rank"]).abs()

    outliers = sp_sorted.nlargest(5, "rank_diff")[
        ["SPEC", "SF", "temp_niche", "logw_mass", "peak_niche", "phi_field",
         "phi_rank", "mass_rank", "rank_diff"]
    ]
    _both(outliers.to_string(index=False))
    _both("\n  Outliers = species where Φ_field rank ≠ body-mass rank.")
    _both("  These are the species where peak_niche or morphology may explain residual variance.")

    # Full species table
    _both("\n--- Full species table (sorted by Φ_field) ---")
    disp = sp.sort_values("phi_field", ascending=False)[
        ["SPEC", "SF", "temp_niche", "logw_mass", "peak_niche", "phi_field", "total_days", "n_cohorts"]
    ].round(4)
    _both(disp.to_string(index=False))

    # Save audit
    audit_path = _OUT_TAB / "paper2_data_audit.txt"
    with open(audit_path, "w") as f:
        f.write(buf.getvalue())
    _ok(f"Audit saved to {audit_path.name}")


# ---------------------------------------------------------------------------
# Step 4 — Save prepared dataset
# ---------------------------------------------------------------------------

def save_species_table(sp: pd.DataFrame) -> None:
    """Save the prepared species table to CSV.

    Parameters
    ----------
    sp : pd.DataFrame
        Fully prepared species table with all features.
    """
    _header("Step 4 — Save prepared dataset")

    out_path = _OUT_TAB / "paper2_species.csv"
    sp.to_csv(out_path, index=False)
    _ok(f"Saved: {out_path.name}  ({len(sp)} rows × {len(sp.columns)} columns)")

    key_cols = ["SPEC", "SF", "temp_niche", "logw_mass", "logw_c",
                "peak_niche", "peak_c", "peak_cos", "peak_sin",
                "phi_field", "phi_lab", "total_days", "n_cohorts"]
    print()
    print(sp[key_cols].sort_values("phi_field", ascending=False).round(4).to_string(index=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Prepare species-level dataset for Paper 2 (D0)."""
    print("=" * 60)
    print("  C0 — Species Data Preparation  |  Paper A")
    print("  Builds species-level table used by Block 2 (Weibull)")
    print("=" * 60)

    raw = find_raw_dir()
    sp  = build_species_table(raw)
    sp  = engineer_features(sp)
    audit_data(sp)
    save_species_table(sp)

    print("\n" + "=" * 60)
    print("  C0 COMPLETE")
    print("  Outputs:")
    print("    outputs/tables/paper2_species.csv")
    print("    outputs/tables/paper2_data_audit.txt")
    print("  Next: D1 weibull_lab.py, D2 weibull_field.py, D3 peak_niche_r2.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
