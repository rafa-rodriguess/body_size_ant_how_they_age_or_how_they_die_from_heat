"""
B0_setup_common.py
==================
Step B0 of the ant_survival pipeline.

Validates that the common infrastructure modules are operational and that
the Dryad data files are accessible.  Run this step immediately after A0
(download) and before proceeding to the baseline reproduction (B1).

What this script checks
-----------------------
1. Import health — all four common modules import without errors.
2. Data availability — DRYAD_DATA/ contains the expected CSV files.
3. Field data integrity — shape, date range, key column presence.
4. Cohort / colony / species counts — match the values reported by
   Riskas et al. (2026) and confirmed in the GUIA_MESTRE (section 1.5).
5. Optional files — Lab, ICC, species_averages, posterior_draws.
6. Aggregation consistency — to_cohort / to_colony / to_species produce
   the expected row counts.

Output
------
A summary table is printed to stdout.  If all checks pass, exits with
code 0.  If any critical check fails, exits with code 1.

Usage
-----
    python src/B0_setup_common.py

Author : ant_survival pipeline
Date   : 2026-06-24
"""

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure paper/ is on sys.path so that src.common imports resolve correctly
# when the script is run directly.
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent          # src/
_PAPER_ROOT = _HERE.parent                       # paper/
if str(_PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(_PAPER_ROOT))

# ---------------------------------------------------------------------------
# Expected values (derived from GUIA_MESTRE, section 1.5)
# ---------------------------------------------------------------------------

EXPECTED_N_ROWS_FIELD    = 2_363
EXPECTED_N_COHORTS       = 106
EXPECTED_N_COLONIES      = 39
EXPECTED_N_SPECIES       = 18
EXPECTED_DATE_MIN        = "2022-02-16"
EXPECTED_DATE_MAX        = "2023-05-03"
EXPECTED_MAXT_MIN        = 13.1
EXPECTED_MAXT_MAX        = 40.5

REQUIRED_FIELD_COLS = [
    "cohort_id", "colony", "SPEC", "SF",
    "logw_mass", "colony_size", "forage_rate",
    "peak_niche", "temp_niche", "total_days",
    "maxt", "mint", "avgt", "precip",
    "event_wd", "Date",
]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _ok(label: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  [OK]  {label}{suffix}")


def _warn(label: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  [WARN]{label}{suffix}")


def _fail(label: str, detail: str = "") -> None:
    suffix = f"  ({detail})" if detail else ""
    print(f"  [FAIL]{label}{suffix}")


def _check(condition: bool, ok_msg: str, fail_msg: str,
           ok_detail: str = "", fail_detail: str = "",
           critical: bool = True) -> bool:
    """Print a pass/fail line and return the boolean result."""
    if condition:
        _ok(ok_msg, ok_detail)
    else:
        if critical:
            _fail(fail_msg, fail_detail)
        else:
            _warn(fail_msg, fail_detail)
    return condition


# ---------------------------------------------------------------------------
# Check functions
# ---------------------------------------------------------------------------


def check_imports() -> bool:
    """Verify that all common modules import without errors."""
    print("\n[B0] 1. Import health")
    passed = True
    for module in ("src.common.load", "src.common.aggregate",
                   "src.common.taxonomy", "src.common.viz"):
        try:
            __import__(module)
            _ok(f"import {module}")
        except Exception as exc:
            _fail(f"import {module}", str(exc))
            passed = False
    return passed


def check_data_availability() -> bool:
    """Check that the Dryad archive has been extracted and key files exist."""
    print("\n[B0] 2. Data availability")
    from src.common.load import find_raw_dir

    try:
        raw = find_raw_dir()
        _ok("find_raw_dir()", str(raw))
    except FileNotFoundError as exc:
        _fail("find_raw_dir()", str(exc))
        return False

    passed = True
    required = ["Field_ants_final_3.csv"]
    optional = [
        "Lab_ants_final_3.csv",
        "species_averages.csv",
        "species_posterior_draws.csv",
        "exports/cohort_effects/TableB_ICC_by_species.csv",
    ]

    for fname in required:
        exists = (raw / fname).exists()
        passed &= _check(
            exists,
            ok_msg=fname,
            fail_msg=fname,
            fail_detail="REQUIRED — run A0 first",
        )

    for fname in optional:
        exists = (raw / fname).exists()
        if exists:
            _ok(f"{fname}  [optional]")
        else:
            _warn(f"{fname}  [optional — not present]")

    return passed


def check_field_integrity() -> bool:
    """Load the field CSV and validate shape, columns, and date range."""
    print("\n[B0] 3. Field data integrity")
    from src.common.load import load_field

    try:
        df = load_field()
    except Exception as exc:
        _fail("load_field()", str(exc))
        return False

    passed = True

    # Row count
    passed &= _check(
        len(df) == EXPECTED_N_ROWS_FIELD,
        ok_msg=f"Row count = {len(df)}",
        fail_msg=f"Row count = {len(df)}",
        fail_detail=f"expected {EXPECTED_N_ROWS_FIELD}",
    )

    # Required columns
    missing = [c for c in REQUIRED_FIELD_COLS if c not in df.columns]
    passed &= _check(
        len(missing) == 0,
        ok_msg="All required columns present",
        fail_msg="Missing columns",
        fail_detail=", ".join(missing),
    )

    # Date range
    if "Date" in df.columns:
        date_min = df["Date"].min().strftime("%Y-%m-%d")
        date_max = df["Date"].max().strftime("%Y-%m-%d")
        passed &= _check(
            date_min == EXPECTED_DATE_MIN,
            ok_msg=f"Date min = {date_min}",
            fail_msg=f"Date min = {date_min}",
            fail_detail=f"expected {EXPECTED_DATE_MIN}",
        )
        passed &= _check(
            date_max == EXPECTED_DATE_MAX,
            ok_msg=f"Date max = {date_max}",
            fail_msg=f"Date max = {date_max}",
            fail_detail=f"expected {EXPECTED_DATE_MAX}",
        )

    # Temperature range
    if "maxt" in df.columns:
        maxt_min = round(df["maxt"].min(), 1)
        maxt_max = round(df["maxt"].max(), 1)
        passed &= _check(
            maxt_min == EXPECTED_MAXT_MIN,
            ok_msg=f"maxt min = {maxt_min} °C",
            fail_msg=f"maxt min = {maxt_min} °C",
            fail_detail=f"expected {EXPECTED_MAXT_MIN}",
        )
        passed &= _check(
            maxt_max == EXPECTED_MAXT_MAX,
            ok_msg=f"maxt max = {maxt_max} °C",
            fail_msg=f"maxt max = {maxt_max} °C",
            fail_detail=f"expected {EXPECTED_MAXT_MAX}",
        )

    return passed


def check_aggregation_counts() -> bool:
    """Validate cohort / colony / species counts after aggregation."""
    print("\n[B0] 4. Aggregation counts")
    from src.common.aggregate import to_cohort, to_colony, to_species
    from src.common.load import load_field

    try:
        df = load_field()
        cohorts = to_cohort(df)
        colonies = to_colony(cohorts)
        species  = to_species(cohorts)
    except Exception as exc:
        _fail("aggregation pipeline", str(exc))
        return False

    passed = True
    passed &= _check(
        len(cohorts) == EXPECTED_N_COHORTS,
        ok_msg=f"N cohorts = {len(cohorts)}",
        fail_msg=f"N cohorts = {len(cohorts)}",
        fail_detail=f"expected {EXPECTED_N_COHORTS}",
    )
    passed &= _check(
        len(colonies) == EXPECTED_N_COLONIES,
        ok_msg=f"N colonies = {len(colonies)}",
        fail_msg=f"N colonies = {len(colonies)}",
        fail_detail=f"expected {EXPECTED_N_COLONIES}",
    )
    passed &= _check(
        len(species) == EXPECTED_N_SPECIES,
        ok_msg=f"N species = {len(species)}",
        fail_msg=f"N species = {len(species)}",
        fail_detail=f"expected {EXPECTED_N_SPECIES}",
    )

    # Print a quick summary table
    print()
    print(f"  {'Species':<35} {'SF':<16} {'Cohorts':>7} {'logw':>6} {'Days':>6}")
    print(f"  {'-'*35} {'-'*16} {'-'*7} {'-'*6} {'-'*6}")
    sp_sorted = species.sort_values("logw_mass", ascending=False)
    for _, row in sp_sorted.iterrows():
        print(
            f"  {row['SPEC']:<35} {row['SF']:<16} "
            f"{int(row['n_cohorts']):>7} "
            f"{row['logw_mass']:>6.2f} "
            f"{row['total_days']:>6.0f}"
        )

    return passed


def check_icc() -> bool:
    """Load ICC table and verify species count (non-critical)."""
    print("\n[B0] 5. ICC table (optional)")
    try:
        from src.common.load import load_icc
        icc = load_icc()
        _check(
            len(icc) == EXPECTED_N_SPECIES,
            ok_msg=f"N species in ICC table = {len(icc)}",
            fail_msg=f"N species in ICC table = {len(icc)}",
            fail_detail=f"expected {EXPECTED_N_SPECIES}",
            critical=False,
        )
        icc_mean = round(icc["icc"].mean(), 3)
        _ok(f"ICC mean = {icc_mean}  (expected ≈ 0.210)")
        return True
    except FileNotFoundError as exc:
        _warn("ICC table not found", str(exc))
        return True   # non-critical


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run all B0 checks and exit with an appropriate status code."""
    print("=" * 60)
    print("  B0 — Common Module Setup & Data Validation")
    print("=" * 60)

    critical_passed = True
    critical_passed &= check_imports()
    critical_passed &= check_data_availability()

    if critical_passed:
        critical_passed &= check_field_integrity()
        critical_passed &= check_aggregation_counts()
        check_icc()   # non-critical; result does not gate

    print()
    print("=" * 60)
    if critical_passed:
        print("  B0 PASSED — infrastructure is ready.")
        print("  Next step: run src/B1_replicate_baseline.py")
    else:
        print("  B0 FAILED — fix the errors above before proceeding.")
    print("=" * 60)

    sys.exit(0 if critical_passed else 1)


if __name__ == "__main__":
    main()
