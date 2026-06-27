"""
src/common/load.py
==================
Load and clean all raw data files delivered by Riskas et al. (2026) via Dryad.

All functions read from DRYAD_DATA/ (extracted by A0_download_datasets.py).
The root of the Dryad archive is DATA/, so the effective search path is:
    paper/DRYAD_DATA/DATA/

Column names are standardised on load (R dot-notation → Python snake_case).
Junk columns (NULL*, X*, deprecated intermediates) are dropped automatically.

Functions
---------
find_raw_dir()              Locate the DATA/ root inside DRYAD_DATA/.
load_field()                Field mark-recapture CSV (cohort × day level).
load_lab()                  Lab individual survival CSV (individual level).
load_icc()                  ICC by species from TableB_ICC_by_species.csv.
load_species_averages()     species_averages.csv (Papers 2 and 3).
load_posterior_draws()      species_posterior_draws.csv (Paper 3 uncertainty).

Author : ant_survival pipeline
Date   : 2026-06-24
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent          # src/common/
_PAPER_ROOT = _HERE.parent.parent                # paper/

# A0 extracts DATA.zip → paper/DRYAD_DATA/; inside the archive root is DATA/.
_DRYAD_ROOT = _PAPER_ROOT / "DRYAD_DATA"

# Candidate subdirectories, tried in order.
_RAW_CANDIDATES = [
    _DRYAD_ROOT / "DATA",
    _DRYAD_ROOT,
    _PAPER_ROOT / "data" / "raw",
]


def find_raw_dir() -> Path:
    """Return the first candidate directory that contains ``Field_ants_final_3.csv``.

    Raises
    ------
    FileNotFoundError
        If none of the candidate paths contain the expected file, which means
        A0_download_datasets.py has not been run yet.
    """
    for candidate in _RAW_CANDIDATES:
        if (candidate / "Field_ants_final_3.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Field_ants_final_3.csv not found in any expected location.\n"
        f"  Searched: {[str(c) for c in _RAW_CANDIDATES]}\n"
        "  Run src/A0_download_datasets.py first."
    )


# ---------------------------------------------------------------------------
# Column rename maps
# ---------------------------------------------------------------------------

_RENAME_FIELD: dict[str, str] = {
    "C.colonysize": "colony_size",
    "logw.mass":    "logw_mass",
    "av.wmass":     "wmass",
    "forage.rate":  "forage_rate",
    "peak.niche":   "peak_niche",
    "temp.niche":   "temp_niche",
    "precip.mm.":   "precip",
    "sp.c.ch":      "cohort_id",
    "sp.c":         "species_code",
}

_RENAME_LAB: dict[str, str] = {
    "logw.mass":    "logw_mass",
    "C.colonysize": "colony_size",
    "temp.niche":   "temp_niche",
    "peak.niche":   "peak_niche",
    "sp.c":         "species_code",
}

_RENAME_ICC: dict[str, str] = {
    "species":  "SPEC",
    "mean":     "icc",
    "CrI_2.5":  "icc_lo",
    "CrI_97.5": "icc_hi",
}

# Columns that are artefacts of the original R pipeline and carry no
# analytical value for our re-analyses.
_DROP_FIELD_PATTERNS = ("NULL", "X")
_DROP_FIELD_EXACT = [
    "dd", "prob", "result_day", "prop.days",
    "mortality_rate", "old_f", "avg_prob",
]

_DROP_LAB_PATTERNS = ("NULL",)
_DROP_LAB_EXACT = ["dd", "nacat"]


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------


def load_field() -> pd.DataFrame:
    """Load the field mark-recapture dataset (cohort × day level).

    Reads ``Field_ants_final_3.csv``, standardises column names, parses
    dates, and drops bookkeeping columns inherited from the R pipeline.

    Returns
    -------
    pd.DataFrame
        2 363 rows × ~30 columns. Key columns after renaming:

        * ``cohort_id``   (str)  — unique cohort identifier (sp.c.ch)
        * ``colony``      (str)  — colony identifier
        * ``SPEC``        (str)  — species epithet
        * ``SF``          (str)  — subfamily
        * ``logw_mass``   (float) — log10 worker body mass (mg)
        * ``colony_size`` (float) — colony size (continuous, constant per colony)
        * ``forage_rate`` (float) — foraging rate (scaled, varies per cohort)
        * ``peak_niche``  (float) — peak activity hour
        * ``temp_niche``  (str)  — thermal niche (matinal/diurnal/crepuscular)
        * ``total_days``  (int)  — cohort observation span (response variable)
        * ``maxt``, ``mint``, ``avgt`` (float) — daily temperature (°C)
        * ``precip``      (float) — daily precipitation (mm)
        * ``event_wd``    (int)  — daily mortality indicator (0/1)
        * ``Date``        (datetime) — observation date
    """
    raw = find_raw_dir()
    df = pd.read_csv(
        raw / "Field_ants_final_3.csv",
        parse_dates=["Date"],
        dayfirst=True,
    )
    df = df.rename(columns=_RENAME_FIELD)
    drop = [c for c in df.columns if c.startswith(_DROP_FIELD_PATTERNS)]
    drop += [c for c in _DROP_FIELD_EXACT if c in df.columns]
    return df.drop(columns=drop)


def load_lab() -> pd.DataFrame:
    """Load the laboratory individual-survival dataset.

    Reads ``Lab_ants_final_3.csv``. Each row is one individual worker;
    ``time`` is days until death or right-censoring; ``event`` = 1 means
    death was observed.

    Returns
    -------
    pd.DataFrame
        Individual-level data. Key columns after renaming:

        * ``specimen``    (str)  — individual ID
        * ``colony``      (str)  — colony of origin
        * ``SPEC``        (str)  — species epithet
        * ``SF``          (str)  — subfamily
        * ``logw_mass``   (float) — log10 body mass
        * ``colony_size`` (float) — colony size
        * ``peak_niche``  (float) — peak activity hour
        * ``temp_niche``  (str)  — thermal niche
        * ``time``        (float) — days to event/censoring (response)
        * ``event``       (int)  — 1 = death observed; 0 = right-censored

    Raises
    ------
    FileNotFoundError
        If ``Lab_ants_final_3.csv`` is not present (gated on Lab data delivery).
    """
    raw = find_raw_dir()
    lab_path = raw / "Lab_ants_final_3.csv"
    if not lab_path.exists():
        raise FileNotFoundError(
            "Lab_ants_final_3.csv not found.\n"
            "  This file is required for Paper 1 (H1c) and Paper 2 (Weibull).\n"
            f"  Expected at: {lab_path}"
        )
    lab = pd.read_csv(lab_path)
    lab.columns = lab.columns.str.strip()   # remove accidental whitespace in column names
    lab = lab.rename(columns=_RENAME_LAB)
    drop = [c for c in lab.columns if c.startswith(_DROP_LAB_PATTERNS)]
    drop += [c for c in _DROP_LAB_EXACT if c in lab.columns]
    return lab.drop(columns=drop)


def load_icc() -> pd.DataFrame:
    """Load the ICC-by-species table (Paper 3 response variable).

    Reads ``exports/cohort_effects/TableB_ICC_by_species.csv``.
    Adds two derived columns used for uncertainty-weighted regression:
    ``ci_width`` and ``weight`` (= 1 / ci_width).

    Returns
    -------
    pd.DataFrame
        18 rows × 6 columns:
        ``SPEC``, ``icc``, ``icc_lo``, ``icc_hi``, ``ci_width``, ``weight``.
    """
    raw = find_raw_dir()
    icc_path = raw / "exports" / "cohort_effects" / "TableB_ICC_by_species.csv"
    icc = pd.read_csv(icc_path)
    icc = icc.rename(columns=_RENAME_ICC)
    icc["ci_width"] = icc["icc_hi"] - icc["icc_lo"]
    icc["weight"] = 1.0 / icc["ci_width"]
    return icc


def load_species_averages() -> pd.DataFrame:
    """Load species-level trait averages (Papers 2 and 3 supplementary check).

    Reads ``species_averages.csv`` from the Dryad archive.

    Returns
    -------
    pd.DataFrame
        One row per species with body-size and longevity averages as reported
        by Riskas et al.  Use to cross-check our aggregated values from the
        Field CSV.

    Raises
    ------
    FileNotFoundError
        If the file is absent from the archive.
    """
    raw = find_raw_dir()
    path = raw / "species_averages.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"species_averages.csv not found at {path}.\n"
            "  This file is desirable for Papers 2 and 3 but not strictly required."
        )
    return pd.read_csv(path)


def load_posterior_draws() -> pd.DataFrame:
    """Load species-level posterior draws for ICC propagation (Paper 3).

    Reads ``species_posterior_draws.csv``.  If the file contains per-iteration
    ICC draws, use Option A (full propagation).  Otherwise fall back to
    Bayesian priors from ``load_icc()`` credible intervals (Option B/C).

    Returns
    -------
    pd.DataFrame
        Columns depend on archive content; inspect with ``.columns`` before use.

    Raises
    ------
    FileNotFoundError
        If the file is absent (triggers Option B/C in Paper 3).
    """
    raw = find_raw_dir()
    path = raw / "species_posterior_draws.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"species_posterior_draws.csv not found at {path}.\n"
            "  Fall back to Opção B (PyMC) or Opção C (WLS) for Paper 3."
        )
    return pd.read_csv(path)
