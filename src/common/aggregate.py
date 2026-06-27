"""
src/common/aggregate.py
=======================
Aggregate the field dataset to the three analytical levels used by the
three papers.

The field CSV (``Field_ants_final_3.csv``) is recorded at cohort × day
resolution.  All three papers work at coarser levels:

* **Cohort level** (N=106) — one row per cohort (``sp.c.ch``).
  Used by Paper 1 (forage × size interaction) and as input to the two
  higher aggregations.

* **Colony level** (N=39)  — one row per colony.
  Used by Paper 1 H1a (colony_size moderation), because ``colony_size``
  is constant within a colony.

* **Species level** (N=18) — one row per species.
  Used by Papers 2 and 3 (trait-level and synchrony analyses).

Functions
---------
to_cohort(df)       Deduplicate field data to cohort level.
to_colony(cohorts)  Aggregate cohort data to colony level.
to_species(cohorts) Aggregate cohort data to species level.

Author : ant_survival pipeline
Date   : 2026-06-24
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce the field dataset to one row per cohort (``cohort_id``).

    The raw field CSV has multiple rows per cohort (one per observation
    day).  All per-cohort columns (``total_days``, ``logw_mass``, etc.)
    are constant within a cohort, so deduplication is safe.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load.load_field()``.

    Returns
    -------
    pd.DataFrame
        106 rows × same columns as input.  Index is reset.
    """
    return df.drop_duplicates(subset="cohort_id").reset_index(drop=True).copy()


def to_colony(cohorts: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cohort-level data to one row per colony.

    ``colony_size`` is constant within a colony (confirmed during data
    inspection), so we take its first value.  Body mass and longevity
    are averaged across the colony's cohorts.

    Parameters
    ----------
    cohorts : pd.DataFrame
        Output of ``to_cohort()``.

    Returns
    -------
    pd.DataFrame
        39 rows with columns:
        ``colony``, ``logw_mass``, ``colony_size``, ``total_days``,
        ``SF``, ``SPEC``, ``n_cohorts``.
    """
    agg = (
        cohorts.groupby("colony")
        .agg(
            logw_mass=("logw_mass", "mean"),
            colony_size=("colony_size", "first"),
            total_days=("total_days", "mean"),
            SF=("SF", "first"),
            SPEC=("SPEC", "first"),
            n_cohorts=("cohort_id", "count"),
        )
        .reset_index()
    )
    return agg


def to_species(cohorts: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cohort-level data to one row per species (N=18).

    Body mass, peak activity hour, and longevity are averaged across all
    cohorts of each species.  ``temp_niche`` and ``n_colonies`` are
    derived from the cohort frame.

    Parameters
    ----------
    cohorts : pd.DataFrame
        Output of ``to_cohort()``.

    Returns
    -------
    pd.DataFrame
        18 rows with columns:
        ``SPEC``, ``SF``, ``logw_mass``, ``peak_niche``, ``total_days``,
        ``n_cohorts``, ``temp_niche``, ``n_colonies``.
    """
    sp = (
        cohorts.groupby(["SPEC", "SF"])
        .agg(
            logw_mass=("logw_mass", "mean"),
            peak_niche=("peak_niche", "mean"),
            total_days=("total_days", "mean"),
            n_cohorts=("cohort_id", "count"),
        )
        .reset_index()
    )

    # temp_niche is constant per species — take the modal value for safety.
    temp_map = cohorts.groupby("SPEC")["temp_niche"].agg(
        lambda x: x.mode().iloc[0]
    )
    sp["temp_niche"] = sp["SPEC"].map(temp_map)

    # Number of distinct colonies per species.
    colony_map = cohorts.groupby("SPEC")["colony"].nunique()
    sp["n_colonies"] = sp["SPEC"].map(colony_map)

    return sp
