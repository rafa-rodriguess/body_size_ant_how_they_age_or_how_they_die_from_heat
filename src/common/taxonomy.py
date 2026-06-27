"""
src/common/taxonomy.py
======================
Taxonomic and ecological constants shared across all three papers.

These constants are derived from the data inspection of
``Field_ants_final_3.csv`` and from Riskas et al. (2026).  They are
centralised here so that any change propagates automatically to all
paper-specific modules.

Constants
---------
SUBFAMILY_ORDER         Consistent display order for the five subfamilies.
SINGLE_COLONY           Species with only one colony (exclude from P1 H1a).
TEMPORAL_OVERLAP        Species with inter-colony cohort overlap (P3 H1c).
SPECIES_BODY_SIZE       Approximate log10 mass per species (from Appendix B).
SUBFAMILY_PALETTE       Colour per subfamily for shared visualisations.

Author : ant_survival pipeline
Date   : 2026-06-24
"""

# ---------------------------------------------------------------------------
# Subfamily display order
# (phylogenetically informed, used for consistent axis ordering in figures)
# ---------------------------------------------------------------------------

SUBFAMILY_ORDER: list[str] = [
    "Myrmeciinae",
    "Ectatomminae",
    "Formicinae",
    "Myrmicinae",
    "Dolichoderinae",
]

# ---------------------------------------------------------------------------
# Species exclusion lists
# ---------------------------------------------------------------------------

# Species that have only ONE colony in the dataset.
# Colony_size is constant within a colony, so these species provide no
# within-species variation in colony_size and must be excluded from the
# colony-level interaction analysis (Paper 1, H1a).
SINGLE_COLONY: list[str] = [
    "Camponotus_nigroaeneus",
    "Crematogaster_laeviceps",
    "Iridomyrmex_notialis",
    "Myrmecia_piliventris",
]

# ---------------------------------------------------------------------------
# Temporal overlap subset (Paper 3, H1c)
# ---------------------------------------------------------------------------

# Species for which at least two colonies have overlapping observation
# windows, enabling cross-correlation of mortality with temperature.
# (12 of 18 species; maximum overlap duration in parentheses.)
TEMPORAL_OVERLAP: list[str] = [
    "Chelaner_cinctum",              # 352 d
    "Meranoplus_fenestratus",        # 113 d
    "Myrmecia_pyriformis",           # 106 d
    "Camponotus_consobrinusus",      # 105 d
    "Rhytidoponera_victoriae",       #  89 d
    "Camponotus_claripesA",          #  78 d
    "Anonychomyrma_nitidiceps",      #  75 d
    "Rhytidoponera_metallica",       #  74 d
    "Melophorus_turneri",            #  62 d
    "Papyrius_A",                    #  51 d
    "Iridomyrmex_septentrionalis",   #  44 d
    "Rhytidoponera_tasmaniensis",    #  41 d
]

# ---------------------------------------------------------------------------
# Species-level reference values (Appendix B of GUIA_MESTRE_pipeline.md)
# ---------------------------------------------------------------------------

# log10 body mass (mg), averaged across cohorts.
# Used for quick lookups without loading the full CSV.
SPECIES_BODY_SIZE: dict[str, float] = {
    "Myrmecia_pyriformis":          +1.21,
    "Myrmecia_piliventris":         +0.98,
    "Camponotus_consobrinusus":     +0.94,
    "Rhytidoponera_metallica":      +0.66,
    "Rhytidoponera_tasmaniensis":   +0.37,
    "Camponotus_claripesA":         +0.33,
    "Meranoplus_fenestratus":       +0.09,
    "Camponotus_nigroaeneus":       -0.09,
    "Rhytidoponera_victoriae":      -0.18,
    "Anonychomyrma_nitidiceps":     -0.33,
    "Crematogaster_laeviceps":      -0.45,
    "Iridomyrmex_septentrionalis":  -0.59,
    "Iridomyrmex_splendens":        -0.61,
    "Chelaner_cinctum":             -0.68,
    "Meranoplus_d":                 -0.71,
    "Melophorus_turneri":           -0.81,
    "Papyrius_A":                   -0.89,
    "Iridomyrmex_notialis":         -0.95,
}

# ---------------------------------------------------------------------------
# Colour palette — one colour per subfamily
# (matplotlib-compatible hex strings)
# ---------------------------------------------------------------------------

SUBFAMILY_PALETTE: dict[str, str] = {
    "Myrmeciinae":    "#E07B39",   # amber
    "Ectatomminae":   "#5B8DB8",   # steel blue
    "Formicinae":     "#6AB187",   # sage green
    "Myrmicinae":     "#9B59B6",   # purple
    "Dolichoderinae": "#C0392B",   # crimson
}
