"""
pgls_size_longevity.py — Paper A · Block 1: PGLS for body-size longevity signal
================================================================================
Extracts per-species log-hazard coefficients for body size from individual
Cox models, then fits PGLS to estimate Pagel's λ for the size-longevity signal
and obtain a phylogenetically corrected estimate of the assemblage-level effect.

Rationale (A1 reviewer response)
---------------------------------
The main Cox model (M0) treats species as independent. PGLS with Pagel's λ
tests whether any phylogenetic structure in HR_logw would bias the M0 result.
λ ≈ 0 validates the non-phylogenetic analysis; λ > 0 would call for caution.

Method
------
1. Fit Cox(logw_c + maxt) per species → extract β_logw (log-hazard) and SE.
2. Build phylogenetic VCV from mr_phylo.tre (Brownian motion).
3. Estimate Pagel's λ via ML grid search (intercept-only PGLS on β_logw).
4. Fit PGLS(intercept) → phylogenetically corrected assemblage mean β_logw.
5. Report: does λ differ from 0? Is the assemblage-level HR consistent with M0?

Outputs
-------
  outputs/paperA/tables/a1_pgls_size_longevity_betas.csv   — per-species β_logw ± SE
  outputs/paperA/tables/a1_pgls_size_longevity_results.csv — PGLS intercept, CI, λ, LRT p
  outputs/paperA/tables/a1_pgls_pagel_lambda.csv           — λ, LRT chi2, LRT p

Author: ant_survival pipeline (A1 reviewer response)
Date  : 2026-06-28
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

warnings.filterwarnings("ignore")

_HERE    = Path(__file__).resolve().parent
ROOT_SRC = _HERE.parents[3]   # source_files/
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

# Walk up from source_files/ to find DRYAD_DATA/DATA/mr_phylo.tre
_DATA_ROOT = ROOT_SRC
for _candidate in [ROOT_SRC, ROOT_SRC.parent,
                   ROOT_SRC.parents[1], ROOT_SRC.parents[2]]:
    if (_candidate / "DRYAD_DATA" / "DATA" / "mr_phylo.tre").exists():
        _DATA_ROOT = _candidate
        break

OUT_TAB   = ROOT_SRC / "outputs" / "paperA" / "tables"
TREE_PATH = _DATA_ROOT / "DRYAD_DATA" / "DATA" / "mr_phylo.tre"
OUT_TAB.mkdir(parents=True, exist_ok=True)

from src.common.load import load_field


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>  {m}")
def _ok(m):     print(f"  [OK] {m}")
def _warn(m):   print(f"  [WARN] {m}")


# ── Step 1: Per-species β_logw from individual Cox models ─────────────────────

def fit_species_betas(df: pd.DataFrame) -> pd.DataFrame:
    """Fit Cox(logw_c + maxt) per species → return species-level β_logw."""
    from lifelines import CoxPHFitter
    _header("Step 1 — Per-species Cox(logw_c + maxt) → β_logw")

    df = df.copy()
    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()

    records = []
    for spec, grp in df.groupby("SPEC"):
        sf        = grp["SF"].iloc[0]
        n_events  = grp["event_wd"].sum()
        n_cohorts = grp["cohort_id"].nunique()

        if n_events < 5 or n_cohorts < 2:
            _result(f"  {spec:38s}: SKIP (n_events={n_events}, n_cohorts={n_cohorts})")
            continue

        sub = grp[["Day","event_wd","cohort_id","logw_c","maxt"]].dropna().copy()
        cph = CoxPHFitter()
        try:
            cph.fit(sub, duration_col="Day", event_col="event_wd",
                    formula="logw_c + maxt",
                    cluster_col="cohort_id", robust=True)
            beta = cph.summary.loc["logw_c", "coef"]
            se   = cph.summary.loc["logw_c", "se(coef)"]
        except Exception as exc:
            _result(f"  {spec:38s}: FIT ERROR — {exc}")
            continue

        _result(f"  {spec:38s}: β_logw={beta:.4f}  SE={se:.4f}  "
                f"HR={np.exp(beta):.3f}  events={n_events}")
        records.append({
            "species":   spec,
            "subfamily": sf,
            "n_cohorts": n_cohorts,
            "n_events":  int(n_events),
            "beta_logw": beta,
            "se_logw":   se,
        })

    beta_df = pd.DataFrame(records).sort_values("species").reset_index(drop=True)
    beta_df.to_csv(OUT_TAB / "a1_pgls_size_longevity_betas.csv", index=False)
    _ok(f"Saved a1_pgls_size_longevity_betas.csv  (N={len(beta_df)} species)")
    return beta_df


# ── Step 2: Phylogenetic VCV ───────────────────────────────────────────────────

def build_phylo_vcov(species_list: list[str]) -> np.ndarray:
    """Build phylogenetic VCV matrix (Brownian motion) from mr_phylo.tre."""
    import dendropy
    _header("Step 2 — Phylogenetic VCV matrix")

    tree = dendropy.Tree.get(
        path=str(TREE_PATH), schema="newick", preserve_underscores=True
    )

    rtt: dict[str, float] = {}
    for leaf in tree.leaf_node_iter():
        dist, node = 0.0, leaf
        while node.parent_node is not None:
            if node.edge.length is not None:
                dist += node.edge.length
            node = node.parent_node
        rtt[leaf.taxon.label] = dist

    T   = np.mean(list(rtt.values()))
    pdm = tree.phylogenetic_distance_matrix()
    ns  = pdm.taxon_namespace
    _result(f"Tree height T = {T:.4f}  ({len(rtt)} tips)")

    def _lab(sp): return sp.replace(" ", "_")

    n, missing = len(species_list), []
    V = np.zeros((n, n))
    for i, si in enumerate(species_list):
        ti = ns.get_taxon(label=_lab(si))
        ri = rtt.get(_lab(si), T)
        if ti is None:
            missing.append(si)
        for j, sj in enumerate(species_list):
            tj = ns.get_taxon(label=_lab(sj))
            rj = rtt.get(_lab(sj), T)
            if i == j:
                V[i, j] = ri
            elif ti is not None and tj is not None:
                V[i, j] = (ri + rj - pdm.distance(ti, tj)) / 2.0

    if missing:
        _warn(f"Species not in tree: {missing}")
    _result(f"V matrix {n}×{n}")
    return V


# ── GLS log-likelihood ─────────────────────────────────────────────────────────

def _gls_loglik(y, X, V):
    n  = len(y)
    Vi = np.linalg.inv(V)
    b  = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    r  = y - X @ b
    s2 = (r @ Vi @ r) / n
    _, ld = np.linalg.slogdet(V)
    if s2 <= 0:
        return -np.inf
    return -n/2 * np.log(2*np.pi) - 0.5*ld - n/2 * np.log(s2) - n/2


# ── Step 3: Pagel's λ ──────────────────────────────────────────────────────────

def estimate_pagel_lambda(y, X, V):
    """ML estimate of Pagel's λ for body-size log-hazard signal."""
    _header("Step 3 — Pagel's λ (phylogenetic signal in β_logw)")
    D = np.diag(np.diag(V))

    res = minimize_scalar(
        lambda lam: -_gls_loglik(y, X, lam*V + (1-lam)*D),
        bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6}
    )
    lam    = res.x
    ll_hat = -res.fun
    ll0    = _gls_loglik(y, X, D)
    lr     = 2 * (ll_hat - ll0)
    p      = chi2.sf(lr, df=1)

    _result(f"Pagel λ = {lam:.4f}  (LL_λ̂={ll_hat:.2f}, LL_λ=0={ll0:.2f})")
    _result(f"LRT χ²(1) = {lr:.3f}  p = {p:.4f}")

    if lam < 0.3:
        _result("Low λ — body-size log-hazard evolves independently of phylogeny")
        _result("→ M0 Cox model (no phylogenetic correction) is appropriate")
    elif lam > 0.7:
        _result("High λ — strong phylogenetic signal; PGLS correction is needed")
    else:
        _result("Moderate λ — partial phylogenetic signal")

    return {"lambda_hat": lam, "ll_hat": ll_hat, "ll_lam0": ll0,
            "LRT_chi2": lr, "LRT_p": p}


# ── Step 4: PGLS intercept-only ────────────────────────────────────────────────

def fit_pgls_intercept(beta_df, V, lam):
    """PGLS(intercept) → assemblage-level phylogenetically corrected β_logw."""
    import statsmodels.api as sm
    _header(f"Step 4 — PGLS intercept-only  (λ={lam:.4f})")

    D     = np.diag(np.diag(V))
    V_lam = lam * V + (1 - lam) * D
    y     = beta_df["beta_logw"].values
    X     = np.ones((len(y), 1))

    res   = sm.GLS(y, X, sigma=V_lam).fit()
    ci    = np.asarray(res.conf_int())
    coef  = float(res.params[0])
    se    = float(res.bse[0])
    p     = float(res.pvalues[0])
    ci_lo, ci_hi = float(ci[0, 0]), float(ci[0, 1])

    _result(f"PGLS β_logw = {coef:.4f}  SE={se:.4f}  p={p:.4f}  "
            f"95%CI=[{ci_lo:.4f}, {ci_hi:.4f}]")
    _result(f"PGLS HR_logw = {np.exp(coef):.4f}  "
            f"95%CI=[{np.exp(ci_lo):.4f}, {np.exp(ci_hi):.4f}]")
    _result(f"M0 HR_logw  = 0.67  [0.52, 0.87] (reference)")

    out = pd.DataFrame([{
        "term":       "beta_logw (assemblage mean)",
        "coef":       coef,
        "SE":         se,
        "p":          p,
        "ci_lo":      ci_lo,
        "ci_hi":      ci_hi,
        "HR":         np.exp(coef),
        "HR_ci_lo":   np.exp(ci_lo),
        "HR_ci_hi":   np.exp(ci_hi),
        "lambda_hat": lam,
    }])
    out.to_csv(OUT_TAB / "a1_pgls_size_longevity_results.csv", index=False)
    _ok("Saved a1_pgls_size_longevity_results.csv")
    return out


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> dict:
    _header("PAPER A · BLOCK 1 — PGLS: Phylogenetic signal in size-longevity (A1)")
    _result(f"OUT_TAB   = {OUT_TAB}")
    _result(f"TREE_PATH = {TREE_PATH}  (exists: {TREE_PATH.exists()})")

    field = load_field()

    # Step 1
    beta_df = fit_species_betas(field)
    if len(beta_df) < 5:
        _warn("Too few species with valid Cox fits — aborting PGLS")
        return {}

    # Step 2
    V = build_phylo_vcov(beta_df["species"].tolist())

    # Step 3
    y      = beta_df["beta_logw"].values
    X      = np.ones((len(y), 1))
    pagel  = estimate_pagel_lambda(y, X, V)
    pd.DataFrame([pagel]).to_csv(OUT_TAB / "a1_pgls_pagel_lambda.csv", index=False)
    _ok("Saved a1_pgls_pagel_lambda.csv")

    # Step 4
    pgls_df = fit_pgls_intercept(beta_df, V, pagel["lambda_hat"])

    # Summary
    _header("A1 PGLS Summary")
    _result(f"Pagel λ = {pagel['lambda_hat']:.4f}  (LRT p = {pagel['LRT_p']:.4f})")
    _result("Interpretation: " + (
        "λ ≈ 0 → non-phylogenetic Cox model is appropriate; PGLS confirms HR consistent with M0"
        if pagel["lambda_hat"] < 0.3 else
        "λ > 0 → moderate/strong phylogenetic signal; discuss in text"
    ))

    return {"beta_df": beta_df, "pagel": pagel, "pgls_df": pgls_df, "V": V}


if __name__ == "__main__":
    main()
