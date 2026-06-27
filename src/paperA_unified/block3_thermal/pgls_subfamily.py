"""
block3_thermal/pgls_subfamily.py  —  Paper A · Bloco 3 · G3
============================================================
M1-B: PGLS correction for H9 (subfamily × thermal sensitivity).

Tests whether the Ectatomminae thermal vulnerability signal survives
phylogenetic non-independence correction.

Method
------
1. Fit a per-species Cox(logw_c + maxt) → extract β_maxt for each species.
2. Build phylogenetic variance-covariance matrix V from mr_phylo.tre
   (ultrametric tree; V[i,j] = T − D[i,j]/2).
3. Fit PGLS (GLS with V) to test: β_maxt ~ subfamily (5 levels).
4. Estimate Pagel's λ (phylogenetic signal in β_maxt) via ML grid search.
5. Report: does Ectatomminae coefficient survive PGLS?

All 18 species are in the tree (Papyrius A = Papyrius_A).

Outputs
-------
  a3_m1b_pgls_species_betas.csv   — per-species β_maxt ± SE
  a3_m1b_pgls_results.csv         — PGLS subfamily coefficients
  a3_m1b_pagel_lambda.csv         — Pagel's λ, log-likelihoods
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.common.load import load_field
from src.common.viz import save_fig

OUT_TAB = ROOT / "outputs" / "paperA" / "tables"
OUT_FIG = ROOT / "outputs" / "paperA" / "figures" / "block3"
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

TREE_PATH = ROOT / "DRYAD_DATA" / "DATA" / "mr_phylo.tre"

SF_PALETTE = {
    "Dolichoderinae": "#e53935", "Ectatomminae": "#8e24aa",
    "Formicinae": "#f57c00",     "Myrmeciinae": "#039be5",
    "Myrmicinae": "#43a047",
}


def _header(t): print(f"\n{'='*60}\n  {t}\n{'='*60}")
def _result(m): print(f"  >>>   {m}")
def _ok(m):     print(f"  [OK]  {m}")


# ── Step 1: Per-species β_maxt from individual Cox models ─────────────────────

def fit_species_betas(df: pd.DataFrame) -> pd.DataFrame:
    """Fit Cox(logw_c + maxt) per species → return species-level β_maxt."""
    from lifelines import CoxPHFitter
    _header("Step 1 — Per-species Cox(logw_c + maxt) → β_maxt")

    df = df.copy()
    df["logw_c"] = df["logw_mass"] - df["logw_mass"].mean()

    records = []
    for spec, grp in df.groupby("SPEC"):
        grp = grp.copy()
        sf = grp["SF"].iloc[0]
        n_events = grp["event_wd"].sum()
        n_cohorts = grp["cohort_id"].nunique()

        if n_events < 5 or n_cohorts < 2:
            _result(f"  {spec:30s}: SKIP (n_events={n_events}, n_cohorts={n_cohorts})")
            continue

        sub = grp[["Day", "event_wd", "cohort_id", "logw_c", "maxt"]].dropna().copy()
        cph = CoxPHFitter()
        try:
            cph.fit(sub, duration_col="Day", event_col="event_wd",
                    formula="logw_c + maxt",
                    cluster_col="cohort_id", robust=True)
            beta = cph.summary.loc["maxt", "coef"]
            se   = cph.summary.loc["maxt", "se(coef)"]
        except Exception as exc:
            _result(f"  {spec:30s}: FIT ERROR — {exc}")
            continue

        _result(f"  {spec:30s}: β_maxt={beta:.4f}  SE={se:.4f}  "
                f"n_cohorts={n_cohorts}  events={n_events}")
        records.append({
            "species":    spec,
            "subfamily":  sf,
            "n_cohorts":  n_cohorts,
            "n_events":   int(n_events),
            "beta_maxt":  beta,
            "se_maxt":    se,
        })

    beta_df = pd.DataFrame(records).sort_values("species").reset_index(drop=True)
    beta_df.to_csv(OUT_TAB / "a3_m1b_pgls_species_betas.csv", index=False)
    _ok(f"Saved a3_m1b_pgls_species_betas.csv  (N={len(beta_df)} species)")
    return beta_df


# ── Step 2: Phylogenetic VCV matrix ───────────────────────────────────────────

def build_phylo_vcov(species_list: list[str]) -> np.ndarray:
    """Build phylogenetic variance-covariance matrix (Brownian motion).

    Uses the ultrametric mr_phylo.tre tree.
    V[i,j] = T - D[i,j]/2  where T=root-to-tip, D=patristic distance.
    Species not in tree get V[i,i]=T, V[i,j]=0.
    """
    import dendropy
    _header("Step 2 — Phylogenetic variance-covariance matrix")

    tree = dendropy.Tree.get(
        path=str(TREE_PATH), schema="newick", preserve_underscores=True
    )

    # Root-to-tip distance (ultrametric: same for all)
    rtt: dict[str, float] = {}
    for leaf in tree.leaf_node_iter():
        dist = 0.0
        node = leaf
        while node.parent_node is not None:
            if node.edge.length is not None:
                dist += node.edge.length
            node = node.parent_node
        label = leaf.taxon.label  # underscore format
        rtt[label] = dist

    T = np.mean(list(rtt.values()))
    _result(f"Tree height T = {T:.4f} Myr  (N tips = {len(rtt)})")

    # Patristic distance matrix from dendropy
    pdm = tree.phylogenetic_distance_matrix()
    taxon_ns = pdm.taxon_namespace

    def _tree_label(sp: str) -> str:
        return sp.replace(" ", "_")

    n = len(species_list)
    V = np.zeros((n, n))

    for i, sp_i in enumerate(species_list):
        lab_i = _tree_label(sp_i)
        ti    = taxon_ns.get_taxon(label=lab_i)
        rtt_i = rtt.get(lab_i, T)

        for j, sp_j in enumerate(species_list):
            lab_j = _tree_label(sp_j)
            tj    = taxon_ns.get_taxon(label=lab_j)
            rtt_j = rtt.get(lab_j, T)

            if i == j:
                V[i, j] = rtt_i
            elif ti is not None and tj is not None:
                d_ij   = pdm.distance(ti, tj)
                V[i, j] = (rtt_i + rtt_j - d_ij) / 2.0
            else:
                V[i, j] = 0.0  # unrelated if not in tree

    _result(f"V matrix  {n}×{n}  min_off_diag={V[V!=np.diag(V)].min():.4f}  "
            f"max_off_diag={V[V!=np.diag(V)].max():.4f}")
    return V


# ── Helper: GLS log-likelihood ─────────────────────────────────────────────────

def _gls_loglik(y: np.ndarray, X: np.ndarray, V: np.ndarray) -> float:
    """Log-likelihood of GLS model y = Xβ + ε, ε ~ N(0, σ²V)."""
    n = len(y)
    Vi   = np.linalg.inv(V)
    beta = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    resid = y - X @ beta
    sigma2 = (resid @ Vi @ resid) / n
    sign, logdetV = np.linalg.slogdet(V)
    if sign <= 0 or sigma2 <= 0:
        return -np.inf
    return (-n/2 * np.log(2 * np.pi) - 0.5 * logdetV
            - n/2 * np.log(sigma2) - n/2)


# ── Step 3: Pagel's λ via ML ───────────────────────────────────────────────────

def estimate_pagel_lambda(y: np.ndarray, X: np.ndarray,
                          V: np.ndarray) -> dict:
    """Estimate Pagel's λ via maximum-likelihood grid search."""
    _header("Step 3 — Pagel's λ (phylogenetic signal in β_maxt)")
    T_diag = np.diag(V)
    D = np.diag(T_diag)

    def neg_ll(lam: float) -> float:
        V_lam = lam * V + (1 - lam) * D
        return -_gls_loglik(y, X, V_lam)

    res = minimize_scalar(neg_ll, bounds=(0.0, 1.0), method="bounded",
                          options={"xatol": 1e-6})
    lam_hat = res.x
    ll_hat  = -res.fun
    ll_lam0 = _gls_loglik(y, X, D)           # λ=0: star phylogeny
    ll_lam1 = _gls_loglik(y, X, V)           # λ=1: full BM

    # LRT: λ_hat vs λ=0
    from scipy.stats import chi2
    lr_stat = 2 * (ll_hat - ll_lam0)
    p_val   = chi2.sf(lr_stat, df=1)

    _result(f"Pagel's λ = {lam_hat:.4f}  (LL_λ̂={ll_hat:.2f}, LL_λ=0={ll_lam0:.2f})")
    _result(f"LRT χ²(1) = {lr_stat:.3f}  p = {p_val:.4f}")
    if lam_hat < 0.3:
        _result("⬜ Low λ → trait evolves independently of phylogeny")
    elif lam_hat > 0.7:
        _result("✅ High λ → strong phylogenetic signal in thermal sensitivity")
    else:
        _result("🔶 Moderate λ → partial phylogenetic signal")

    return {
        "lambda_hat": lam_hat,
        "ll_lambda_hat": ll_hat,
        "ll_lambda_0":   ll_lam0,
        "ll_lambda_1":   ll_lam1,
        "LRT_chi2": lr_stat,
        "LRT_p":    p_val,
    }


# ── Step 4: PGLS — β_maxt ~ subfamily ─────────────────────────────────────────

def fit_pgls(beta_df: pd.DataFrame, V: np.ndarray,
             lambda_hat: float) -> pd.DataFrame:
    """Run PGLS: β_maxt ~ subfamily, using V scaled by Pagel's λ."""
    import statsmodels.api as sm
    _header(f"Step 4 — PGLS: β_maxt ~ subfamily  (λ={lambda_hat:.4f})")

    y    = beta_df["beta_maxt"].values
    sfs  = sorted(beta_df["subfamily"].unique())
    ref  = "Dolichoderinae"
    sfs_other = [s for s in sfs if s != ref]

    # Design matrix
    X = np.column_stack(
        [np.ones(len(y))] +
        [(beta_df["subfamily"] == sf).astype(float).values for sf in sfs_other]
    )
    col_names = ["intercept"] + sfs_other

    # Scale V by λ
    T_diag = np.diag(np.diag(V))
    V_lam  = lambda_hat * V + (1 - lambda_hat) * T_diag

    # GLS
    gls_model = sm.GLS(y, X, sigma=V_lam)
    res = gls_model.fit()

    rows = []
    for name, coef, se, tval, pval in zip(
            col_names, res.params, res.bse, res.tvalues, res.pvalues):
        ci_lo, ci_hi = res.conf_int().loc[name] if hasattr(res.conf_int(), 'loc') \
                       else (coef - 1.96*se, coef + 1.96*se)
        _result(f"  {name:20s}: coef={coef:.4f}  SE={se:.4f}  t={tval:.3f}  p={pval:.4f}"
                + ("  ✱" if pval < 0.05 else ""))
        rows.append({
            "term":     name,
            "coef":     coef,
            "SE":       se,
            "t":        tval,
            "p":        pval,
            "ci_lo":    coef - 1.96*se,
            "ci_hi":    coef + 1.96*se,
            "ref_SF":   ref,
        })

    # Overall F-test for subfamily
    n, k = len(y), len(sfs_other)
    Vi    = np.linalg.inv(V_lam)
    beta  = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    resid = y - X @ beta
    sigma2 = (resid @ Vi @ resid) / (n - k - 1)
    # Restricted model (intercept only)
    X0 = np.ones((n, 1))
    beta0  = np.linalg.solve(X0.T @ Vi @ X0, X0.T @ Vi @ y)
    resid0 = y - X0 @ beta0
    ssh_full = resid @ Vi @ resid
    ssh_null = resid0 @ Vi @ resid0
    if sigma2 > 0:
        F_stat = ((ssh_null - ssh_full) / k) / sigma2
        p_F    = 1 - f_dist.cdf(F_stat, dfn=k, dfd=n-k-1)
    else:
        F_stat, p_F = float("nan"), float("nan")
    _result(f"  Joint F({k},{n-k-1}) = {F_stat:.3f}  p = {p_F:.4f}")

    pgls_df = pd.DataFrame(rows)
    pgls_df["joint_F"]  = F_stat
    pgls_df["joint_F_p"] = p_F
    pgls_df.to_csv(OUT_TAB / "a3_m1b_pgls_results.csv", index=False)
    _ok("Saved a3_m1b_pgls_results.csv")
    return pgls_df


# ── Step 5: Comparison plot ────────────────────────────────────────────────────

def plot_species_betas(beta_df: pd.DataFrame, pgls_df: pd.DataFrame) -> None:
    """Fig: per-species β_maxt with subfamily PGLS result highlighted."""
    _header("Step 5 — Figure: per-species β_maxt")

    beta_df = beta_df.sort_values("beta_maxt", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, row in beta_df.iterrows():
        col = SF_PALETTE.get(row["subfamily"], "grey")
        ax.errorbar(row["beta_maxt"], i, xerr=1.96*row["se_maxt"],
                    fmt="o", color=col, ecolor=col, capsize=3, ms=7, lw=1.5)
        ax.text(row["beta_maxt"] + 0.002, i - 0.05,
                row["species"], fontsize=7, color=col, va="center")

    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.set_yticks([]); ax.set_xlabel("β_maxt  (log-hazard / °C)", fontsize=11)
    ax.set_title("Per-species thermal sensitivity (PGLS-corrected for phylogeny)",
                 fontsize=10, loc="left")

    # Legend
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0], marker="o", color=c, label=sf, lw=0)
               for sf, c in SF_PALETTE.items() if sf in beta_df["subfamily"].values]
    ax.legend(handles=handles, title="Subfamily", fontsize=9)

    # Annotate PGLS result for Ectatomminae
    ect_row = pgls_df[pgls_df["term"] == "Ectatomminae"]
    if not ect_row.empty:
        ect_p = ect_row.iloc[0]["p"]
        ax.annotate(f"Ectatomminae PGLS\ncoef={ect_row.iloc[0]['coef']:.3f} p={ect_p:.3f}",
                    xy=(0.97, 0.03), xycoords="axes fraction",
                    ha="right", fontsize=9, color=SF_PALETTE["Ectatomminae"],
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a3_m1b_pgls_species_betas")
    _ok("Saved a3_m1b_pgls_species_betas")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> dict:
    _header("PAPER A · BLOCK 3 · G3 — M1-B: PGLS correction for H9")

    field = load_field()

    # Step 1: per-species betas
    beta_df = fit_species_betas(field)

    # Step 2: phylogenetic VCV
    species_list = beta_df["species"].tolist()
    V = build_phylo_vcov(species_list)

    y = beta_df["beta_maxt"].values
    sfs  = sorted(beta_df["subfamily"].unique())
    ref  = "Dolichoderinae"
    sfs_other = [s for s in sfs if s != ref]
    X = np.column_stack(
        [np.ones(len(y))] +
        [(beta_df["subfamily"] == sf).astype(float).values for sf in sfs_other]
    )

    # Step 3: Pagel's λ
    pagel = estimate_pagel_lambda(y, X, V)
    pd.DataFrame([pagel]).to_csv(OUT_TAB / "a3_m1b_pagel_lambda.csv", index=False)
    _ok("Saved a3_m1b_pagel_lambda.csv")

    # Step 4: PGLS
    pgls_df = fit_pgls(beta_df, V, pagel["lambda_hat"])

    # Step 5: figure
    plot_species_betas(beta_df, pgls_df)

    # Summary
    _header("G3 — PGLS Summary")
    ect = pgls_df[pgls_df["term"] == "Ectatomminae"]
    if not ect.empty:
        coef = ect.iloc[0]["coef"]
        p    = ect.iloc[0]["p"]
        survives = p < 0.05
        _result(f"Ectatomminae PGLS coef={coef:.4f}  p={p:.4f}  "
                + ("✅ SURVIVES phylogenetic correction" if survives
                   else "⚠️  NOT significant after phylogenetic correction"))
    _result(f"Pagel's λ = {pagel['lambda_hat']:.4f}  "
            f"(LRT p={pagel['LRT_p']:.4f})")

    return {
        "beta_df":   beta_df,
        "pgls_df":   pgls_df,
        "pagel":     pagel,
        "V":         V,
    }


if __name__ == "__main__":
    main()
