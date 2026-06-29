"""power_analysis.py
-------------------
Monte Carlo (simulation-based) and analytical power analysis for the five
key statistical tests in paperA.

For each test we estimate:
  (a) power across a grid of effect sizes          → a_power_analysis.csv
  (b) minimum detectable effect at 80% / 50% power → a_power_analysis_mde.csv
      (interpolated from the grid; no extra simulations needed)

Tests
-----
T1 — Spearman rho_lab vs log10(body mass)       N=18 species, two-tailed
T2 — Kruskal-Wallis rho_lab by circadian niche  8 matinal / 5 diurnal / 5 crepuscular
T3 — PGLS Ectatomminae thermal coeff (proxy)    N=14 species: 3 Ectatomm vs 11 others
T4 — Cox size*temperature interaction            analytical, SE from paper 95% CI
T5 — Cox body-size main effect                  analytical, SE from paper 95% CI
"""

import numpy as np
from scipy import stats
from scipy.stats import spearmanr, kruskal
import pandas as pd
from pathlib import Path

RNG   = np.random.default_rng(42)
N_SIM = 3_000   # per grid point; ~60 s total
ALPHA = 0.05


# ── analytical helper ─────────────────────────────────────────────────────────

def wald_power(log_hr_true: float, se: float, alpha: float = ALPHA) -> float:
    """Two-sided Wald-test power for a Cox coefficient (analytical)."""
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    z      = abs(log_hr_true) / se
    return float(stats.norm.cdf(z - z_crit))


def mde_from_grid(grid_values, grid_powers, target: float) -> float:
    """Linearly interpolate MDE from a power grid."""
    arr_v = np.array(grid_values)
    arr_p = np.array(grid_powers)
    idx   = np.searchsorted(arr_p, target)
    if idx == 0:
        return float(arr_v[0])
    if idx >= len(arr_p):
        return float(arr_v[-1])
    # linear interpolation
    p0, p1 = arr_p[idx - 1], arr_p[idx]
    v0, v1 = arr_v[idx - 1], arr_v[idx]
    return float(v0 + (v1 - v0) * (target - p0) / (p1 - p0))


# ── T1: Spearman rho_lab ~ log10(body mass), N=18 ────────────────────────────

def sim_spearman(abs_rho: float, n: int = 18) -> float:
    """Simulated two-tailed Spearman power at true |rho|."""
    rho_true = -abs_rho  # negative correlation (larger body → lower rho_lab)
    cov   = [[1.0, rho_true], [rho_true, 1.0]]
    count = 0
    for _ in range(N_SIM):
        xy   = RNG.multivariate_normal([0, 0], cov, size=n)
        _, p = spearmanr(xy[:, 0], xy[:, 1])
        count += int(p < ALPHA)
    return count / N_SIM


# ── T2: Kruskal-Wallis rho_lab, niche groups 8/5/5 ───────────────────────────
# Observed effect size: KW H=9.35, N=18, k=3
#   eta-squared = (H - k + 1) / (N - k) = 7.35 / 15 = 0.49
#   Cohen's f   = sqrt(eta2 / (1 - eta2)) = sqrt(0.49/0.51) ≈ 0.98
# We shift the matinal group and hold diurnal/crepuscular at baseline=0.
_NICHE_N = (8, 5, 5)

def sim_kw(cohens_f: float, n_groups: tuple = _NICHE_N) -> float:
    """Simulated KW power. Matinal group shifted by f*sigma; others at 0."""
    n_mat, n_diu, n_crep = n_groups
    count = 0
    for _ in range(N_SIM):
        g1 = RNG.normal(cohens_f, 1.0, n_mat)
        g2 = RNG.normal(0.0,     1.0, n_diu)
        g3 = RNG.normal(0.0,     1.0, n_crep)
        _, p = kruskal(g1, g2, g3)
        count += int(p < ALPHA)
    return count / N_SIM


# ── T3: PGLS Ectatomminae proxy (N=14: 3 ect vs 11), λ≈0 → OLS ───────────────

def sim_pgls_ect(cohens_d: float, n_ect: int = 3, n_oth: int = 11) -> float:
    """Simulated one-sided t-test power (H1: Ectatomminae thermal coeff > others)."""
    count = 0
    for _ in range(N_SIM):
        ect = RNG.normal(cohens_d, 1.0, n_ect)
        oth = RNG.normal(0.0,     1.0, n_oth)
        _, p = stats.ttest_ind(ect, oth, alternative='greater')
        count += int(p < ALPHA)
    return count / N_SIM


# ── Build results table ───────────────────────────────────────────────────────

rows = []

# T1 — Spearman  (densely spaced for accurate MDE interpolation)
t1_grid = np.array([0.00, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85])
print("Running T1 Spearman (N=18) …")
t1_pwr = []
for rho in t1_grid:
    pw = sim_spearman(rho)
    t1_pwr.append(pw)
    rows.append(dict(test="T1_Spearman_N18",
                     parameter=f"|rho|={rho:.2f}", value=float(rho),
                     power=round(pw, 3)))
    print(f"  |rho|={rho:.2f}  power={pw:.3f}")

# T2 — Kruskal-Wallis (8/5/5)
t2_grid = np.array([0.0, 0.30, 0.50, 0.70, 0.98, 1.20, 1.50])
print("\nRunning T2 KW (8/5/5) …")
t2_pwr = []
for f in t2_grid:
    pw = sim_kw(f)
    t2_pwr.append(pw)
    obs = " [observed ≈]" if abs(f - 0.98) < 0.01 else ""
    rows.append(dict(test="T2_KW_8_5_5",
                     parameter=f"f={f:.2f}{obs}", value=float(f),
                     power=round(pw, 3)))
    print(f"  f={f:.2f}  power={pw:.3f}")

# T3 — PGLS Ectatomminae proxy (3 vs 11)
t3_grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
print("\nRunning T3 PGLS-proxy (3 vs 11) …")
t3_pwr = []
for d in t3_grid:
    pw = sim_pgls_ect(d)
    t3_pwr.append(pw)
    rows.append(dict(test="T3_PGLS_Ect_3v11",
                     parameter=f"d={d:.1f}", value=float(d),
                     power=round(pw, 3)))
    print(f"  d={d:.1f}  power={pw:.3f}")

# T4 — Cox interaction  (analytical; SE from CI [0.98,1.03] in paper)
# log(1.03) - log(0.98) = 0.0499; SE = 0.0499 / (2*1.96) = 0.01273
SE_INT = 0.01273
t4_grid_hr = np.array([1.01, 1.02, 1.03, 1.05, 1.08, 1.10, 1.15, 1.20])
print("\nRunning T4 Cox interaction (analytical) …")
t4_pwr = []
for hr in t4_grid_hr:
    pw = wald_power(np.log(hr), SE_INT)
    t4_pwr.append(pw)
    rows.append(dict(test="T4_Cox_interaction_N2363",
                     parameter=f"HR={hr:.2f}", value=float(hr),
                     power=round(pw, 3)))
    print(f"  HR={hr:.2f}  power={pw:.3f}")

# T5 — Cox body-size  (analytical; SE from CI [0.5212, 0.8656] in paper)
# (log(0.8656) - log(0.5212)) / (2*1.96) = 0.5075/3.92 = 0.1295
SE_BS = 0.1295
t5_grid_hr = np.array([0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.67, 0.60, 0.50])
print("\nRunning T5 Cox body-size (analytical) …")
t5_pwr = []
for hr in t5_grid_hr:
    pw = wald_power(np.log(hr), SE_BS)
    t5_pwr.append(pw)
    rows.append(dict(test="T5_Cox_bodysize_N2363",
                     parameter=f"HR={hr:.2f}", value=float(hr),
                     power=round(pw, 3)))
    print(f"  HR={hr:.2f}  power={pw:.3f}")

df = pd.DataFrame(rows)
df["power_pct"] = (df["power"] * 100).round(1)

# ── MDE from grid (interpolation) ────────────────────────────────────────────

mde_rows = []

# T1: MDE |rho| for 80% and 50% power
mde_t1_80 = mde_from_grid(t1_grid, t1_pwr, 0.80)
mde_t1_50 = mde_from_grid(t1_grid, t1_pwr, 0.50)
mde_rows += [
    dict(test="T1_Spearman_N18", metric="MDE_|rho|_80pct", value=round(mde_t1_80, 2)),
    dict(test="T1_Spearman_N18", metric="MDE_|rho|_50pct", value=round(mde_t1_50, 2)),
    dict(test="T1_Spearman_N18", metric="power_at_observed_rho0.25", value=round(t1_pwr[2], 3)),
]

# T2: MDE Cohen's f for 80% and 50% power
mde_t2_80 = mde_from_grid(t2_grid, t2_pwr, 0.80)
mde_t2_50 = mde_from_grid(t2_grid, t2_pwr, 0.50)
mde_rows += [
    dict(test="T2_KW_8_5_5", metric="MDE_f_80pct", value=round(mde_t2_80, 2)),
    dict(test="T2_KW_8_5_5", metric="MDE_f_50pct", value=round(mde_t2_50, 2)),
    dict(test="T2_KW_8_5_5", metric="power_at_observed_f0.98", value=round(t2_pwr[4], 3)),
]

# T3: MDE Cohen's d for 80% and 50% power (one-sided)
mde_t3_80 = mde_from_grid(t3_grid, t3_pwr, 0.80)
mde_t3_50 = mde_from_grid(t3_grid, t3_pwr, 0.50)
mde_rows += [
    dict(test="T3_PGLS_Ect_3v11", metric="MDE_d_80pct", value=round(mde_t3_80, 2)),
    dict(test="T3_PGLS_Ect_3v11", metric="MDE_d_50pct", value=round(mde_t3_50, 2)),
]

# T4: MDE HR for 80% and 50% power (analytical)
# Binary-search is cheap for analytical
from scipy.optimize import brentq
mde_t4_80 = brentq(lambda hr: wald_power(np.log(hr), SE_INT) - 0.80, 1.001, 1.30)
mde_t4_50 = brentq(lambda hr: wald_power(np.log(hr), SE_INT) - 0.50, 1.001, 1.30)
mde_rows += [
    dict(test="T4_Cox_interaction_N2363", metric="MDE_HR_80pct",   value=round(mde_t4_80, 3)),
    dict(test="T4_Cox_interaction_N2363", metric="MDE_HR_50pct",   value=round(mde_t4_50, 3)),
    dict(test="T4_Cox_interaction_N2363", metric="power_at_HR1.00_observed", value=0.05),
]

# T5: power at observed HR=0.67 and MDE
pw_t5_obs  = wald_power(np.log(0.67), SE_BS)
mde_t5_80  = brentq(lambda hr: wald_power(np.log(hr), SE_BS) - 0.80, 0.50, 0.9999)
mde_rows += [
    dict(test="T5_Cox_bodysize_N2363", metric="power_at_HR0.67_observed", value=round(pw_t5_obs, 3)),
    dict(test="T5_Cox_bodysize_N2363", metric="MDE_HR_80pct",             value=round(mde_t5_80, 3)),
]

mde_df = pd.DataFrame(mde_rows)

# ── Save outputs ──────────────────────────────────────────────────────────────

OUT = Path(__file__).resolve().parents[3] / "outputs" / "paperA" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

out_csv  = OUT / "a_power_analysis.csv"
mde_out  = OUT / "a_power_analysis_mde.csv"
df.to_csv(out_csv,  index=False)
mde_df.to_csv(mde_out, index=False)

# ── Print summary ─────────────────────────────────────────────────────────────

print("\n")
print("=" * 55)
print("  POWER ANALYSIS RESULTS")
print("=" * 55)
for test_id in df["test"].unique():
    sub = df[df["test"] == test_id][["parameter", "power_pct"]]
    print(f"\n--- {test_id} ---")
    print(sub.to_string(index=False))

print("\n")
print("=" * 55)
print("  MINIMUM DETECTABLE EFFECTS")
print("=" * 55)
print(mde_df.to_string(index=False))

print(f"\nOutputs saved to:\n  {out_csv}\n  {mde_out}")
