# Paper A — Verification Checklist

**Source of truth:** `main.tex`  
**How to use:** after running `paperA_pipeline.ipynb` end-to-end, locate each value in the output CSV and compare with the expected value below.

---

## Block 1 — Duration (Cox PH)

### C1 — `cox_body_size.py`
Output: `outputs/paperA/tables/a1_cox_main.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 1 | HR (log body mass) | **0.67** | `logw_mass` row, `HR` col | ☐ |
| 2 | 95% CI HR | **[0.52, 0.87]** | `logw_mass` row, `CI_lower`/`CI_upper` | ☐ |
| 3 | p-value (body size) | **p = 0.002** | `logw_mass` row, `p` col | ☐ |
| 4 | Myrmicinae baseline HR | **0.31** | `SF_Myrmicinae` row | ☐ |
| 5 | Ectatomminae baseline HR | **0.55** | `SF_Ectatomminae` row | ☐ |

Output: `outputs/paperA/tables/a1_model_comparison.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 6 | M0 frailty ΔAIC vs M0 | **+1.6** | `M0_fr` row, `ΔAIC` | ☐ |
| 7 | M2 interaction ΔAIC vs M0 | **−2.5** | `M2` row, `ΔAIC` | ☐ |
| 8 | M2 vs M0_fr LRT p | **p = 0.014** | `M2` row, `LRT_p` | ☐ |

### C2 — `cox_social.py`
Output: `outputs/paperA/tables/a1_cox_social.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 9 | Colony size p-value | **p = 0.60** | colony size row, `p` | ☐ |
| 10 | Foraging rate HR | **0.92** | foraging rate row, `HR` | ☐ |
| 11 | Foraging rate p-value | **p = 0.15** | foraging rate row, `p` | ☐ |

### C3 — `cox_field_vs_lab.py`
Output: `outputs/paperA/tables/a1_field_vs_lab.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 12 | Field amplification factor | **1.28×** (log-hazard scale) | `amplification` col | ☐ |
| 13 | Log-rank p (field vs lab) | **p < 0.001** | `logrank_p` col | ☐ |
| 14 | Spearman ρ (body size vs amplification) | **ρ = 0.41, p = 0.088** | `spearman_rho`, `spearman_p` | ☐ |

### C4 — `cox_body_x_temp.py`
Output: `outputs/paperA/tables/a1_size_x_temp.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 15 | Size × temperature interaction HR | **1.00 [0.98, 1.03]** | interaction row, `HR` | ☐ |
| 16 | Size × temperature p-value | **p = 0.72** | interaction row, `p` | ☐ |
| 17 | Size × temperature ΔAIC vs M0 | **+1.45** | `ΔAIC` col | ☐ |

---

## Block 2 — Trajectory (Weibull AFT)

### D1 — `weibull_lab.py`
Output: `outputs/tables/paper2_weibull_species.csv` (ρ per species)  
Output: `outputs/tables/paper2_weibull_kruskal.csv` (KW test)

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 18 | Mean ρ across species | **1.37** | mean of `rho` col | ☐ |
| 19 | Median ρ across species | **1.27** | median of `rho` col | ☐ |
| 20 | KW H statistic (niche groups) | **H = 9.35** | `H` col in kruskal csv | ☐ |
| 21 | KW p-value (niche groups) | **p = 0.009** | `p` col in kruskal csv | ☐ |
| 22 | Matinal vs crepuscular p | **p = 0.002** | pairwise row | ☐ |
| 23 | Matinal vs diurnal p | **p = 0.09** | pairwise row | ☐ |
| 24 | Spearman ρ (body mass vs ρ) | **ρ = −0.25, p = 0.32** | `spearman_rho`, `spearman_p` | ☐ |
| 25 | *Melophorus turneri* ρ (steepest matinal) | **2.51** | `Melophorus_turneri` row | ☐ |

### D2 — `weibull_field.py`
Output: `outputs/tables/paper2_rho_field.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 26 | Wilcoxon signed-rank Δρ vs 0 | **p < 0.001** | test summary | ☐ |
| 27 | Proportion species with ρ_field > ρ_lab | **17/18** | count in output | ☐ |

### D3 — `peak_niche_r2.py`
Output: `outputs/tables/paper2_coefficients_m3_additive.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 28 | R² improvement adding peak_niche \| body_mass | exploratory — no single target value | — | ☐ |

---

## Block 3 — Thermal Risk

### E1 — `cox_temperature.py`
Output: `outputs/paperA/tables/a3_h7_temperature_main.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 29 | HR per °C (temperature) | **1.036** | `HR_maxt` | ☐ |
| 30 | 95% CI | **[1.016, 1.057]** | `CI_lower`, `CI_upper` | ☐ |
| 31 | p-value | **p < 0.001** | `p` | ☐ |
| 32 | HR per 10°C | **1.423×** | `HR_per_10C` | ☐ |

### E2 — `spline_plateau.py`
Output: `outputs/paperA/tables/a3_davies_table.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 33 | Optimal knot T* | **20°C** | `T_star` col | ☐ |
| 34 | ΔAIC (spline vs linear) | **−38** (reported as −37.71 exact) | `delta_AIC` | ☐ |
| 35 | Davies p-value | **p < 0.001** | `davies_p` | ☐ |
| 36 | Permutations with ΔAIC ≤ −37.71 | **0 of 1,000** | `n_extreme` | ☐ |
| 37 | Permutation median ΔAIC | **−3.06** | `perm_median_dAIC` | ☐ |
| 38 | Permutation 5th–95th pct ΔAIC | **−10.76 to +1.20** | `perm_p5`, `perm_p95` | ☐ |

### E3 — `subfamily_vuln.py`
Output: `outputs/paperA/tables/a3_h9_sf_continuous.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 39 | Joint LRT χ²(4) | **12.0** | `chi2` col | ☐ |
| 40 | Joint LRT p | **p = 0.017** | `p` col | ☐ |
| 41 | Ectatomminae HR_extra per °C | **1.050 [1.01, 1.09]** | Ectatomminae row | ☐ |
| 42 | Ectatomminae p | **p = 0.015** | Ectatomminae row | ☐ |

Output: `outputs/paperA/tables/a3_h9_sf_heat30.csv`

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 43 | Ectatomminae HR_heat30 | **1.656 [1.11, 2.48]** | Ectatomminae row | ☐ |
| 44 | Ectatomminae heat30 p | **p = 0.014** | Ectatomminae row | ☐ |

### E4 — `pgls_subfamily.py`
Output: `outputs/paperA/tables/a3_pgls_subfamily.csv` (or similar)

| # | Quantity | Expected (paper) | Where in output | ✓ |
|---|----------|-----------------|-----------------|---|
| 45 | Pagel's λ | **0.00** | `lambda` col | ☐ |
| 46 | LRT p for λ | **p = 1.0** (i.e., λ not different from 0) | `lambda_p` | ☐ |
| 47 | Ectatomminae PGLS coefficient | **+0.048** | Ectatomminae row | ☐ |
| 48 | Ectatomminae PGLS p | **p = 0.081** | Ectatomminae row | ☐ |
| 49 | PGLS N species (converged) | **14** | `N` in header | ☐ |

---

## Summary

**Total values to verify:** 48 (item 28 is exploratory, no fixed target)  
**Critical failures** (any of items 1–3, 20–21, 33–36, 39–44): rerun the relevant script and check for data path issues.
