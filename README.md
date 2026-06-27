# Body size, mortality trajectory, and thermal vulnerability in ant workers

**Paper A — Reproducible Analysis Pipeline**

Riskas et al. (2026) — *Proceedings of the Royal Society B*  
DOI: [10.1098/rspb.2025.1907](https://doi.org/10.1098/rspb.2025.1907)

---

## How to reproduce

### 1. Install dependencies

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate main
pip install dendropy                   # phylogenetic tree parsing
```

### 2. Get the data

Run Step A0 in the notebook — it downloads `DATA.zip` from [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.j0zpc86s4) automatically.

If the pre-signed URL has expired (HTTP 403):
1. Go to: https://datadryad.org/dataset/doi:10.5061/dryad.j0zpc86s4
2. Click **Download dataset** to get `DATA.zip`
3. Save it to this directory (`source_files/DATA.zip`)
4. Re-run Step A0 — it will extract automatically

### 3. Run the notebook

Open `paperA_pipeline.ipynb` and run all cells **sequentially from top to bottom**.

Expected runtime: ~5–10 minutes on a standard laptop.

---

## Pipeline structure

| Step | Script | Description |
|------|--------|-------------|
| A0 | `src/A0_download_datasets.py` | Download Dryad DATA.zip |
| B0 | `src/B0_setup_common.py` | Validate data & imports |
| B1 | `src/baseline/replicate_riskas.py` | Baseline gate check |
| C0 | `src/C0_prepare_species.py` | Build species-level table |
| C1 | `src/paperA_unified/block1_duration/cox_body_size.py` | H1: body size → longevity |
| C2 | `src/paperA_unified/block1_duration/cox_social.py` | H2a-b: social context (null) |
| C3 | `src/paperA_unified/block1_duration/cox_field_vs_lab.py` | H2c: field amplification |
| C4 | `src/paperA_unified/block1_duration/cox_body_x_temp.py` | H3a: size × temp (null) |
| D1 | `src/paperA_unified/block2_trajectory/weibull_lab.py` | H4-5: ρ by circadian niche |
| D2 | `src/paperA_unified/block2_trajectory/weibull_field.py` | H6: field amplifies ρ |
| D3 | `src/paperA_unified/block2_trajectory/peak_niche_r2.py` | H6b: ΔR² exploratory |
| E1 | `src/paperA_unified/block3_thermal/cox_temperature.py` | H7: temp → mortality |
| E2 | `src/paperA_unified/block3_thermal/spline_plateau.py` | H8: nonlinear plateau + Davies test |
| E3 | `src/paperA_unified/block3_thermal/subfamily_vuln.py` | H9: subfamily thermal vulnerability |
| E4 | `src/paperA_unified/block3_thermal/pgls_subfamily.py` | G3: PGLS phylogenetic signal |
| F1 | `src/paperA_unified/A_figures.py` | All Paper A figures |
| F2 | `src/paperA_unified/A_tables.py` | All Paper A tables |

---

## Key results reproduced

| Claim | Value | Script |
|-------|-------|--------|
| HR body size (H1) | 0.67 [0.52–0.87], p=0.002 | `cox_body_size.py` |
| Colony size (H2a) | null, p=0.60 | `cox_social.py` |
| Field amplification (H2c) | 1.28× log-hazard | `cox_field_vs_lab.py` |
| Size × temp (H3a) | null, p=0.72 | `cox_body_x_temp.py` |
| KW circadian niche (H4-5) | H=9.35, p=0.009 | `weibull_lab.py` |
| 17/18 species ρ_field > ρ_lab | Wilcoxon p<0.001 | `weibull_field.py` |
| Plateau onset T* (H8) | 20°C, ΔAIC=−38 | `spline_plateau.py` |
| Davies permutation (H8) | 0/1000, p<0.001 | `spline_plateau.py` |
| Ectatomminae HR_extra (H9) | 1.050, p=0.015 | `subfamily_vuln.py` |
| Pagel λ (G3) | 0.00 | `pgls_subfamily.py` |

---

## Data

Raw data available at Dryad: https://doi.org/10.5061/dryad.j0zpc86s4

*Note: `DATA.zip` and `DRYAD_DATA/` are excluded from this repository (see `.gitignore`). All generated outputs (`outputs/`) are also excluded as they are fully reproducible by running the pipeline.*
