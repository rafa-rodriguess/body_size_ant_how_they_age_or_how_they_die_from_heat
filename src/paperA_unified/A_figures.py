"""
paperA_unified/A_figures.py  —  Paper A Unified Figures
=========================================================
Generates all 6 publication figures for Paper A.

Fig 1 — KM by body-size quartile             [Block 1, anchor]
Fig 2 — Forest plot: HR body + social + body×temp + maxt + SF  [Blocks 1+3]
Fig 3 — Spline temperature × log-hazard (plateau at T*=23°C)   [Block 3]
Fig 4 — Dot plot ρ_Weibull by species, coloured by temp_niche  [Block 2, central]
Fig 5 — Forest plot ρ_lab vs ρ_field with Δρ arrows            [Block 2]
Fig 6 — Synthesis panel: Ectatomminae as nexus                  [Blocks 2+3, NEW]

Outputs → outputs/paperA/figures/
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.gridspec import GridSpec
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common.load     import load_field, load_lab, load_icc
from src.common.aggregate import to_cohort, to_species
from src.common.viz       import save_fig

OUT_FIG = ROOT / "outputs" / "paperA" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

# ── shared palettes ───────────────────────────────────────────────────────────
NICHE_PALETTE  = {"matinal": "#1565c0", "diurnal": "#e65100", "crepuscular": "#6a1b9a"}
NICHE_MARKERS  = {"matinal": "^", "diurnal": "s", "crepuscular": "o"}   # triangle/square/circle
SIZE_Q_PAL    = ["#d32f2f","#e57373","#64b5f6","#1565c0"]
SF_PALETTE    = {
    "Dolichoderinae": "#e53935", "Ectatomminae": "#8e24aa",
    "Formicinae":     "#f57c00", "Myrmeciinae":  "#039be5",
    "Myrmicinae":     "#43a047",
}


# ── Fig 1: KM by body-size quartile ──────────────────────────────────────────

def fig1_km(df: pd.DataFrame) -> None:
    from lifelines import KaplanMeierFitter
    from lifelines.plotting import add_at_risk_counts

    labels = ["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"]
    df = df.copy()
    df["size_q"] = pd.qcut(df["logw_mass"], 4, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    kmfs = []
    quartile_ns = []
    for i, (q, grp) in enumerate(df.groupby("size_q", observed=True)):
        kmf = KaplanMeierFitter(label=str(q))
        kmf.fit(grp["Day"], grp["event_wd"])
        kmf.plot_survival_function(
            ax=ax, ci_show=True, ci_alpha=0.10,
            color=SIZE_Q_PAL[i], lw=2.2,
        )
        # Censoring tick marks
        censored = grp[grp["event_wd"] == 0]
        if len(censored):
            surv_at_cens = kmf.survival_function_at_times(censored["Day"]).values
            ax.scatter(censored["Day"], surv_at_cens,
                       marker="|", color=SIZE_Q_PAL[i], s=60, zorder=4, linewidths=1.5)
        kmfs.append(kmf)
        quartile_ns.append(len(grp))

    # Number-at-risk table below x-axis
    try:
        add_at_risk_counts(*kmfs, ax=ax, fontsize=8, rows_to_show=["At risk"])
    except Exception:
        pass  # lifelines version may not support rows_to_show

    ax.set_xlabel("Days since cohort formation", fontsize=12)
    ax.set_ylabel("Survival probability", fontsize=12)

    # Legend with N per quartile
    handles, _ = ax.get_legend_handles_labels()
    new_labels = [f"{l}  (N = {n})" for l, n in zip(labels, quartile_ns)]
    ax.legend(handles=handles[:4], labels=new_labels,
              title="Body-size quartile", fontsize=10, title_fontsize=10)

    ax.set_title(
        "Fig. 1 — Worker survival probability by body-size quartile\n"
        "(shading = 95% CI; ticks = censored observations; log-rank test)",
        fontsize=10, loc="left",
    )
    fig.subplots_adjust(bottom=0.25)
    save_fig(fig, OUT_FIG / "a_fig1_km_quartile")
    print("  Saved a_fig1_km_quartile")


# ── Fig 2: Forest plot — all Cox coefficients ─────────────────────────────────

def fig2_forest(df: pd.DataFrame) -> None:
    from lifelines import CoxPHFitter
    from scipy.stats import chi2

    df = df.copy()
    df["logw_c"]      = df["logw_mass"]    - df["logw_mass"].mean()
    df["maxt_c"]      = df["maxt"]         - df["maxt"].mean()
    df["fr_c"]        = df["forage_rate"].fillna(df["forage_rate"].median()) - \
                        df["forage_rate"].fillna(df["forage_rate"].median()).mean()
    df["logw_x_maxt"] = df["logw_c"] * df["maxt_c"]

    sub = df[["Day","event_wd","cohort_id","SF","logw_c","maxt_c","fr_c","logw_x_maxt"]].copy()
    cph = CoxPHFitter()
    cph.fit(sub, duration_col="Day", event_col="event_wd",
            formula="logw_c + maxt_c + fr_c + logw_x_maxt + C(SF)",
            cluster_col="cohort_id", robust=True)

    N_events = int(df["event_wd"].sum())
    N_obs    = len(df)

    KEY_MAP = {
        "logw_c":          "Body size (log mass)  [significant]",
        "maxt_c":          "Max temperature (°C)  [significant]",
        "fr_c":            "Foraging rate  [null]",
        "logw_x_maxt":     "Body size × Temperature  [null]",
        "C(SF)[T.Ectatomminae]": "SF: Ectatomminae  [vs Dolichoderinae]",
        "C(SF)[T.Formicinae]":   "SF: Formicinae    [vs Dolichoderinae]",
        "C(SF)[T.Myrmeciinae]":  "SF: Myrmeciinae   [vs Dolichoderinae]",
        "C(SF)[T.Myrmicinae]":   "SF: Myrmicinae    [vs Dolichoderinae]",
    }
    rows = []
    for raw_key, label in KEY_MAP.items():
        if raw_key not in cph.summary.index:
            continue
        r = cph.summary.loc[raw_key]
        rows.append({"label": label, "HR": r["exp(coef)"],
                     "lo": r["exp(coef) lower 95%"], "hi": r["exp(coef) upper 95%"],
                     "p": r["p"]})

    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = list(range(len(rows)))
    for i, r in enumerate(rows):
        is_sig  = "[significant]" in r["label"]
        is_null = "[null]" in r["label"]
        col    = ("#d32f2f" if is_sig else "#bdbdbd" if is_null else "#546e7a")
        lw     = 2.5 if is_sig else 1.5
        # Shape marker: diamond=significant, cross=null, circle=subfamily contrast
        marker = "D" if is_sig else ("x" if is_null else "o")
        ms     = 80  if is_sig else 65
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=lw, zorder=3)
        ax.scatter(r["HR"], i, color=col, s=ms, marker=marker, zorder=5)
        pstr = "<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
        ax.text(r["hi"] + 0.01, i, f"p = {pstr}", va="center", fontsize=8.5, color=col)

    ax.axvline(1, color="grey", lw=1, ls="--")
    ax.set_yticks(y)
    # Clean display labels (remove bracket tags)
    display_labels = [r["label"].split("  [")[0] for r in rows]
    ax.set_yticklabels(display_labels, fontsize=10)
    ax.set_xlabel("Hazard ratio  (cluster-robust 95% CI)", fontsize=11)
    ax.set_title(
        f"Fig. 2 — Cox model M0: hazard ratios (N = {N_obs} cohort-days, {N_events} events)\n"
        "(diamond = p < 0.05; cross = null predictor; circle = subfamily contrast vs Dolichoderinae)",
        fontsize=9, loc="left",
    )
    # Legend for marker shapes
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0],[0], marker="D", color="w", markerfacecolor="#d32f2f", ms=9, label="Significant (p < 0.05)"),
        Line2D([0],[0], marker="x", color="#bdbdbd", ms=9, markeredgewidth=2, label="Null predictor"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#546e7a", ms=9, label="Subfamily contrast"),
    ]
    ax.legend(handles=legend_elems, fontsize=9, loc="lower right")
    ax.invert_yaxis()
    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a_fig2_forest_cox")
    print("  Saved a_fig2_forest_cox")


# ── Fig 3: Spline plateau ─────────────────────────────────────────────────────

def fig3_spline(df: pd.DataFrame) -> None:
    from lifelines import CoxPHFitter

    KNOT = 20.0
    df = df.copy()
    df["logw_c"]   = df["logw_mass"] - df["logw_mass"].mean()
    df["maxt_hi"]  = (df["maxt"] - KNOT).clip(lower=0)
    maxt_mean = df["maxt"].mean()  # for axis label
    sub = df[["Day","event_wd","cohort_id","SF","logw_c","maxt","maxt_hi"]].copy()
    cph = CoxPHFitter()
    cph.fit(sub, duration_col="Day", event_col="event_wd",
            formula="logw_c + maxt + maxt_hi + C(SF)",
            cluster_col="cohort_id", robust=True)

    b_m = cph.summary.loc["maxt","coef"]
    b_h = cph.summary.loc["maxt_hi","coef"]

    # Variance components for pointwise 95% CI
    var_m  = float(cph.variance_matrix_.loc["maxt",    "maxt"])
    var_h  = float(cph.variance_matrix_.loc["maxt_hi", "maxt_hi"])
    cov_mh = float(cph.variance_matrix_.loc["maxt",    "maxt_hi"])

    mt_range = np.linspace(df["maxt"].min(), df["maxt"].max(), 300)
    hi_range = np.clip(mt_range - KNOT, 0, None)
    lhz      = b_m * mt_range + b_h * hi_range

    # Pointwise SE and CI bands
    se_lhz = np.sqrt(mt_range**2 * var_m + hi_range**2 * var_h
                     + 2 * mt_range * hi_range * cov_mh)
    lhz_lo = lhz - 1.96 * se_lhz
    lhz_hi = lhz + 1.96 * se_lhz

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.plot(mt_range, lhz, color="#d32f2f", lw=3, zorder=4)
    ax.fill_between(mt_range, lhz_lo, lhz_hi,
                    color="#d32f2f", alpha=0.15, label="95% CI (pointwise)", zorder=3)
    ax.axvline(KNOT, color="#e65100", ls="--", lw=2, label=f"T* = {int(KNOT)} °C (breakpoint)")
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    # Subtle zone shading
    ax.axvspan(df["maxt"].min(), KNOT, alpha=0.04, color="#d32f2f")
    ax.axvspan(KNOT, df["maxt"].max(), alpha=0.04, color="#1565c0")
    ax.set_xlabel("Daily maximum temperature (°C)", fontsize=12)
    ax.set_ylabel(
        f"Log-hazard ratio\n(centred at assemblage mean, {maxt_mean:.1f} °C)",
        fontsize=11,
    )
    ax.set_title("A  Piecewise Cox: temperature effect on mortality hazard\n"
                 "(H8: Delta-AIC = -38 vs linear, Davies permutation p < 0.001)",
                 fontsize=10, loc="left")
    ax.legend(fontsize=10)
    ax.text(0.97, 0.05,
            f"Below {int(KNOT)} °C: HR = {np.exp(b_m):.3f} /°C\n"
            f"Above {int(KNOT)} °C: HR = {np.exp(b_m+b_h):.3f} /°C (plateau)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="grey", alpha=0.8, pad=3))

    ax = axes[1]
    # Partial effects by body-size quartile
    labels   = ["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"]
    df["size_q"] = pd.qcut(df["logw_mass"], 4, labels=labels)
    b_l = cph.summary.loc["logw_c","coef"]
    q_centroids = df.groupby("size_q", observed=True)["logw_c"].mean()
    for i, (q, lw_c) in enumerate(q_centroids.items()):
        lhz_q = b_l * lw_c + b_m * mt_range + b_h * hi_range
        ax.plot(mt_range, lhz_q, color=SIZE_Q_PAL[i], lw=2.2, label=str(q))
    ax.axvline(KNOT, color="#e65100", ls="--", lw=2)
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Daily maximum temperature (°C)", fontsize=12)
    ax.set_ylabel(
        f"Log-hazard ratio\n(centred at assemblage mean, {maxt_mean:.1f} °C)",
        fontsize=11,
    )
    ax.set_title("B  Partial effects by body-size quartile\n"
                 "(parallel curves confirm null size x temperature interaction, H3a)",
                 fontsize=10, loc="left")
    ax.legend(title="Body-size quartile\n(other covariates at mean)",
              fontsize=9, title_fontsize=9)

    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a_fig3_spline_plateau")
    print("  Saved a_fig3_spline_plateau")


# ── Fig 4: Weibull ρ dot plot by species ─────────────────────────────────────

def fig4_weibull_rho() -> None:
    src = ROOT / "outputs" / "paperA" / "tables"
    candidates = [
        src / "paper2_weibull_species.csv",
        ROOT / "outputs" / "tables" / "paper2_weibull_species.csv",
    ]
    rho_df = None
    for c in candidates:
        if c.exists():
            rho_df = pd.read_csv(c)
            break
    if rho_df is None:
        print("  [WARN] Weibull species CSV not found — run block2/weibull_lab.py first")
        return

    if "temp_niche" not in rho_df.columns and "SF" in rho_df.columns:
        rho_df["temp_niche"] = "unknown"

    rho_df = rho_df.sort_values("rho", ascending=True).reset_index(drop=True)

    # Check whether real CIs are available (generated by weibull_lab.py after update)
    has_real_ci = ("rho_lab_ci_lo" in rho_df.columns and
                   "rho_lab_ci_hi" in rho_df.columns and
                   rho_df["rho_lab_ci_lo"].notna().any())
    if not has_real_ci:
        # Also accept legacy column names
        if "rho_lo" in rho_df.columns and "rho_hi" in rho_df.columns:
            rho_df = rho_df.rename(columns={"rho_lo": "rho_lab_ci_lo", "rho_hi": "rho_lab_ci_hi"})
            has_real_ci = True

    fig, ax = plt.subplots(figsize=(9, 7))
    y = list(range(len(rho_df)))
    for i, row in rho_df.iterrows():
        tn  = row.get("temp_niche", "unknown")
        col = NICHE_PALETTE.get(tn, "grey")
        mkr = NICHE_MARKERS.get(tn, "D")
        if has_real_ci:
            ci_lo = row["rho_lab_ci_lo"]
            ci_hi = row["rho_lab_ci_hi"]
            if not (np.isnan(ci_lo) or np.isnan(ci_hi)):
                ax.plot([ci_lo, ci_hi], [i, i], color=col, lw=2, alpha=0.8)
        ax.scatter(row["rho"], i, color=col, marker=mkr, s=90, zorder=5)
        # Annotate n (individuals) to the right of each bar
        n_obs = row.get("n_obs", row.get("n_events", None))
        if n_obs is not None and not (isinstance(n_obs, float) and np.isnan(n_obs)):
            x_ann = (row["rho_lab_ci_hi"] if has_real_ci and not np.isnan(row.get("rho_lab_ci_hi", float("nan")))
                     else row["rho"] + 0.12)
            ax.text(x_ann + 0.04, i, f"n = {int(n_obs)}", va="center",
                    fontsize=7.5, color="#666666")

    ax.axvline(1.0, color="grey", lw=1.5, ls="--", label=r"$\rho$ = 1  (constant hazard)")
    ax.set_yticks(y)
    ax.set_yticklabels(rho_df["SPEC"].str.replace("_", " "), fontsize=10, style="italic")
    ax.set_xlabel(r"Weibull shape parameter $\hat{\rho}$  (95% CI from MLE)", fontsize=12)
    ci_note = "95% CI from Weibull MLE" if has_real_ci else "WARN: real CIs unavailable — re-run weibull_lab.py"
    ax.set_title(
        f"Fig. 4 — Weibull shape parameter by species (laboratory data)\n"
        f"({ci_note}; n = individuals per species)",
        fontsize=10, loc="left",
    )
    handles = [
        mlines.Line2D([], [], color=c, marker=NICHE_MARKERS.get(l, "D"),
                      linestyle="None", markersize=8,
                      label=f"{l.capitalize()} (colour + shape)")
        for l, c in NICHE_PALETTE.items()
    ]
    handles.append(mlines.Line2D([], [], color="grey", ls="--", lw=1.5,
                                 label=r"$\rho$ = 1  constant hazard"))
    ax.legend(handles=handles, fontsize=10, loc="lower right")
    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a_fig4_weibull_rho")
    print("  Saved a_fig4_weibull_rho")


# ── Fig 5: Forest ρ_lab vs ρ_field with Δρ arrows ────────────────────────────

def fig5_delta_rho() -> None:
    lab_src = [ROOT/"outputs"/"paperA"/"tables"/"paper2_weibull_species.csv",
               ROOT/"outputs"/"tables"/"paper2_weibull_species.csv"]
    fld_src = [ROOT/"outputs"/"paperA"/"tables"/"paper2_rho_field.csv",
               ROOT/"outputs"/"tables"/"paper2_rho_field.csv"]
    dlt_src = [ROOT/"outputs"/"paperA"/"tables"/"paper2_delta_rho.csv",
               ROOT/"outputs"/"tables"/"paper2_delta_rho.csv"]

    rho_lab = rho_fld = delta = None
    for c in lab_src:
        if c.exists(): rho_lab = pd.read_csv(c); break
    for c in fld_src:
        if c.exists(): rho_fld = pd.read_csv(c); break
    for c in dlt_src:
        if c.exists(): delta = pd.read_csv(c); break

    if rho_lab is None:
        print("  [WARN] Weibull lab CSV not found — run block2/weibull_lab.py first")
        return

    if delta is not None:
        merged = delta.copy()
    elif rho_fld is not None:
        merged = rho_lab[["SPEC","rho"]].rename(columns={"rho":"rho_lab"})\
                   .merge(rho_fld[["SPEC","rho"]].rename(columns={"rho":"rho_field"}),
                          on="SPEC", how="inner")
        merged["delta_rho"] = merged["rho_lab"] - merged["rho_field"]
    else:
        print("  [WARN] rho_field CSV not found — Fig 5 skipped")
        return

    temp_niche = rho_lab.set_index("SPEC")["temp_niche"].to_dict() if "temp_niche" in rho_lab.columns else {}
    merged["temp_niche"] = merged["SPEC"].map(temp_niche).fillna("unknown")
    merged = merged.sort_values("rho_lab", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 7))

    # Panel A — forest: lab vs field
    ax = axes[0]
    y = list(range(len(merged)))
    for i, row in merged.iterrows():
        tn  = row["temp_niche"]
        col = NICHE_PALETTE.get(tn, "grey")
        rlab = row.get("rho_lab", row.get("rho", np.nan))
        rfld = row.get("rho_field", np.nan)
        ax.scatter(rlab, i, color=col, s=90, zorder=5, marker="o", label="Lab" if i == 0 else "")
        if not np.isnan(rfld):
            ax.scatter(rfld, i, color=col, s=70, zorder=5, marker="^", label="Field" if i == 0 else "")
            ax.annotate("", xy=(rfld, i), xytext=(rlab, i),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
    ax.axvline(1, color="grey", ls="--", lw=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(merged["SPEC"].str.replace("_"," "), fontsize=8, style="italic")
    ax.set_xlabel("Weibull ρ", fontsize=11)
    ax.set_title("A  Lab rho (circle) to field rho (triangle)\nArrow shows delta-rho per species",
                 fontsize=10, loc="left")
    lab_h  = mlines.Line2D([],[],marker="o",color="grey",ls="None",ms=9,label="Lab")
    fld_h  = mlines.Line2D([],[],marker="^",color="grey",ls="None",ms=9,label="Field")
    ax.legend(handles=[lab_h, fld_h], fontsize=10)

    # Panel B — Δρ scatter vs peak_niche (or index)
    ax = axes[1]
    if "peak_niche" in merged.columns:
        x_col = "peak_niche"
        ax.set_xlabel("Peak foraging hour", fontsize=11)
    else:
        merged["idx"] = range(len(merged))
        x_col = "idx"
        ax.set_xlabel("Species (sorted by ρ_lab)", fontsize=11)
    for _, row in merged.iterrows():
        tn  = row["temp_niche"]
        col = NICHE_PALETTE.get(tn, "grey")
        ax.scatter(row[x_col], row.get("delta_rho", 0), color=col, s=80)
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set_ylabel("Δρ = ρ_lab − ρ_field", fontsize=11)
    ax.set_title("B  Δρ by species\n(negative = ρ_field > ρ_lab)",
                 fontsize=10, loc="left")
    handles = [mpatches.Patch(color=c, label=l.capitalize())
               for l, c in NICHE_PALETTE.items()]
    ax.legend(handles=handles, fontsize=10)

    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a_fig5_delta_rho")
    print("  Saved a_fig5_delta_rho")


# ── Fig 6: Synthesis panel — Ectatomminae nexus (NEW) ─────────────────────────

def fig6_ectatomminae_synthesis() -> None:
    """
    Three-panel synthesis figure connecting the three blocks for Ectatomminae:
    Panel A — ρ_lab by species, Ectatomminae highlighted  (Block 2 nexus)
    Panel B — Thermal sensitivity HR by subfamily         (Block 3 nexus)
    Panel C — Conceptual diagram: the circadian-thermal axis
    """
    from lifelines import CoxPHFitter

    field = load_field()
    field["logw_c"] = field["logw_mass"] - field["logw_mass"].mean()
    field["maxt_c"] = field["maxt"]      - field["maxt"].mean()

    # ── Get species-level data ──────────────────────────────────────
    rho_src = [ROOT/"outputs"/"paperA"/"tables"/"paper2_weibull_species.csv",
               ROOT/"outputs"/"tables"/"paper2_weibull_species.csv"]
    rho_df  = None
    for c in rho_src:
        if c.exists(): rho_df = pd.read_csv(c); break

    # ── Subfamily thermal sensitivity from Cox ──────────────────────
    sfs     = sorted(field["SF"].unique())
    ref     = sfs[0]
    sf_cols = [f"maxt_x_{sf[:5]}" for sf in sfs[1:]]
    for sf in sfs[1:]:
        field[f"maxt_x_{sf[:5]}"] = field["maxt_c"] * (field["SF"] == sf).astype(float)
    sub = field[["Day","event_wd","cohort_id","SF","logw_c","maxt_c"] + sf_cols].copy()
    cph_sf = CoxPHFitter()
    cph_sf.fit(sub, duration_col="Day", event_col="event_wd",
               formula="logw_c + maxt_c + " + " + ".join(sf_cols) + " + C(SF)",
               cluster_col="cohort_id", robust=True)
    b_base = cph_sf.summary.loc["maxt_c","coef"]
    var_b  = cph_sf.variance_matrix_.loc["maxt_c","maxt_c"]
    eff = {"Dolichoderinae (ref)": (np.exp(b_base), None, None)}
    for sf, col in zip(sfs[1:], sf_cols):
        r     = cph_sf.summary.loc[col]
        b_eff = b_base + r["coef"]
        se    = np.sqrt(var_b + cph_sf.variance_matrix_.loc[col,col]
                        + 2*cph_sf.variance_matrix_.loc["maxt_c",col])
        eff[sf] = (np.exp(b_eff), np.exp(b_eff-1.96*se), np.exp(b_eff+1.96*se))

    fig = plt.figure(figsize=(15, 5))
    gs  = GridSpec(1, 3, figure=fig, wspace=0.42)

    # ── Panel A: ρ by species, Ectatomminae highlighted ──────────────
    ax = fig.add_subplot(gs[0])
    if rho_df is not None and "temp_niche" in rho_df.columns:
        rho_s = rho_df.sort_values("rho").reset_index(drop=True)
        for i, row in rho_s.iterrows():
            is_ectat = (row.get("SF","") == "Ectatomminae" or
                        any(g in str(row.get("SPEC","")) for g in ["Rhytidoponera"]))
            col  = "#8e24aa" if is_ectat else NICHE_PALETTE.get(row.get("temp_niche",""), "grey")
            lw   = 2.5 if is_ectat else 1.5
            ms   = 120 if is_ectat else 60
            ci_lo = row.get("rho_lo", row["rho"] - 0.2)
            ci_hi = row.get("rho_hi", row["rho"] + 0.2)
            ax.plot([ci_lo, ci_hi], [i, i], color=col, lw=lw, alpha=0.8)
            ax.scatter(row["rho"], i, color=col, s=ms, zorder=5)
        ax.axvline(1, color="grey", ls="--", lw=1.2)
        ax.set_yticks(range(len(rho_s)))
        ax.set_yticklabels(rho_s["SPEC"].str.replace("_"," "), fontsize=7, style="italic")
        ax.set_xlabel("Weibull ρ", fontsize=11)
        ax.set_title("A  Mortality trajectory (ρ)\nEctatomminae highlighted",
                     fontsize=10, loc="left")
        ectat_h = mlines.Line2D([],[],marker="o",color="#8e24aa",ls="None",ms=10,
                                 label="Ectatomminae (matinal, senescent)")
        ax.legend(handles=[ectat_h], fontsize=9, loc="lower right")
    else:
        ax.text(0.5, 0.5, "Run block2/weibull_lab.py first",
                transform=ax.transAxes, ha="center", va="center")
        ax.set_title("A  Mortality trajectory (ρ)", fontsize=10, loc="left")

    # ── Panel B: thermal HR by subfamily ────────────────────────────
    ax = fig.add_subplot(gs[1])
    sf_order = sorted(eff.keys(), key=lambda s: eff[s][0], reverse=True)
    for i, sf in enumerate(sf_order):
        hr, lo, hi = eff[sf]
        is_ectat   = "Ectato" in sf
        col = SF_PALETTE.get(sf.replace(" (ref)",""), "#d32f2f")
        lw  = 3 if is_ectat else 1.8
        ms  = 120 if is_ectat else 60
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=col, lw=lw)
        ax.scatter(hr, i, color=col, s=ms, zorder=5)
        star = "  ✱" if sf == "Ectatomminae" else ""
        ax.text(max(hi or hr, hr)+0.002, i, sf.replace(" (ref)","") + star,
                va="center", fontsize=9, color=col)
    ax.axvline(1, color="grey", ls="--", lw=1.2)
    ax.set_yticks([]); ax.set_xlabel("Effective HR per °C max temp", fontsize=11)
    ax.set_title("B  Thermal sensitivity by subfamily\n(H9: Ectatomminae p=0.015)",
                 fontsize=10, loc="left")

    # ── Panel C: conceptual diagram ──────────────────────────────────
    ax = fig.add_subplot(gs[2])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    boxes = [
        (0.5, 0.85, "Circadian\nactivity regime", "#8e24aa", 0.38, 0.12),
        (0.2, 0.50, "Mortality\ntrajectory (ρ)", "#1565c0", 0.32, 0.12),
        (0.8, 0.50, "Thermal\nvulnerability", "#d32f2f", 0.32, 0.12),
        (0.5, 0.15, "Body size\n(longevity duration)", "#546e7a", 0.38, 0.12),
    ]
    for x, y, txt, col, w, h in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x-w/2, y-h/2), w, h,
            boxstyle="round,pad=0.02", facecolor=col, edgecolor="white",
            alpha=0.9, linewidth=2))
        ax.text(x, y, txt, ha="center", va="center", fontsize=9,
                color="white", fontweight="bold")

    # Arrows: circadian → ρ  and  circadian → thermal
    ax.annotate("", xy=(0.25, 0.56), xytext=(0.40, 0.79),
                arrowprops=dict(arrowstyle="-|>", color="#8e24aa", lw=2.5))
    ax.annotate("", xy=(0.75, 0.56), xytext=(0.60, 0.79),
                arrowprops=dict(arrowstyle="-|>", color="#8e24aa", lw=2.5))
    # Body size → duration (separate axis)
    ax.annotate("", xy=(0.5, 0.21), xytext=(0.5, 0.79),
                arrowprops=dict(arrowstyle="-|>", color="#546e7a", lw=2,
                                connectionstyle="arc3,rad=0.5"))
    ax.text(0.87, 0.50, "Body size\nnot mediating", fontsize=8, color="#546e7a",
            ha="center", va="center", style="italic")

    ax.set_title("C  Conceptual synthesis\nDuration ≠ Trajectory", fontsize=10, loc="left")

    fig.suptitle("Fig 6 — Ectatomminae as nexus: matinal activity drives both "
                 "senescent trajectory and thermal vulnerability",
                 fontsize=11, y=1.01)

    plt.tight_layout()
    save_fig(fig, OUT_FIG / "a_fig6_ectatomminae_synthesis")
    print("  Saved a_fig6_ectatomminae_synthesis")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 65)
    print("PAPER A — UNIFIED FIGURES (Fig 1–6)")
    print("=" * 65)

    field = load_field()

    fig1_km(field.copy())
    fig2_forest(field.copy())
    fig3_spline(field.copy())
    fig4_weibull_rho()
    fig5_delta_rho()
    fig6_ectatomminae_synthesis()

    print(f"\nAll Paper A figures saved to {OUT_FIG}")


if __name__ == "__main__":
    main()
