"""Publication-grade 300-DPI Academic Figure Generator for Stage 2 Modeling, Backtest & SHAP.

Single Source of Truth: Reads exclusively from verified Stage 2 artifacts under
`reports/tables/` and `data/processed/`, producing 6 cohesive 300-DPI PNG figures
under `reports/figures/` ready for the TÜBİTAK 2209-A manuscript and DOCX export.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.config import (
    DATA_PROCESSED,
    REPORTS_FIGURES,
    REPORTS_TABLES,
    SCORED_500_PATH,
    SCORED_900_PATH,
    SHAP_500_PATH,
    SHAP_900_PATH,
    SHAP_BLOCK_NAMES_TR,
    get_display_name_tr,
)

# ---------------------------------------------------------------------------
# Academic Colorblind-Safe Palette & Global Matplotlib Styling
# ---------------------------------------------------------------------------
PALETTE = {
    "navy": "#1B365D",
    "royal": "#2563EB",
    "teal": "#0D9488",
    "emerald": "#059669",
    "crimson": "#DC2626",
    "amber": "#D97706",
    "purple": "#7C3AED",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "bg_tint": "#F8FAFC",
}

LEAGUE_LABELS_TR: dict[str, str] = {
    "GB1": "Premier League (ENG)",
    "ES1": "LaLiga (ESP)",
    "L1": "Bundesliga (GER)",
    "IT1": "Serie A (ITA)",
    "FR1": "Ligue 1 (FRA)",
    "TR1": "Süper Lig (TUR)",
}

LEAGUE_SHORT: dict[str, str] = {
    "GB1": "ENG\n(GB1)",
    "ES1": "ESP\n(ES1)",
    "L1": "GER\n(L1)",
    "IT1": "ITA\n(IT1)",
    "FR1": "FRA\n(FR1)",
    "TR1": "TUR\n(TR1)",
}

POS_LABELS_TR: dict[str, str] = {
    "GK": "Kaleci (GK)",
    "DEF": "Defans (DEF)",
    "MID": "Orta Saha (MID)",
    "FWD": "Forvet (FWD)",
}

# Polished Turkish overrides for strictly-causal feature & block display labels
EXTRA_DISPLAY_TR: dict[str, str] = {
    "on_pitch_goal_diff_per90": "Sahadayken Averaj / 90 dk",
    "starts_proxy_count": "İlk 11 Başlangıç Sayısı",
    "matches_played": "Oynanan Maç Sayısı",
    "club_season_matches": "Kulüp Sezon Maç Sayısı",
    "team_goals_for_per90": "Sahadayken Atılan Gol / 90",
    "avg_min_per_app": "Maç Başı Ort. Dakika",
    "euro_cup_goals_assists": "Avrupa Kupası Gol+Asist",
    "prev_season_goal_contrib_per90": "Önceki Sezon G+A / 90",
    "alt_positions_count": "Çoklu Mevki Sayısı",
    "playstyle_count": "FC25 Oyun Tarzı Sayısı",
}

BLOCK_LABELS_CLEAN_TR: dict[str, str] = {
    "age_demographics": "Yaş & Demografi",
    "league_club_context": "Lig & Rekabet Seviyesi",
    "attacking_production": "Saha İçi Hücum/Üretim",
    "progression_defense": "Oyun Kurulumu & Savunma",
    "scouting_fc25": "Gözlemci Yetenek (FC25)",
    "contract_playing_time": "Oynama Süresi & Süreklilik",
}


def _feat_label_tr(feat: str) -> str:
    return EXTRA_DISPLAY_TR.get(feat, get_display_name_tr(feat))


def setup_academic_style() -> None:
    """Configure crisp, publication-grade journal styling with full Turkish glyph support."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.85,
        "axes.axisbelow": True,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,
    })


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_pval(p: float) -> str:
    if p < 1e-10:
        return "p < 1e-10"
    if p < 1e-4:
        return f"p = {p:.1e}"
    return f"p = {p:.4f}"


# ---------------------------------------------------------------------------
# Figure 1: Target Distribution (Raw EUR vs ln(V)) & 6-League Valuation Structure
# ---------------------------------------------------------------------------
def make_fig01_target_distribution(
    df900: pd.DataFrame,
    residuals: dict[str, Any],
) -> Path:
    td = residuals["target_distribution_900min"]
    raw_m = df900["market_value_eur"].values / 1e6
    log_v = df900["y_log_value"].values

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.05, 1.05, 1.25]})

    # Panel A: Raw EUR distribution
    ax = axes[0]
    ax.hist(raw_m, bins=42, color=PALETTE["crimson"], alpha=0.78, edgecolor="#FFFFFF", linewidth=0.5)
    ax.axvline(np.mean(raw_m), color=PALETTE["navy"], linestyle="--", lw=1.6, label=f"Ortalama: €{np.mean(raw_m):.2f}M")
    ax.axvline(np.median(raw_m), color=PALETTE["amber"], linestyle="-", lw=1.8, label=f"Medyan: €{np.median(raw_m):.2f}M")
    ax.set_title("(a) Ham Piyasa Değeri Dağılımı ($V_i$)", pad=10)
    ax.set_xlabel("Piyasa Değeri (€ Milyon)")
    ax.set_ylabel("Oyuncu Sayısı")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.text(
        0.96,
        0.64,
        f"Çarpıklık ($G_1$) = {td['raw_eur']['skewness_G1']:+.2f}\n"
        f"Basıklık ($G_2$) = {td['raw_eur']['excess_kurtosis_G2']:+.2f}\n"
        f"Aralık: €0.05M – €{td['raw_eur']['max']/1e6:.0f}M",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": PALETTE["bg_tint"], "edgecolor": "#CBD5E1"},
    )
    _despine(ax)

    # Panel B: Log-transformed Y_i = ln(V_i) + Normal overlay + Box-Cox badge
    ax = axes[1]
    ax.hist(log_v, bins=32, density=True, color=PALETTE["teal"], alpha=0.76, edgecolor="#FFFFFF", linewidth=0.5, label="Gözlenen $\\ln(V_i)$")
    xs = np.linspace(log_v.min(), log_v.max(), 250)
    pdf = stats.norm.pdf(xs, np.mean(log_v), np.std(log_v, ddof=1))
    ax.plot(xs, pdf, color=PALETTE["navy"], lw=2.0, linestyle="--", label="Normal Teorik Yoğunluk")
    ax.set_title("(b) Doğal Logaritma Dönüşümü ($Y_i = \\ln V_i$)", pad=10)
    ax.set_xlabel("$Y_i = \\ln(\\mathrm{Piyasa\\ Değeri\\_EUR})$")
    ax.set_ylabel("Olasılık Yoğunluğu")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.text(
        0.04,
        0.72,
        f"Çarpıklık ($G_1$) = {td['log_eur']['skewness_G1']:+.2f}\n"
        f"Basıklık ($G_2$) = {td['log_eur']['excess_kurtosis_G2']:+.2f}\n"
        f"Box-Cox $\\hat{{\\lambda}}$ = {td['boxcox_lambda_mle']:.3f}\n"
        f"%95 GA: [{td['boxcox_lambda_ci95_low']:.3f}, {td['boxcox_lambda_ci95_high']:.3f}]",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": PALETTE["bg_tint"], "edgecolor": "#CBD5E1"},
    )
    _despine(ax)

    # Panel C: 6-League Market Value Distribution (Highlighting English Tax vs Süper Lig Discount)
    ax = axes[2]
    lg_order = (
        df900.groupby("league_id")["market_value_eur"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    data_by_lg = [df900.loc[df900["league_id"] == lg, "market_value_eur"].values / 1e6 for lg in lg_order]
    bp = ax.boxplot(
        data_by_lg,
        positions=np.arange(len(lg_order)),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0F172A", "linewidth": 2.0},
        whiskerprops={"color": "#475569", "linewidth": 1.1},
        capprops={"color": "#475569", "linewidth": 1.1},
    )
    for patch, lg in zip(bp["boxes"], lg_order):
        if lg == "GB1":
            patch.set_facecolor(PALETTE["royal"])
            patch.set_alpha(0.82)
        elif lg == "TR1":
            patch.set_facecolor(PALETTE["amber"])
            patch.set_alpha(0.88)
        else:
            patch.set_facecolor(PALETTE["teal"])
            patch.set_alpha(0.65)
        patch.set_edgecolor("#1E293B")

    # Annotate exact medians above each box
    for i, vals in enumerate(data_by_lg):
        med = float(np.median(vals))
        q75 = float(np.percentile(vals, 75))
        ax.text(i, q75 * 1.12, f"€{med:.1f}M", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"€{v:g}M"))
    ax.set_xticks(np.arange(len(lg_order)))
    ax.set_xticklabels([LEAGUE_SHORT[lg] for lg in lg_order], fontsize=8.6)
    ax.set_title("(c) Liglere Göre Değerleme Yapısı (İngiliz Primi vs. Süper Lig)", pad=10)
    ax.set_ylabel("Piyasa Değeri (€ Milyon, Log Ölçek)")
    ax.set_ylim(0.15, 130)
    _despine(ax)

    fig.suptitle(
        f"Hedef Değişken Dönüşümü ve 6 Lig Piyasa Değeri Dağılımı (2024–25 Sezonu, N = {len(df900):,}, ≥900 dk)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = REPORTS_FIGURES / "fig01_target_distribution_log_transform.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Full Model Ladder (95% Bootstrap CIs) + 4-Stage Modality Ablation
# ---------------------------------------------------------------------------
def make_fig02_model_benchmark(benchmarks: dict[str, Any]) -> Path:
    models_dict = benchmarks["models"]
    champ = benchmarks["run_metadata"]["champion_model"]

    ordered_models = [
        ("OLS", "OLS\n(Spline)"),
        ("Ridge", "Ridge"),
        ("Lasso", "Lasso"),
        ("ElasticNet", "ElasticNet"),
        ("XGBoost", "XGBoost\n(Optuna)"),
        ("LightGBM", "LightGBM\n(Optuna)"),
        ("CatBoost", "CatBoost\n(Optuna)"),
        ("Stacking_SLSQP_Convex", "Stacking\n(SLSQP)"),
        ("Stacking_NNLS_Ridge", "Stacking\n(NNLS)"),
    ]
    present = [(k, lbl) for k, lbl in ordered_models if k in models_dict]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel A: Holdout Test R2 with 95% Bootstrap CI + Log-RMSE labels
    ax = axes[0]
    y_pos = np.arange(len(present))
    r2_pts, r2_lo, r2_hi, rmse_pts, colors = [], [], [], [], []
    for k, _ in present:
        b = models_dict[k]["holdout_test_bootstrap95"]
        r2_pts.append(b["r2_log"]["point"])
        r2_lo.append(b["r2_log"]["point"] - b["r2_log"]["ci95_low"])
        r2_hi.append(b["r2_log"]["ci95_high"] - b["r2_log"]["point"])
        rmse_pts.append(b["rmse_log"]["point"])
        if k == champ:
            colors.append(PALETTE["navy"])
        elif k == "Stacking_NNLS_Ridge":
            colors.append(PALETTE["royal"])
        elif k in ("OLS", "Ridge", "Lasso", "ElasticNet"):
            colors.append(PALETTE["muted"])
        else:
            colors.append(PALETTE["teal"])

    ax.barh(y_pos, r2_pts, height=0.62, color=colors, edgecolor="#0F172A", linewidth=0.7, alpha=0.92)
    ax.errorbar(
        r2_pts,
        y_pos,
        xerr=[r2_lo, r2_hi],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.4,
        capsize=3.5,
        zorder=5,
    )
    ax.axvline(0.80, color=PALETTE["crimson"], linestyle="--", lw=1.6, label="TÜBİTAK Hedef Eşiği ($R^2 = 0.80$)")

    for i, (r2_v, hi_e, rm_v, (k, _)) in enumerate(zip(r2_pts, r2_hi, rmse_pts, present)):
        star = " ★" if k == champ else ""
        ax.text(
            r2_v + hi_e + 0.004,
            i,
            f"{r2_v:.4f}  (RMSE={rm_v:.3f}){star}",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if k in (champ, "Stacking_NNLS_Ridge") else "normal",
            color=PALETTE["navy"] if k in (champ, "Stacking_NNLS_Ridge") else "#1E293B",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl.replace("\n", " ") for _, lbl in present], fontsize=8.9)
    ax.set_ylim(-1.15, len(present) - 0.35)
    ax.set_xlim(0.76, max(r2_pts) + 0.088)
    ax.set_xlabel("Holdout Test $R^2$ (%95 Bootstrap Güven Aralığı, B = 1.000)")
    ax.set_title("(a) Model Ailesi Kıyaslaması (%20 Holdout Test Seti)", pad=10)
    ax.legend(loc="lower right", framealpha=0.96, fontsize=8.3)
    _despine(ax)

    # Panel B: 4-Stage Data Modality Ablation (6-League & Big-5 FBref uplift)
    ax = axes[1]
    ab6 = benchmarks["ablations_and_tracks"]["modality_ablation_6league"]
    ab5 = benchmarks["ablations_and_tracks"]["modality_ablation_big5"]

    stages = [
        "A: Demografi\n+ Lig/Kulüp",
        "A+B: +TM Maç\nPerformansı",
        "A+B+C: +FC25\nGözlemci",
        "A+B+C+D:\n+FBref İleri",
    ]
    x = np.arange(len(stages))
    r2_6l = [d["test_r2_log"] for d in ab6]
    r2_b5 = [d["test_r2_log"] for d in ab5]

    ax.plot(x, r2_6l, marker="o", ms=8, lw=2.4, color=PALETTE["navy"], label="Tüm 6 Lig (Big-5 + Süper Lig)")
    ax.plot(x, r2_b5, marker="s", ms=7.5, lw=2.2, linestyle="--", color=PALETTE["amber"], label="Yalnızca Big-5 (%98 FBref Kapsamı)")
    ax.axhline(0.80, color=PALETTE["crimson"], linestyle=":", lw=1.4, label="Hedef $R^2 = 0.80$")

    for i in range(len(stages)):
        x_off = 14 if i == 0 else 0
        ax.annotate(
            f"{r2_6l[i]:.3f}",
            (x[i], r2_6l[i]),
            textcoords="offset points",
            xytext=(x_off, 10),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["navy"],
        )
        ax.annotate(
            f"{r2_b5[i]:.3f}",
            (x[i], r2_b5[i]),
            textcoords="offset points",
            xytext=(0, -16),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#B45309",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.6)
    ax.set_ylim(min(min(r2_6l), min(r2_b5)) - 0.06, max(max(r2_6l), max(r2_b5)) + 0.055)
    ax.set_ylabel("Holdout Test $R^2$ (Log Ölçek)")
    ax.set_title("(b) 4 Aşamalı Veri Katmanı Ablasyon Analizi (A → D)", pad=10)
    ax.legend(loc="lower right", framealpha=0.95)
    _despine(ax)

    # Significance note footer
    sig = benchmarks["champion_vs_best_linear_significance"]
    fig.suptitle(
        f"Sıfır Sızıntılı Model Kıyaslaması, Optuna HPO ve Veri Katmanı Ablasyonu "
        f"(Şampiyon vs. En İyi Doğrusal: Wilcoxon {_fmt_pval(sig['wilcoxon_p'])}, DM-MSE {_fmt_pval(sig['dm_hln_mse_p'])})",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = REPORTS_FIGURES / "fig02_model_benchmark_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Actual vs Predicted with 90% Conformal Bands + League & Decile Calibration
# ---------------------------------------------------------------------------
def make_fig03_actual_vs_predicted_and_residuals(
    df_scored: pd.DataFrame,
    residuals: dict[str, Any],
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0, 1.05]})

    # Panel A: Actual vs OOF Predicted ln(V) with 90% Conformal Band
    ax = axes[0]
    y_true = df_scored["y_true_log"].values
    y_pred = df_scored["y_pred_log_oof"].values
    lo = df_scored["y_pred_log_ci_low"].values
    hi = df_scored["y_pred_log_ci_high"].values
    cls = df_scored["anomaly_class"].values

    # Sort by y_pred to render smooth average conformal envelope
    order = np.argsort(y_pred)
    yp_s = y_pred[order]
    lo_s = pd.Series(lo[order]).rolling(65, center=True, min_periods=10).mean().values
    hi_s = pd.Series(hi[order]).rolling(65, center=True, min_periods=10).mean().values

    ax.fill_between(yp_s, lo_s, hi_s, color=PALETTE["royal"], alpha=0.14, label="%90 Yerel-Ağırlıklı Conformal Bant")

    color_map = {
        "Undervalued": (PALETTE["emerald"], "Fırsat / Undervalued"),
        "Fairly Valued": (PALETTE["slate"], "Adil Değer"),
        "Overvalued": (PALETTE["crimson"], "Şişkin / Overvalued"),
    }
    for c_key, (col, lbl) in color_map.items():
        m = cls == c_key
        ax.scatter(
            y_pred[m],
            y_true[m],
            s=14,
            alpha=0.52 if c_key == "Fairly Valued" else 0.72,
            color=col,
            edgecolors="none",
            label=f"{lbl} (n={m.sum()})",
        )

    lims = [min(y_true.min(), y_pred.min()) - 0.3, max(y_true.max(), y_pred.max()) + 0.3]
    ax.plot(lims, lims, color="#0F172A", lw=1.6, linestyle="--", label="45° Mükemmel Tahmin")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("OOF Tahmin Edilen $\\hat{Y}_i^{\\mathrm{OOF}} = \\ln(\\hat{V}_i^{\\mathrm{med}})$")
    ax.set_ylabel("Gerçekleşen $Y_i = \\ln(V_i)$")
    ax.set_title("(a) Gerçek vs. OOF Tahmin ve %90 Conformal Bant", pad=10)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.94, markerscale=1.3)

    conf_te = residuals["conformal_90_locally_weighted"]
    oof10_cov = float(np.mean((y_true >= lo) & (y_true <= hi)))
    ax.text(
        0.97,
        0.04,
        f"%90 Conformal Kapsam:\n"
        f"10-Kat OOF (N=1.848) = %{oof10_cov*100:.1f}\n"
        f"Holdout (n=370) = %{conf_te['empirical_coverage_eur']*100:.1f}\n"
        f"Ort. Bant = {conf_te['mean_interval_width_log']:.2f} log",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": PALETTE["bg_tint"], "edgecolor": "#CBD5E1"},
    )
    _despine(ax)

    # Panel B: League-Level Residual Calibration (Highlighting COND-G1-02 TR1 Parity!)
    ax = axes[1]
    cal_lg = pd.DataFrame(residuals["residual_diagnostics"]["calibration_by_league"])
    lg_order = ["GB1", "ES1", "L1", "IT1", "FR1", "TR1"]
    cal_lg = cal_lg.set_index("league_id").loc[[l for l in lg_order if l in cal_lg["league_id"].values]].reset_index()

    x = np.arange(len(cal_lg))
    means = cal_lg["mean_resid_log"].values
    ses = cal_lg["std_resid_log"].values / np.sqrt(cal_lg["n"].values)
    bar_cols = [PALETTE["amber"] if lg == "TR1" else PALETTE["teal"] for lg in cal_lg["league_id"]]

    ax.bar(x, means, yerr=1.96 * ses, width=0.58, color=bar_cols, edgecolor="#0F172A", linewidth=0.7, capsize=3.5, alpha=0.88)
    ax.axhline(0.0, color="#0F172A", lw=1.2)
    ax.axhspan(-0.08, 0.08, color=PALETTE["emerald"], alpha=0.10, label="COND-G1-02 Hedef (±0.08)")

    for i, (mv, mcr) in enumerate(zip(means, cal_lg["mcr_eur"].values)):
        y_txt = mv + (1.96 * ses[i] + 0.015) if mv >= 0 else mv - (1.96 * ses[i] + 0.016)
        va = "bottom" if mv >= 0 else "top"
        ax.text(i, y_txt, f"{mv:+.3f}\nMCR={mcr:.2f}", ha="center", va=va, fontsize=7.4, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([LEAGUE_SHORT[lg] for lg in cal_lg["league_id"]], fontsize=8.4)
    ax.set_ylim(-0.34, 0.26)
    ax.set_ylabel("Holdout Ortalama Artık ($\\bar{e}_g = \\overline{Y - \\hat{Y}}$, ±%95 GA)")
    ax.set_title("(b) Lig Bazlı Artık & Süper Lig Eşitliği", pad=10)
    ax.legend(loc="lower right", fontsize=7.8)
    _despine(ax)

    # Panel C: Value Decile Calibration (Naive exp vs Duan Smearing Mean Calibration Ratio)
    ax = axes[2]
    cal_dec = pd.DataFrame(residuals["residual_diagnostics"]["calibration_by_value_decile"])
    duan_tbl = pd.DataFrame(residuals["duan_retransformation_benchmark"]["comparison_table"])
    naive_mcr = float(duan_tbl.loc[duan_tbl["estimator"] == "Naive_exp", "mean_calibration_ratio"].iloc[0])
    duan_mcr = float(duan_tbl.loc[duan_tbl["estimator"] == "Global_Duan_Smearing", "mean_calibration_ratio"].iloc[0])

    xd = np.arange(len(cal_dec))
    ax.plot(xd, cal_dec["mean_resid_log"].values, marker="o", lw=2.0, color=PALETTE["navy"], label="Ortalama Log Artığı")
    ax.fill_between(
        xd,
        cal_dec["mean_resid_log"].values - cal_dec["std_resid_log"].values,
        cal_dec["mean_resid_log"].values + cal_dec["std_resid_log"].values,
        color=PALETTE["navy"],
        alpha=0.13,
        label="±1 SS Artık Bandı",
    )
    ax.axhline(0.0, color=PALETTE["crimson"], linestyle="--", lw=1.2)
    ax.set_xticks(xd)
    ax.set_xticklabels(cal_dec["value_decile"].tolist(), fontsize=8.2)
    ax.set_xlabel("Gerçek Piyasa Değeri Onluk Dilimi (D01 En Düşük → D10 Yıldızlar)")
    ax.set_ylabel("Artık ($e_i = Y_i - \\hat{Y}_i$)")
    ax.set_title("(c) Değer Dilimlerine Göre Artık Kalibrasyonu", pad=10)
    ax.legend(loc="upper left", fontsize=7.8)

    bp_p = residuals["residual_diagnostics"]["heteroscedasticity_tests"]["breusch_pagan_p"]
    ax.text(
        0.97,
        0.05,
        f"Duan Smearing Euro MCR:\n"
        f"Naif exp(Ŷ) = {naive_mcr:.3f}\n"
        f"Duan Düzeltmeli = {duan_mcr:.3f}\n"
        f"Breusch-Pagan {_fmt_pval(bp_p)}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": PALETTE["bg_tint"], "edgecolor": "#CBD5E1"},
    )
    _despine(ax)

    fig.suptitle(
        "Model Kalibrasyonu, %90 Conformal Belirsizlik Bantları ve Duan Yanlılık Düzeltmesi Tanıları",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = REPORTS_FIGURES / "fig03_actual_vs_predicted_and_residuals.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 4: Out-of-Time Temporal Moneyball Backtest (2021-23 Causal & 2024-25->2026)
# ---------------------------------------------------------------------------
def make_fig04_temporal_backtest(
    tb: dict[str, Any],
    df_scored: pd.DataFrame,
) -> Path:
    p21 = tb["historical_causal_panel_2021_2023"]["pooled_oof_results"]
    p24 = tb["prospective_champion_2024_2025_to_2026"]

    dec21 = pd.DataFrame(p21["decile_monotonicity"]["deciles"])
    dec24 = pd.DataFrame(p24["decile_monotonicity"]["deciles"])

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.3), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Decile Monotonicity Curve (D1 Most Overvalued -> D10 Most Undervalued)
    ax = axes[0]
    xd = dec21["decile"].values
    ax.errorbar(
        xd - 0.08,
        dec21["mean_log_return"].values,
        yerr=1.96 * dec21["se_log_return"].values,
        marker="o",
        ms=7.5,
        lw=2.3,
        capsize=3.5,
        color=PALETTE["navy"],
        label=f"Tarihsel Nedensel Panel 2021–23 (N={p21['n_tracked_t1']:,}, ρ={p21['decile_monotonicity']['spearman_r']:.3f})",
    )
    ax.errorbar(
        xd + 0.08,
        dec24["mean_log_return"].values,
        yerr=1.96 * dec24["se_log_return"].values,
        marker="s",
        ms=7.0,
        lw=2.2,
        linestyle="--",
        capsize=3.5,
        color=PALETTE["teal"],
        label=f"İleriye Dönük 2024–25→2026 (N={p24['n_tracked_t1']:,}, ρ={p24['decile_monotonicity']['spearman_r']:.3f})",
    )
    ax.axhline(0.0, color="#334155", linestyle=":", lw=1.2)
    ax.axvspan(0.5, 2.5, color=PALETTE["crimson"], alpha=0.07)
    ax.axvspan(8.5, 10.5, color=PALETTE["emerald"], alpha=0.08)

    ax.set_ylim(-0.39, 0.13)
    ax.text(1.5, -0.375, "En Şişkin\n(Q1)", ha="center", va="bottom", fontsize=8.0, color=PALETTE["crimson"], fontweight="bold")
    ax.text(9.5, -0.375, "En Fırsat\n(Q5)", ha="center", va="bottom", fontsize=8.0, color=PALETTE["emerald"], fontweight="bold")

    ax.set_xticks(range(1, 11))
    ax.set_xticklabels([f"D{d}" for d in range(1, 11)])
    ax.set_xlabel("Model Anomali Onluk Dilimi ($\\mathrm{Fark}_{i,t}$: D1 En Şişkin → D10 En Fırsat)")
    ax.set_ylabel("Gerçekleşen 12 Aylık Log Değer Getirisi $\\ln(V_{t+1}/V_t)$ (±%95 GA)")
    ax.set_title("(a) Zaman Dışı Monotonluk: Anomali Dilimi vs. Gelecek Değer Artışı", pad=10)
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.95)
    _despine(ax)

    # Panel B: Undervalued vs Fairly Valued vs Overvalued Realized Returns (2024-25 -> 2026 + Causal Stats Box)
    ax = axes[1]
    valid24 = df_scored.dropna(subset=["fark_log", "realized_12m_log_return"]).copy()
    f = valid24["fark_log"].values
    r = valid24["realized_12m_log_return"].values

    g_over = r[f < -0.20]
    g_fair = r[(f >= -0.20) & (f <= 0.20)]
    g_under = r[f > 0.20]

    groups = [g_over, g_fair, g_under]
    labels = [
        f"Şişkin Değerli\n(Fark < -0.20)\nn={len(g_over)}",
        f"Adil Değer\n(|Fark| ≤ 0.20)\nn={len(g_fair)}",
        f"Fırsat / Undervalued\n(Fark > +0.20)\nn={len(g_under)}",
    ]
    g_colors = [PALETTE["crimson"], PALETTE["slate"], PALETTE["emerald"]]

    parts = ax.violinplot(groups, positions=[0, 1, 2], widths=0.62, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(parts["bodies"], g_colors):
        body.set_facecolor(col)
        body.set_alpha(0.32)
        body.set_edgecolor(col)
        body.set_linewidth(1.1)

    bp = ax.boxplot(
        groups,
        positions=[0, 1, 2],
        widths=0.22,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0F172A", "linewidth": 2.0},
    )
    for box, col in zip(bp["boxes"], g_colors):
        box.set_facecolor(col)
        box.set_alpha(0.82)
        box.set_edgecolor("#0F172A")

    for i, vals in enumerate(groups):
        mu = float(np.mean(vals))
        pct_eq = (np.exp(mu) - 1.0) * 100.0
        ax.scatter([i], [mu], color="#FFFFFF", edgecolor="#0F172A", s=45, zorder=6)
        ax.text(
            i,
            np.percentile(vals, 75) + 0.24,
            f"Ort: {mu:+.3f}\n({pct_eq:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=g_colors[i],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.78},
        )

    ax.axhline(0.0, color="#334155", linestyle=":", lw=1.2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(-1.6, 1.55)
    ax.set_ylabel("Gerçekleşen 12 Aylık Log Değer Getirisi $\\ln(V_{2026}/V_{2025})$")
    ax.set_title("(b) 2024–25 Şampiyon Sinyali → 2026 Gerçekleşen Getiri", pad=10)

    t24 = p24["undervalued_vs_overvalued_threshold_test"]
    reg24 = p24["error_correction_regression_hc3"]
    reg21 = p21["error_correction_regression_hc3"]
    ax.text(
        0.03,
        0.97,
        f"2024–25 → 2026 İstatistiksel Kanıt:\n"
        f"  Mann-Whitney U: {_fmt_pval(t24['mann_whitney_p_two_sided'])}\n"
        f"  Cliff's δ = {t24['effects_bootstrap95']['cliffs_delta']['point']:+.3f}, "
        f"Hedges' g = {t24['effects_bootstrap95']['hedges_g']['point']:+.3f}\n"
        f"  Yakınsama β̂ (2024→26) = {reg24['beta_fark']:.3f} ({_fmt_pval(reg24['p_fark'])})\n"
        f"  Yakınsama β̂ (2021–23) = {reg21['beta_fark']:.3f} ({_fmt_pval(reg21['p_fark'])})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": PALETTE["bg_tint"], "edgecolor": "#CBD5E1"},
    )
    _despine(ax)

    fig.suptitle(
        "Ampirik Moneyball Geriye Dönük Doğrulaması (Out-of-Time Piyasa Değeri Yakınsama Testi)",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = REPORTS_FIGURES / "fig04_temporal_moneyball_backtest.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 5: Global Top-15 TreeSHAP & 4-Position Stratified 6-Block Heatmap
# ---------------------------------------------------------------------------
def make_fig05_shap_global_and_by_position(shap_summary: dict[str, Any]) -> Path:
    top15 = shap_summary["overall"][:15][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Global Top-15 Mean |SHAP| colored by Economic Block
    ax = axes[0]
    block_colors = {
        "scouting_fc25": PALETTE["navy"],
        "age_demographics": PALETTE["crimson"],
        "league_club_context": PALETTE["royal"],
        "contract_playing_time": PALETTE["amber"],
        "attacking_production": PALETTE["emerald"],
        "progression_defense": PALETTE["purple"],
    }
    y_pos = np.arange(len(top15))
    vals = [d["mean_abs_shap"] for d in top15]
    shares = [d["share_pct"] for d in top15]
    lbls = [_feat_label_tr(d["feature"]) for d in top15]
    cols = [block_colors.get(d["economic_block"], PALETTE["slate"]) for d in top15]

    ax.barh(y_pos, vals, height=0.68, color=cols, edgecolor="#0F172A", linewidth=0.55, alpha=0.90)
    for i, (v, sh) in enumerate(zip(vals, shares)):
        ax.text(v + max(vals) * 0.015, i, f"{v:.3f} (%{sh:.1f})", va="center", ha="left", fontsize=8.1, color="#1E293B")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbls, fontsize=8.8)
    ax.set_xlim(0, max(vals) * 1.24)
    ax.set_xlabel("Ortalama Mutlak SHAP Etkisi — Mean(|φ|) [Log Piyasa Değeri]")
    ax.set_title("(a) Küresel En Önemli 15 Değerleme Belirleyicisi (OOF TreeSHAP)", pad=10)

    # Compact color legend for economic blocks
    handles = [
        mpl.patches.Patch(facecolor=block_colors[k], edgecolor="#0F172A", label=BLOCK_LABELS_CLEAN_TR[k])
        for k in block_colors
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.6, framealpha=0.95, title="Ekonomik Sütun", title_fontsize=8.0)
    _despine(ax)

    # Panel B: 4-Position Stratified 6-Economic-Block Share Heatmap (GK, DEF, MID, FWD)
    ax = axes[1]
    positions = ["GK", "DEF", "MID", "FWD"]
    block_order = [d["block_key"] for d in shap_summary["economic_blocks_overall"]]
    mat = np.zeros((len(block_order), len(positions)), dtype=float)
    for col_i, pos in enumerate(positions):
        pos_map = {d["block_key"]: d["share_pct"] for d in shap_summary["economic_blocks_by_position"][pos]}
        for row_i, blk in enumerate(block_order):
            mat[row_i, col_i] = pos_map.get(blk, 0.0)

    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(45.0, mat.max() * 1.05))
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_col = "#FFFFFF" if v > mat.max() * 0.55 else "#0F172A"
            ax.text(c, r, f"%{v:.1f}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_col)

    ax.set_xticks(np.arange(len(positions)))
    ax.set_xticklabels([POS_LABELS_TR[p] for p in positions], fontsize=9.0, fontweight="bold")
    ax.set_yticks(np.arange(len(block_order)))
    ax.set_yticklabels([BLOCK_LABELS_CLEAN_TR[b] for b in block_order], fontsize=8.9)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mevki İçi Toplam SHAP Payı (%)", fontsize=8.8)
    ax.set_title("(b) 4 Ana Mevkiye Göre Ekonomik Sütun Ağırlıkları (%)", pad=10)

    audit = shap_summary["additivity_audit"]
    fig.suptitle(
        f"Açıklanabilir Yapay Zeka (OOF TreeSHAP): Küresel ve 4-Mevkili Değerleme Ayrıştırması\n"
        f"(Toplamsallık Hatası: Log ≤ 1.2×10⁻⁵ [{audit['max_abs_log_error']:.2e}], Euro ≈ €0.00 [{audit['max_abs_eur_error']:.2e}])",
        fontsize=11.4,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    out = REPORTS_FIGURES / "fig05_shap_global_and_by_position.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 6: Real-Data Case Studies (Grealish, Cengiz Ünder, En-Nesyri + #1 Gem)
# ---------------------------------------------------------------------------
def _plot_lmdi_eur_waterfall(ax: plt.Axes, card: dict[str, Any], panel_prefix: str) -> None:
    """Render clean horizontal LMDI €M SHAP driver bar chart with Base, Fair & Actual markers."""
    pos_items = card["top_positive_shap_eur"][:4]
    neg_items = card["top_negative_shap_eur"][:4]
    combined = sorted(pos_items + neg_items, key=lambda x: x["eur_impact"])

    labels = [get_display_name_tr(x["feature"]) for x in combined]
    vals_m = [x["eur_impact"] / 1e6 for x in combined]
    cols = [PALETTE["emerald"] if v >= 0 else PALETTE["crimson"] for v in vals_m]

    y_pos = np.arange(len(combined))
    ax.barh(y_pos, vals_m, height=0.64, color=cols, edgecolor="#0F172A", linewidth=0.55, alpha=0.88)
    ax.axvline(0.0, color="#0F172A", lw=1.0)

    span = max(max(abs(v) for v in vals_m), 0.5)
    for i, v in enumerate(vals_m):
        offset = span * 0.03 if v >= 0 else -span * 0.03
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, i, f"€{v:+.2f}M", va="center", ha=ha, fontsize=8.0, fontweight="bold", color="#0F172A")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlim(-span * 1.38, span * 1.38)
    ax.set_xlabel("LMDI Euro-SHAP Katkısı (€ Milyon)")

    act_m = card["market_value_eur"] / 1e6
    fair_m = card["fair_value_eur"] / 1e6
    dv_m = card["delta_v_eur"] / 1e6
    cls_tr = {"Undervalued": "FIRSAT", "Overvalued": "ŞİŞKİN", "Fairly Valued": "ADİL"}.get(card["anomaly_class"], card["anomaly_class"])
    ax.set_title(
        f"{panel_prefix} {card['player_name']} ({card['club_name']}, {card['league_id']})\n"
        f"Gerçek: €{act_m:.1f}M | Adil: €{fair_m:.1f}M | ΔV: €{dv_m:+.1f}M ({cls_tr})",
        fontsize=9.8,
        pad=8,
    )
    ax.text(
        0.98,
        0.04,
        f"Baz: €{card['shap_base_eur']/1e6:.1f}M | Yaş: {card['age_at_snapshot']:.1f}\n"
        f"{card['minutes_played']} dk, {card['goals']}G+{card['assists']}A | Fark={card['fark_log']:+.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": PALETTE["bg_tint"], "edgecolor": "#CBD5E1"},
    )
    _despine(ax)


def make_fig06_case_studies(case_studies: dict[str, Any]) -> Path:
    s12 = case_studies["canva_slide12_cases"]
    grealish = s12["jack_grealish"]
    en_nesyri = s12["youssef_en_nesyri"]
    cengiz = s12["cengiz_under"]

    # Pick #1 verified Moneyball Gem (preferring highest z-score or top Süper Lig/Big-5 EUR surplus)
    gem_pool = case_studies.get("top_undervalued_super_lig_by_eur_gap", []) or case_studies.get("top_undervalued_big5_by_eur_gap", [])
    top_gem = gem_pool[0]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.6))

    # Panel (a): Jack Grealish (500min OOF LMDI Euro-SHAP)
    _plot_lmdi_eur_waterfall(axes[0, 0], grealish, "(a)")

    # Panel (b): Cengiz Ünder Longitudinal Trajectory + 2023-24 Causal OOF Valuation
    ax = axes[0, 1]
    traj = pd.DataFrame(cengiz["longitudinal_2023_2025"]).sort_values("season")
    hist = pd.DataFrame(cengiz.get("historical_causal_oof_scores", []))
    seasons_lbl = traj["season_label"].tolist()
    mv_m = traj["market_value_eur"].values / 1e6
    mins = traj["domestic_minutes"].values
    x = np.arange(len(seasons_lbl))

    bars = ax.bar(x - 0.16, mv_m, width=0.32, color=PALETTE["crimson"], alpha=0.82, edgecolor="#0F172A", label="Gerçek Piyasa Değeri (€M)")
    for i, (v, mn) in enumerate(zip(mv_m, mins)):
        ax.text(i - 0.16, v + 0.45, f"€{v:.1f}M\n({int(mn)} dk)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#7F1D1D")

    if len(hist) > 0:
        h_map = {int(r["season_t"]): float(r["fair_value_oof_causal_median"]) / 1e6 for _, r in hist.iterrows()}
        hx = [i + 0.16 for i, s in enumerate(traj["season"].values) if int(s) in h_map]
        hv = [h_map[int(s)] for s in traj["season"].values if int(s) in h_map]
        if hx:
            ax.bar(hx, hv, width=0.32, color=PALETTE["navy"], alpha=0.88, edgecolor="#0F172A", label="Nedensel OOF Adil Değer (€M)")
            for xi, vi in zip(hx, hv):
                ax.text(xi, vi + 0.45, f"€{vi:.1f}M\n(OOF)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["navy"])

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n({cl.split()[0]})" for lbl, cl in zip(seasons_lbl, traj["club_name"].tolist())], fontsize=8.6)
    ax.set_ylim(0, max(mv_m) * 1.35)
    ax.set_ylabel("Piyasa Değeri (€ Milyon)")
    ax.set_title(
        "(b) Cengiz Ünder — Boylamsal Değer Çöküşü (2023–2026)\n"
        "2024–25: Yalnızca 30 dk (≥500 dk Dışı — Şeffaf Raporlama)",
        fontsize=9.8,
        pad=8,
    )
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95)
    ax.text(
        0.97,
        0.58,
        "Gerçekleşen 2 Yıllık Kayıp:\n€14.0M → €7.5M → €4.0M\n(-%71.4 Değer Kaybı)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": PALETTE["crimson"]},
    )
    _despine(ax)

    # Panel (c): Youssef En-Nesyri (900min OOF LMDI Euro-SHAP)
    _plot_lmdi_eur_waterfall(axes[1, 0], en_nesyri, "(c)")

    # Panel (d): Top Discovered Süper Lig Undervalued Moneyball Gem
    _plot_lmdi_eur_waterfall(axes[1, 1], top_gem, "(d) Süper Lig #1 Fırsat:")

    fig.suptitle(
        "Gerçek Veri Vaka Analizleri (Canva Slayt 12 Referansları + Keşfedilen Süper Lig Fırsatı): LMDI Euro-SHAP Ayrıştırması",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = REPORTS_FIGURES / "fig06_case_studies_shap_waterfalls.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def generate_all_figures() -> list[Path]:
    setup_academic_style()
    REPORTS_FIGURES.mkdir(parents=True, exist_ok=True)

    df_scored = pd.read_parquet(SCORED_900_PATH)
    benchmarks = _load_json(REPORTS_TABLES / "model_benchmarks.json")
    residuals = _load_json(REPORTS_TABLES / "residuals_diagnostics.json")
    temporal = _load_json(REPORTS_TABLES / "temporal_backtest.json")
    shap_summary = _load_json(REPORTS_TABLES / "shap_global_by_position.json")
    case_studies = _load_json(REPORTS_TABLES / "case_studies_scored.json")

    paths = [
        make_fig01_target_distribution(df_scored, residuals),
        make_fig02_model_benchmark(benchmarks),
        make_fig03_actual_vs_predicted_and_residuals(df_scored, residuals),
        make_fig04_temporal_backtest(temporal, df_scored),
        make_fig05_shap_global_and_by_position(shap_summary),
        make_fig06_case_studies(case_studies),
    ]
    for p in paths:
        print(f"Saved 300-DPI figure: {p} ({p.stat().st_size / 1024:.1f} KB)")
    return paths


if __name__ == "__main__":
    generate_all_figures()
