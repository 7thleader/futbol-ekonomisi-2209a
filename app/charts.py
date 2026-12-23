"""Interactive Plotly dark-theme visualization library for the Streamlit Decision Support System."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.styles import (
    ACCENT_CORAL,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    ACCENT_PURPLE,
    BG_DARK,
    BORDER_SUBTLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

_UI_REV = "2026-12-23-r3"


def _apply_dark_layout(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT_PRIMARY), x=0.01) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(color=TEXT_SECONDARY, family="Inter, Segoe UI, sans-serif", size=11.5),
        height=height,
        margin=dict(l=20, r=20, t=42 if title else 22, b=28),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.65)",
            bordercolor=BORDER_SUBTLE,
            borderwidth=1,
            font=dict(size=10.5, color=TEXT_PRIMARY),
        ),
        xaxis=dict(gridcolor="rgba(51,65,85,0.45)", zerolinecolor=BORDER_SUBTLE),
        yaxis=dict(gridcolor="rgba(51,65,85,0.45)", zerolinecolor=BORDER_SUBTLE),
    )
    return fig


def build_player_radar_chart(
    player_name: str,
    radar_profile: dict[str, Any],
) -> go.Figure:
    """Position-aware 6-axis Radar comparing inspected player vs position median."""
    labels = radar_profile["labels"] + [radar_profile["labels"][0]]
    p_vals = radar_profile["player_values"] + [radar_profile["player_values"][0]]
    m_vals = radar_profile["position_median_values"] + [radar_profile["position_median_values"][0]]
    pos = radar_profile["position_group"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=m_vals,
            theta=labels,
            fill="toself",
            name=f"{pos} Havuz Medyanı",
            line=dict(color=TEXT_MUTED, width=1.6, dash="dot"),
            fillcolor="rgba(148, 163, 184, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=p_vals,
            theta=labels,
            fill="toself",
            name=player_name,
            line=dict(color=ACCENT_EMERALD, width=2.5),
            fillcolor="rgba(16, 185, 129, 0.28)",
            marker=dict(size=6, color=ACCENT_EMERALD),
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Oyuncu Profili vs. {pos} Medyanı",
            font=dict(size=13.5, color=TEXT_PRIMARY),
            x=0.02,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="rgba(15,23,42,0.55)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=9, color=TEXT_MUTED),
                gridcolor="rgba(51,65,85,0.65)",
                linecolor=BORDER_SUBTLE,
            ),
            angularaxis=dict(
                tickfont=dict(size=10.5, color=TEXT_PRIMARY),
                gridcolor="rgba(51,65,85,0.55)",
                linecolor=BORDER_SUBTLE,
            ),
        ),
        height=315,
        margin=dict(l=35, r=35, t=42, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.16,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10.5, color=TEXT_PRIMARY),
        ),
    )
    return fig


def build_local_shap_chart(
    local_shap: dict[str, Any],
    player_name: str,
    actual_mv_eur: float,
    ci_low_eur: float | None = None,
    ci_high_eur: float | None = None,
) -> go.Figure:
    """Horizontal diverging LMDI €M SHAP chart faithful to Canva Slides 13 & 17."""
    feats = list(reversed(local_shap["top_features"]))
    labels = [f["label_tr"] for f in feats]
    vals_m = [f["shap_eur_m"] for f in feats]
    colors = [ACCENT_EMERALD if v >= 0 else ACCENT_CORAL for v in vals_m]
    texts = [f"{'+' if v >= 0 else ''}€{v:.2f}M" for v in vals_m]

    base_m = local_shap["base_value_eur"] / 1e6
    fair_m = local_shap["fair_value_eur"] / 1e6
    actual_m = actual_mv_eur / 1e6
    ci_txt = (
        f" [%90 GA: €{ci_low_eur/1e6:.1f}M–€{ci_high_eur/1e6:.1f}M]"
        if (ci_low_eur is not None and ci_high_eur is not None)
        else ""
    )

    fig = go.Figure(
        go.Bar(
            x=vals_m,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=texts,
            textposition="outside",
            textfont=dict(size=10.5, color=TEXT_PRIMARY),
            hovertemplate="<b>%{y}</b><br>LMDI Etki: %{text}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.3, line_color=TEXT_MUTED)
    _apply_dark_layout(
        fig,
        height=355,
        title=(
            f"SHAP Değerleme Açıklaması — {player_name}<br>"
            f"<span style='font-size:10.5px;color:{TEXT_MUTED}'>"
            f"Taban: €{base_m:.1f}M → Adil Değer: €{fair_m:.1f}M{ci_txt} | Güncel TM: €{actual_m:.1f}M"
            f"</span>"
        ),
    )
    fig.update_layout(
        margin=dict(l=10, r=55, t=58, b=26),
        xaxis_title="Adil Piyasa Değerine Katkı (Milyon €, LMDI)",
        yaxis_title="",
    )
    return fig


def build_anomaly_scatter_chart(
    df: pd.DataFrame,
    highlight_ids: list[int] | None = None,
) -> go.Figure:
    """Interactive Actual vs Fair Market Value log-log Moneyball scatter plot."""
    sub = df.copy()
    sub["mv_m"] = sub["market_value_eur"] / 1e6
    sub["fv_m"] = sub["fair_value_eur"] / 1e6
    sub["dv_m"] = sub["delta_v_eur"] / 1e6

    label_col = "anomaly_label_tr" if "anomaly_label_tr" in sub.columns else "anomaly_class"
    color_map = {
        "Yüksek Fırsat": ACCENT_EMERALD,
        "Fırsat": "#34D399",
        "Adil Değer": TEXT_MUTED,
        "Şişkin Değerli": "#FB7185",
        "Aşırı Şişkin": ACCENT_CORAL,
        "Undervalued": ACCENT_EMERALD,
        "Fairly Valued": TEXT_MUTED,
        "Overvalued": ACCENT_CORAL,
    }

    fig = go.Figure()
    for lbl, grp in sub.groupby(label_col):
        c = color_map.get(str(lbl), ACCENT_CYAN)
        fig.add_trace(
            go.Scatter(
                x=grp["mv_m"],
                y=grp["fv_m"],
                mode="markers",
                name=str(lbl),
                marker=dict(size=6.5, color=c, opacity=0.72, line=dict(width=0.3, color=BG_DARK)),
                customdata=np.stack(
                    [
                        grp["player_name"],
                        grp["club_name"],
                        grp["league_id"],
                        grp["position_group"],
                        grp["age_at_snapshot"],
                        grp["dv_m"],
                        grp["fark_log"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]} · %{customdata[2]})<br>"
                    "Mevki: %{customdata[3]} | Yaş: %{customdata[4]:.1f}<br>"
                    "Güncel: €%{x:.2f}M → Adil: €%{y:.2f}M<br>"
                    "ΔV: €%{customdata[5]:+.2f}M | Fark_log: %{customdata[6]:+.3f}<extra></extra>"
                ),
            )
        )

    # 45-degree fair pricing diagonal
    lo = max(0.05, float(min(sub["mv_m"].min(), sub["fv_m"].min())))
    hi = float(max(sub["mv_m"].max(), sub["fv_m"].max())) * 1.1
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Adil Fiyatlama (V = V̂)",
            line=dict(color=ACCENT_GOLD, width=1.6, dash="dash"),
        )
    )

    if highlight_ids:
        hl = sub[sub["player_id"].isin(highlight_ids)]
        if not hl.empty:
            fig.add_trace(
                go.Scatter(
                    x=hl["mv_m"],
                    y=hl["fv_m"],
                    mode="markers+text",
                    name="Vaka Çalışmaları",
                    text=hl["player_name"],
                    textposition="top center",
                    textfont=dict(size=10, color=ACCENT_GOLD),
                    marker=dict(size=12, color=ACCENT_GOLD, symbol="star", line=dict(width=1.2, color=BG_DARK)),
                )
            )

    _apply_dark_layout(fig, height=460, title="Güncel Piyasa Değeri vs. ML Adil Değeri (Log-Log Ölçek)")
    fig.update_xaxes(type="log", title="Güncel Transfermarkt Değeri V_i (€M, Log)")
    fig.update_yaxes(type="log", title="Duan-Düzeltmeli ML Adil Değeri V̂_i (€M, Log)")
    return fig


def build_case_study_trajectory_chart(traj_df: pd.DataFrame, player_name: str) -> go.Figure:
    """Dual-axis 2023-26 market value & domestic minutes chart for Canva Slide 12 cases."""
    t = traj_df.sort_values("season")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=t["season_label"],
            y=t["domestic_minutes"],
            name="Lig Dakikası",
            marker=dict(color="rgba(56, 189, 248, 0.35)", line=dict(color=ACCENT_CYAN, width=1.2)),
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t["season_label"],
            y=t["market_value_eur"] / 1e6,
            mode="lines+markers+text",
            name="Piyasa Değeri (€M)",
            text=[f"€{v/1e6:.1f}M" for v in t["market_value_eur"]],
            textposition="top center",
            textfont=dict(color=ACCENT_GOLD, size=11),
            line=dict(color=ACCENT_GOLD, width=3.0),
            marker=dict(size=9, color=ACCENT_GOLD),
        )
    )
    _apply_dark_layout(fig, height=280, title=f"{player_name} — 2023–2026 Değerleme ve Süre Seyri")
    fig.update_layout(
        yaxis=dict(title="Piyasa Değeri (€M)", gridcolor="rgba(51,65,85,0.45)"),
        yaxis2=dict(
            title="Lig Dakikası",
            overlaying="y",
            side="right",
            showgrid=False,
            rangemode="tozero",
        ),
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
    )
    return fig


def build_model_benchmark_chart(bench_json: dict[str, Any]) -> go.Figure:
    """Holdout Test R² comparison across linear & Optuna GBDT + Stacking models with 95% Bootstrap CIs."""
    models = bench_json.get("models", {})
    champ = bench_json.get("run_metadata", {}).get("champion_model", "")
    names, r2s, err_hi, err_lo, colors = [], [], [], [], []
    for mname, md in models.items():
        b = md.get("holdout_test_bootstrap95", {}).get("r2_log", {})
        pt = float(b.get("point", 0.0))
        lo = float(b.get("ci95_low", pt))
        hi = float(b.get("ci95_high", pt))
        names.append(mname)
        r2s.append(pt)
        err_hi.append(max(0.0, hi - pt))
        err_lo.append(max(0.0, pt - lo))
        if mname == champ:
            colors.append(ACCENT_EMERALD)
        elif mname in ("CatBoost", "XGBoost", "LightGBM", "Stacking_SLSQP_Convex", "Stacking_NNLS_Ridge"):
            colors.append(ACCENT_CYAN)
        else:
            colors.append(TEXT_MUTED)

    order = np.argsort(r2s)
    fig = go.Figure(
        go.Bar(
            x=[r2s[i] for i in order],
            y=[names[i] for i in order],
            orientation="h",
            marker=dict(color=[colors[i] for i in order]),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[err_hi[i] for i in order],
                arrayminus=[err_lo[i] for i in order],
                color=TEXT_PRIMARY,
                thickness=1.4,
            ),
            text=[f"{r2s[i]:.4f}" for i in order],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=10.5),
        )
    )
    fig.add_vline(
        x=0.80,
        line_dash="dash",
        line_color=ACCENT_GOLD,
        annotation_text="TÜBİTAK Hedefi (R² = 0.80)",
        annotation_position="top right",
        annotation_font=dict(color=ACCENT_GOLD, size=10.5),
    )
    _apply_dark_layout(fig, height=390, title="Holdout Test R² Kıyaslaması (%95 Bootstrap Güven Aralığı)")
    fig.update_xaxes(range=[max(0.4, min(r2s) - 0.08), min(1.0, max(r2s) + 0.06)], title="Test R² (Log Ölçek)")
    return fig


def build_modality_ablation_chart(bench_json: dict[str, Any]) -> go.Figure:
    """4-Stage Modality Ablation (A -> B -> C -> D) incremental Test R² lift."""
    abl = bench_json.get("ablations_and_tracks", {}).get("modality_ablation_6league", [])
    if not abl:
        return go.Figure()
    tr_names = {
        "Modality_A_Demo_League_Club_6L": "A: Demografi & Lig",
        "Modality_AB_Plus_TM_MatchPerf_6L": "+B: TM Maç Perf.",
        "Modality_ABC_Plus_FC25_Scout_6L": "+C: EA FC 25",
        "Modality_ABCD_Plus_FBref_6L": "+D: FBref İleri",
    }
    labels = [tr_names.get(r["ablation"], r["ablation"].replace("6League_", "")) for r in abl]
    r2s = [float(r["test_r2_log"]) for r in abl]
    n_feats = [int(r["n_features"]) for r in abl]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=r2s,
            marker=dict(color=[TEXT_MUTED, ACCENT_CYAN, ACCENT_PURPLE, ACCENT_EMERALD][: len(labels)]),
            text=[f"R²={v:.4f}<br>({nf} öz.)" for v, nf in zip(r2s, n_feats)],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=10.5),
        )
    )
    fig.add_hline(y=0.80, line_dash="dash", line_color=ACCENT_GOLD)
    _apply_dark_layout(fig, height=350, title="4 Aşamalı Veri Katmanı Ablasyonu (6 Lig — Test R²)")
    fig.update_yaxes(range=[0.0, min(1.02, max(r2s) + 0.12)], title="Holdout Test R²")
    return fig


def build_4pos_shap_block_chart(shap_global: dict[str, Any]) -> go.Figure:
    """Stacked 100% economic-block SHAP importance across GK, DEF, MID, FWD."""
    by_pos = shap_global.get("economic_blocks_by_position", {})
    positions = ["GK", "DEF", "MID", "FWD"]
    pos_tr = {"GK": "Kaleci (GK)", "DEF": "Defans (DEF)", "MID": "Orta Saha (MID)", "FWD": "Forvet (FWD)"}
    block_colors = {
        "age_demographics": ACCENT_GOLD,
        "league_club_context": ACCENT_CYAN,
        "attacking_production": ACCENT_CORAL,
        "progression_defense": ACCENT_PURPLE,
        "scouting_fc25": ACCENT_EMERALD,
        "contract_playing_time": "#64748B",
    }

    if not by_pos:
        return go.Figure()

    # Collect unique blocks
    first_pos = next(iter(by_pos.values()))
    block_order = [(b["block_key"], b["block_name_tr"]) for b in first_pos]

    fig = go.Figure()
    for bkey, blabel in block_order:
        ys = []
        for p in positions:
            bdict = {b["block_key"]: b["share_pct"] for b in by_pos.get(p, [])}
            ys.append(bdict.get(bkey, 0.0))
        fig.add_trace(
            go.Bar(
                name=blabel,
                x=[pos_tr[p] for p in positions],
                y=ys,
                marker=dict(color=block_colors.get(bkey, ACCENT_CYAN)),
                text=[f"{v:.1f}%" if v >= 7.0 else "" for v in ys],
                textposition="inside",
                textfont=dict(color=BG_DARK, size=10, weight="bold"),
            )
        )

    _apply_dark_layout(fig, height=385, title="4 Ana Mevkide 6 Ekonomik SHAP Bloğunun Göreli Ağırlığı (%)")
    fig.update_layout(barmode="stack", yaxis_title="SHAP Payı (%)", legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    return fig


def build_temporal_decile_chart(bt_cohort: dict[str, Any], title: str) -> go.Figure:
    """10-Decile realized 12-month log/percentage return monotonicity chart."""
    decs = bt_cohort.get("decile_monotonicity", {}).get("deciles", [])
    if not decs:
        return go.Figure()
    xs = [f"D{d['decile']}" for d in decs]
    ys = [float(d["mean_pct_return"]) for d in decs]
    colors = [ACCENT_CORAL if v < 0 else ACCENT_EMERALD for v in ys]

    rho = bt_cohort.get("decile_monotonicity", {}).get("spearman_r", 0.0)
    hc3 = bt_cohort.get("error_correction_regression_hc3")
    if hc3:
        stat_sub = (
            f"D1 (En Şişkin) → D10 (En Fırsat) | Decile Spearman ρ = {rho:.3f} | "
            f"HC3 Hata-Düzeltme β₁ = {float(hc3.get('beta_fark', 0.0)):.3f} (p = {float(hc3.get('p_fark', 1.0)):.2e})"
        )
    else:
        pcorr = bt_cohort.get("player_level_correlation", {})
        stat_sub = (
            f"D1 (En Şişkin) → D10 (En Fırsat) | Decile Spearman ρ = {rho:.3f} | "
            f"Oyuncu Spearman r = {float(pcorr.get('spearman_r', 0.0)):.3f} (p = {float(pcorr.get('spearman_p', 1.0)):.2e})"
        )

    fig = go.Figure(
        go.Bar(
            x=xs,
            y=ys,
            marker=dict(color=colors),
            text=[f"{v:+.1f}%" for v in ys],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=10),
        )
    )
    fig.add_hline(y=0.0, line_color=TEXT_MUTED, line_width=1.2)
    _apply_dark_layout(
        fig,
        height=370,
        title=(
            f"{title}<br>"
            f"<span style='font-size:10.5px;color:{TEXT_MUTED}'>{stat_sub}</span>"
        ),
    )
    fig.update_layout(margin=dict(l=20, r=20, t=58, b=28), yaxis_title="Gerçekleşen 12 Aylık Değer Değişimi (%)")
    return fig


def build_pareto_frontier_chart(pareto_df: pd.DataFrame) -> go.Figure:
    """Budget Pareto Frontier comparing 0-1 ILP Global Optimum vs Greedy Baseline."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pareto_df["budget_eur_m"],
            y=pareto_df["ilp_objective"],
            mode="lines+markers",
            name="0-1 ILP Küresel Optimum",
            line=dict(color=ACCENT_EMERALD, width=3.0),
            marker=dict(size=8, color=ACCENT_EMERALD),
        )
    )
    if "greedy_objective" in pareto_df.columns:
        fig.add_trace(
            go.Scatter(
                x=pareto_df["budget_eur_m"],
                y=pareto_df["greedy_objective"],
                mode="lines+markers",
                name="Açgözlü: Değer/€ Oranı",
                line=dict(color=ACCENT_GOLD, width=2.2, dash="dash"),
                marker=dict(size=7, symbol="diamond", color=ACCENT_GOLD),
            )
        )
    if "greedy_top_objective" in pareto_df.columns:
        fig.add_trace(
            go.Scatter(
                x=pareto_df["budget_eur_m"],
                y=pareto_df["greedy_top_objective"],
                mode="lines+markers",
                name="Açgözlü: Yıldız Önce (Slayt 14)",
                line=dict(color=ACCENT_CORAL, width=2.0, dash="dot"),
                marker=dict(size=6.5, symbol="x", color=ACCENT_CORAL),
            )
        )
    _apply_dark_layout(fig, height=370, title="Bütçe Pareto Etkin Sınırı: 0-1 ILP vs. Açgözlü (Greedy) Sezgisel")
    fig.update_xaxes(title="Maksimum Bütçe B_max (€M)")
    fig.update_yaxes(title="Toplam Amaç Fonksiyonu Değeri (Z*)")
    return fig


def build_weight_tradeoff_chart(weight_df: pd.DataFrame) -> go.Figure:
    """Dual-metric (w1, w2) trade-off frontier: Avg Performance vs Total Financial Opportunity."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=weight_df["w1_perf"],
            y=weight_df["avg_perf_score"],
            mode="lines+markers",
            name="Kadro Ort. Performans Skoru (0–100)",
            line=dict(color=ACCENT_CYAN, width=2.8),
            marker=dict(size=7),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weight_df["w1_perf"],
            y=weight_df["total_delta_v_eur_m"],
            mode="lines+markers",
            name="Toplam Finansal Fırsat ∑ΔV (€M)",
            line=dict(color=ACCENT_EMERALD, width=2.8, dash="dot"),
            marker=dict(size=7, symbol="square"),
            yaxis="y2",
        )
    )
    _apply_dark_layout(fig, height=360, title="Amaç Ağırlık Duyarlılığı (w₁ Performans ↔ w₂ = 1−w₁ Fırsat)")
    fig.update_layout(
        xaxis_title="Performans Ağırlığı (w₁)",
        yaxis=dict(title="Ort. Performans (0–100)", gridcolor="rgba(51,65,85,0.45)"),
        yaxis2=dict(title="Toplam Net Fırsat ∑ΔV (€M)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
    )
    return fig


def build_tff_policy_chart(tff_df: pd.DataFrame) -> go.Figure:
    """TFF foreign quota counterfactual bar chart."""
    labels_map = {
        "OPEN_MONEYBALL": "Serbest Pazar\n(Kısıtsız)",
        "TFF_2024_25_STANDARD": "TFF 2024–25\n(14 Yabancı)",
        "TFF_2025_26_12_PLUS_2": "TFF 2025–26\n(12+2 U23)",
        "TFF_LEGACY_8_PLUS_3": "TFF Eski 8+3\n(Kıyas)",
    }
    xs = [labels_map.get(p, p) for p in tff_df["foreign_rule_preset"]]
    ys = tff_df["objective_value"].tolist()
    pcts = tff_df["shadow_cost_pct"].tolist()

    fig = go.Figure(
        go.Bar(
            x=xs,
            y=ys,
            marker=dict(color=[ACCENT_EMERALD, ACCENT_CYAN, ACCENT_GOLD, ACCENT_CORAL][: len(xs)]),
            text=[f"Z={v:.3f}<br>({p:+.1f}%)" for v, p in zip(ys, pcts)],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=10.5),
        )
    )
    _apply_dark_layout(fig, height=360, title="TFF Yabancı Kontenjanı Karşı-Olgusal Gölge Maliyeti")
    fig.update_yaxes(title="Optimal Amaç Değeri (Z*)", range=[0, max(ys) * 1.18 if ys else 10])
    return fig


def build_objective_ablation_chart(ablation_df: pd.DataFrame) -> go.Figure:
    """Grouped positional quality comparison proving perf_score_0_100 fixes GK/DEF collapse under xG+xA."""
    pos_cols = [
        ("gk_avg_perf", "Kaleci (GK)"),
        ("def_avg_perf", "Defans (DEF)"),
        ("mid_avg_perf", "Orta Saha (MID)"),
        ("fwd_avg_perf", "Forvet (FWD)"),
    ]
    mode_labels = {
        "Mode_B_Position_Calibrated": "Mod B: Mevkiye Kalibre (Önerilen)",
        "Mode_B0_Proposal_Baseline_xGxA": "Mod B0: Ham xG+xA (Ablasyon)",
        "Mode_A_Slide15_Pure_Anomaly": "Mod A: Saf Anomali ΔV (Slayt 15)",
    }
    mode_colors = [ACCENT_EMERALD, ACCENT_CORAL, ACCENT_GOLD]

    fig = go.Figure()
    for idx, row in ablation_df.iterrows():
        lbl = mode_labels.get(str(row["mode_label"]), str(row["mode_label"]))
        fig.add_trace(
            go.Bar(
                name=lbl,
                x=[p[1] for p in pos_cols],
                y=[float(row[p[0]]) for p in pos_cols],
                marker=dict(color=mode_colors[idx % len(mode_colors)]),
                text=[f"{float(row[p[0]]):.1f}" for p in pos_cols],
                textposition="outside",
                textfont=dict(color=TEXT_PRIMARY, size=10),
            )
        )

    _apply_dark_layout(fig, height=370, title="Amaç Fonksiyonu Ablasyonu: Mevkilere Göre Kalite Dengesi (0–100)")
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 110], title="Ort. Kalibre Performans (0–100)"))
    return fig


def build_custom_squad_score_chart(eval_report: dict[str, Any]) -> go.Figure:
    """Horizontal pillar breakdown chart for the Custom Squad Builder Overall Score (0-100)."""
    pillars = eval_report.get("pillars", [])
    if not pillars:
        return go.Figure()

    labels = [f"{p['label_tr']} (%{int(round(p['weight'] * 100))})" for p in reversed(pillars)]
    scores = [float(p["score"]) for p in reversed(pillars)]
    colors = [
        ACCENT_EMERALD if s >= 72.0 else (ACCENT_GOLD if s >= 52.0 else ACCENT_CORAL)
        for s in scores
    ]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{s:.1f} / 100" for s in scores],
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY, size=10.5),
            hovertemplate="<b>%{y}</b><br>Puan: %{x:.1f} / 100<extra></extra>",
        )
    )
    fig.add_vline(x=70.0, line_dash="dash", line_color=ACCENT_CYAN, line_width=1.2)
    _apply_dark_layout(fig, height=285, title="Overall Kadro Skoru — 5 Boyutlu Kırılım (0–100)")
    fig.update_xaxes(range=[0, 115], title="Puan (0–100)")
    fig.update_layout(margin=dict(l=10, r=55, t=42, b=24))
    return fig
