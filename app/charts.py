"""Institutional Swiss-editorial dark Plotly visualization library with mobile-safe touch ergonomics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.styles import (
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    ACCENT_SLATE,
    ACCENT_STEEL,
    BG_CANVAS,
    BORDER_SUBTLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

_UI_REV = "2026-12-27-pro1"

# Shared touch-friendly Plotly configuration (disables obstructing floating toolbar on mobile)
PLOTLY_CONFIG: dict[str, Any] = {"displayModeBar": False, "responsive": True}

_PLOT_BG = "rgba(17, 19, 23, 0.92)"
_GRID_COLOR = "rgba(255, 255, 255, 0.06)"
_ZERO_COLOR = "rgba(255, 255, 255, 0.18)"
_SANS_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
_MONO_FAMILY = "IBM Plex Mono, Consolas, monospace"

# Restrained institutional neutral ramp for multi-series charts
_NEUTRAL_1 = "#94A3B8"
_NEUTRAL_2 = "#64748B"
_NEUTRAL_3 = "#475569"
_NEUTRAL_4 = "#3F3F46"


def _apply_editorial_layout(fig: go.Figure, height: int = 365, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=13.0, color=TEXT_PRIMARY, family=_SANS_FAMILY),
            x=0.01,
            y=0.97,
        )
        if title
        else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=_PLOT_BG,
        font=dict(color=TEXT_SECONDARY, family=_SANS_FAMILY, size=11.0),
        height=height,
        margin=dict(l=18, r=26, t=46 if title else 22, b=36),
        hoverlabel=dict(
            bgcolor=BG_CANVAS,
            bordercolor=BORDER_SUBTLE,
            font=dict(family=_MONO_FAMILY, size=11.0, color=TEXT_PRIMARY),
        ),
        legend=dict(
            bgcolor="rgba(0, 0, 0, 0)",
            borderwidth=0,
            font=dict(size=10.5, color=TEXT_SECONDARY, family=_SANS_FAMILY),
        ),
        xaxis=dict(
            gridcolor=_GRID_COLOR,
            zerolinecolor=_ZERO_COLOR,
            tickfont=dict(family=_MONO_FAMILY, size=10.0, color=TEXT_MUTED),
            title_font=dict(family=_SANS_FAMILY, size=11.0, color=TEXT_SECONDARY),
        ),
        yaxis=dict(
            gridcolor=_GRID_COLOR,
            zerolinecolor=_ZERO_COLOR,
            tickfont=dict(family=_MONO_FAMILY, size=10.0, color=TEXT_SECONDARY),
            title_font=dict(family=_SANS_FAMILY, size=11.0, color=TEXT_SECONDARY),
        ),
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
            name=f"{pos} Medyanı",
            line=dict(color=TEXT_MUTED, width=1.4, dash="dot"),
            fillcolor="rgba(113, 113, 122, 0.10)",
            hovertemplate="<b>%{theta}</b><br>Medyan: %{r:.1f}/100<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=p_vals,
            theta=labels,
            fill="toself",
            name=player_name,
            line=dict(color=ACCENT_EMERALD, width=2.2),
            fillcolor="rgba(34, 197, 94, 0.16)",
            marker=dict(size=5.5, color=ACCENT_EMERALD, line=dict(width=1.0, color=BG_CANVAS)),
            hovertemplate="<b>%{theta}</b><br>Oyuncu: %{r:.1f}/100<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"6 Eksenli Profil · {pos} Medyanına Karşı",
            font=dict(size=12.5, color=TEXT_PRIMARY, family=_SANS_FAMILY),
            x=0.01,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor=BG_CANVAS,
            bordercolor=BORDER_SUBTLE,
            font=dict(family=_MONO_FAMILY, size=10.5, color=TEXT_PRIMARY),
        ),
        polar=dict(
            bgcolor=_PLOT_BG,
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[25, 50, 75, 100],
                tickfont=dict(size=9, color=TEXT_MUTED, family=_MONO_FAMILY),
                gridcolor="rgba(255, 255, 255, 0.08)",
                linecolor=BORDER_SUBTLE,
            ),
            angularaxis=dict(
                tickfont=dict(size=10.0, color=TEXT_SECONDARY, family=_SANS_FAMILY),
                gridcolor="rgba(255, 255, 255, 0.07)",
                linecolor=BORDER_SUBTLE,
            ),
        ),
        height=305,
        margin=dict(l=34, r=34, t=42, b=32),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.20,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10.0, color=TEXT_SECONDARY, family=_SANS_FAMILY),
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
    """Horizontal diverging LMDI €M SHAP chart with safe horizontal padding."""
    feats = list(reversed(local_shap["top_features"]))
    labels = [f["label_tr"] for f in feats]
    vals_m = [f["shap_eur_m"] for f in feats]
    colors = [ACCENT_EMERALD if v >= 0 else ACCENT_CORAL for v in vals_m]
    texts = [f"{'+' if v >= 0 else ''}€{v:.2f}M" for v in vals_m]

    base_m = local_shap["base_value_eur"] / 1e6
    fair_m = local_shap["fair_value_eur"] / 1e6
    actual_m = actual_mv_eur / 1e6
    ci_txt = (
        f" · %90 GA €{ci_low_eur/1e6:.1f}M–€{ci_high_eur/1e6:.1f}M"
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
            cliponaxis=False,
            textfont=dict(size=10.0, color=TEXT_PRIMARY, family=_MONO_FAMILY),
            hovertemplate="<b>%{y}</b><br>LMDI Katkı: %{text}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color="rgba(255,255,255,0.22)")
    _apply_editorial_layout(
        fig,
        height=350,
        title=(
            f"SHAP Değerleme Açıklaması · {player_name}<br>"
            f"<span style='font-size:10px;color:{TEXT_MUTED}'>"
            f"Taban €{base_m:.1f}M → Adil €{fair_m:.1f}M{ci_txt} · TM €{actual_m:.1f}M"
            f"</span>"
        ),
    )

    max_abs = max((abs(v) for v in vals_m), default=1.0)
    lo_x = min(0.0, min(vals_m, default=0.0)) - max_abs * 0.30
    hi_x = max(0.0, max(vals_m, default=0.0)) + max_abs * 0.30
    fig.update_xaxes(range=[lo_x, hi_x], title="Adil Piyasa Değerine Katkı (€M, LMDI)")
    fig.update_layout(
        margin=dict(l=10, r=52, t=58, b=32),
        yaxis_title="",
    )
    return fig


def build_anomaly_scatter_chart(
    df: pd.DataFrame,
    highlight_ids: list[int] | None = None,
) -> go.Figure:
    """Interactive Actual vs Fair Market Value log-log scatter plot with bottom mobile-safe legend."""
    sub = df.copy()
    sub["mv_m"] = sub["market_value_eur"] / 1e6
    sub["fv_m"] = sub["fair_value_eur"] / 1e6
    sub["dv_m"] = sub["delta_v_eur"] / 1e6

    label_col = "anomaly_label_tr" if "anomaly_label_tr" in sub.columns else "anomaly_class"
    color_map = {
        "Yüksek Fırsat": ACCENT_EMERALD,
        "Fırsat": "#4ADE80",
        "Adil Değer": "#52525B",
        "Şişkin Değerli": "#FB7185",
        "Aşırı Şişkin": ACCENT_CORAL,
        "Undervalued": ACCENT_EMERALD,
        "Fairly Valued": "#52525B",
        "Overvalued": ACCENT_CORAL,
    }

    fig = go.Figure()
    for lbl, grp in sub.groupby(label_col):
        c = color_map.get(str(lbl), ACCENT_SLATE)
        fig.add_trace(
            go.Scatter(
                x=grp["mv_m"],
                y=grp["fv_m"],
                mode="markers",
                name=str(lbl),
                marker=dict(size=6.2, color=c, opacity=0.76, line=dict(width=0.35, color=BG_CANVAS)),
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

    lo = max(0.05, float(min(sub["mv_m"].min(), sub["fv_m"].min())))
    hi = float(max(sub["mv_m"].max(), sub["fv_m"].max())) * 1.12
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Adil Fiyatlama (V = V̂)",
            line=dict(color=ACCENT_GOLD, width=1.5, dash="dash"),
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
                    textfont=dict(size=10.0, color=TEXT_PRIMARY, family=_SANS_FAMILY),
                    marker=dict(size=11, color=ACCENT_GOLD, symbol="diamond", line=dict(width=1.0, color=BG_CANVAS)),
                )
            )

    _apply_editorial_layout(fig, height=455, title="Piyasa Değeri vs. ML Adil Değeri (Log-Log)")
    fig.update_xaxes(type="log", title="Transfermarkt Değeri V_i (€M, Log)")
    fig.update_yaxes(type="log", title="Duan-Düzeltmeli Adil Değer V̂_i (€M, Log)")
    fig.update_layout(
        margin=dict(l=18, r=18, t=46, b=72),
        legend=dict(orientation="h", y=-0.24, x=0.5, xanchor="center"),
    )
    return fig


def build_case_study_trajectory_chart(traj_df: pd.DataFrame, player_name: str) -> go.Figure:
    """Dual-axis 2023-26 market value & domestic minutes chart for reference case audits."""
    t = traj_df.sort_values("season")
    max_mv = float((t["market_value_eur"] / 1e6).max()) if not t.empty else 10.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=t["season_label"],
            y=t["domestic_minutes"],
            name="Lig Dakikası",
            marker=dict(color="rgba(148, 163, 184, 0.22)", line=dict(color=_NEUTRAL_2, width=1.0)),
            yaxis="y2",
            hovertemplate="<b>%{x}</b><br>Lig Dakikası: %{y:,} dk<extra></extra>",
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
            textfont=dict(color=TEXT_PRIMARY, size=10.0, family=_MONO_FAMILY),
            line=dict(color=ACCENT_GOLD, width=2.4),
            marker=dict(size=7.5, color=ACCENT_GOLD, line=dict(width=1.0, color=BG_CANVAS)),
            hovertemplate="<b>%{x}</b><br>Piyasa Değeri: €%{y:.1f}M<extra></extra>",
        )
    )
    _apply_editorial_layout(fig, height=255, title=f"{player_name} · 2023–2026 Değer & Süre")
    fig.update_layout(
        margin=dict(l=16, r=22, t=40, b=46),
        yaxis=dict(
            title="€M",
            gridcolor=_GRID_COLOR,
            range=[0, max(5.0, max_mv * 1.28)],
            tickfont=dict(family=_MONO_FAMILY, size=9.5, color=TEXT_MUTED),
        ),
        yaxis2=dict(
            title="Dk",
            overlaying="y",
            side="right",
            showgrid=False,
            rangemode="tozero",
            tickfont=dict(family=_MONO_FAMILY, size=9.5, color=TEXT_MUTED),
        ),
        legend=dict(orientation="h", y=-0.30, x=0.5, xanchor="center"),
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
            colors.append(_NEUTRAL_1)
        else:
            colors.append(_NEUTRAL_4)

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
                thickness=1.2,
            ),
            text=[f"{r2s[i]:.4f}" for i in order],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=TEXT_PRIMARY, size=10.0, family=_MONO_FAMILY),
            hovertemplate="<b>%{y}</b><br>Test R²: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.80,
        line_dash="dash",
        line_color=ACCENT_GOLD,
        annotation_text="Hedef (0.80)",
        annotation_position="top right",
        annotation_font=dict(color=ACCENT_GOLD, size=10.0, family=_MONO_FAMILY),
    )
    _apply_editorial_layout(fig, height=385, title="Holdout Test R² Kıyaslaması (%95 Bootstrap GA)")
    fig.update_xaxes(range=[max(0.4, min(r2s) - 0.08), min(1.05, max(r2s) + 0.10)], title="Test R² (Log Ölçek)")
    fig.update_layout(margin=dict(l=12, r=52, t=48, b=32))
    return fig


def build_modality_ablation_chart(bench_json: dict[str, Any]) -> go.Figure:
    """4-Stage Modality Ablation (A -> B -> C -> D) incremental Test R² lift."""
    abl = bench_json.get("ablations_and_tracks", {}).get("modality_ablation_6league", [])
    if not abl:
        return go.Figure()
    tr_names = {
        "Modality_A_Demo_League_Club_6L": "A: Demografi",
        "Modality_AB_Plus_TM_MatchPerf_6L": "+B: TM Maç",
        "Modality_ABC_Plus_FC25_Scout_6L": "+C: EA FC 25",
        "Modality_ABCD_Plus_FBref_6L": "+D: FBref",
    }
    labels = [tr_names.get(r["ablation"], r["ablation"].replace("6League_", "")) for r in abl]
    r2s = [float(r["test_r2_log"]) for r in abl]
    n_feats = [int(r["n_features"]) for r in abl]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=r2s,
            marker=dict(color=[_NEUTRAL_4, _NEUTRAL_3, _NEUTRAL_1, ACCENT_EMERALD][: len(labels)]),
            text=[f"{v:.4f}<br>({nf} öz.)" for v, nf in zip(r2s, n_feats)],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=TEXT_PRIMARY, size=10.0, family=_MONO_FAMILY),
            hovertemplate="<b>%{x}</b><br>Test R²: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(y=0.80, line_dash="dash", line_color=ACCENT_GOLD)
    _apply_editorial_layout(fig, height=385, title="4 Aşamalı Veri Katmanı Ablasyonu (6 Lig · Test R²)")
    fig.update_yaxes(range=[0.0, min(1.08, max(r2s) + 0.16)], title="Holdout Test R²")
    fig.update_layout(margin=dict(l=18, r=18, t=50, b=34))
    return fig


def build_4pos_shap_block_chart(shap_global: dict[str, Any]) -> go.Figure:
    """Stacked 100% economic-block SHAP importance across GK, DEF, MID, FWD."""
    by_pos = shap_global.get("economic_blocks_by_position", {})
    positions = ["GK", "DEF", "MID", "FWD"]
    pos_tr = {"GK": "Kaleci (GK)", "DEF": "Defans (DEF)", "MID": "Orta Saha (MID)", "FWD": "Forvet (FWD)"}
    block_colors = {
        "scouting_fc25": ACCENT_EMERALD,
        "age_demographics": ACCENT_GOLD,
        "attacking_production": ACCENT_CORAL,
        "league_club_context": _NEUTRAL_1,
        "progression_defense": _NEUTRAL_2,
        "contract_playing_time": _NEUTRAL_4,
    }

    if not by_pos:
        return go.Figure()

    first_pos = next(iter(by_pos.values()))
    block_order = [(b["block_key"], b["block_name_tr"]) for b in first_pos]

    fig = go.Figure()
    for bkey, blabel in block_order:
        ys = []
        for p in positions:
            bdict = {b["block_key"]: b["share_pct"] for b in by_pos.get(p, [])}
            ys.append(bdict.get(bkey, 0.0))
        bar_col = block_colors.get(bkey, _NEUTRAL_2)
        txt_col = BG_CANVAS if bar_col in (ACCENT_EMERALD, ACCENT_GOLD, _NEUTRAL_1) else TEXT_PRIMARY
        fig.add_trace(
            go.Bar(
                name=blabel,
                x=[pos_tr[p] for p in positions],
                y=ys,
                marker=dict(color=bar_col),
                text=[f"{v:.1f}%" if v >= 7.5 else "" for v in ys],
                textposition="inside",
                textfont=dict(color=txt_col, size=9.5, family=_MONO_FAMILY),
                hovertemplate="<b>%{x}</b><br>" + blabel + ": %{y:.1f}%<extra></extra>",
            )
        )

    _apply_editorial_layout(fig, height=390, title="4 Ana Mevkide Ekonomik SHAP Blok Payları (%)")
    fig.update_layout(
        barmode="stack",
        yaxis_title="SHAP Payı (%)",
        margin=dict(l=18, r=14, t=48, b=70),
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center"),
    )
    return fig


def build_temporal_decile_chart(bt_cohort: dict[str, Any], title: str) -> go.Figure:
    """10-Decile realized 12-month return monotonicity chart."""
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
            f"D1 → D10 | Decile Spearman ρ = {rho:.3f} · "
            f"HC3 β₁ = {float(hc3.get('beta_fark', 0.0)):.3f} (p = {float(hc3.get('p_fark', 1.0)):.2e})"
        )
    else:
        pcorr = bt_cohort.get("player_level_correlation", {})
        stat_sub = (
            f"D1 → D10 | Decile Spearman ρ = {rho:.3f} · "
            f"Oyuncu r = {float(pcorr.get('spearman_r', 0.0)):.3f} (p = {float(pcorr.get('spearman_p', 1.0)):.2e})"
        )

    fig = go.Figure(
        go.Bar(
            x=xs,
            y=ys,
            marker=dict(color=colors),
            text=[f"{v:+.1f}%" for v in ys],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=TEXT_PRIMARY, size=9.5, family=_MONO_FAMILY),
            hovertemplate="<b>%{x}</b><br>12 Aylık Getiri: %{y:+.1f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_color=_ZERO_COLOR, line_width=1.1)
    _apply_editorial_layout(
        fig,
        height=360,
        title=(
            f"{title}<br>"
            f"<span style='font-size:10px;color:{TEXT_MUTED}'>{stat_sub}</span>"
        ),
    )
    y_lo = min(0.0, min(ys)) - max(abs(min(ys)), 10.0) * 0.24
    y_hi = max(0.0, max(ys)) + max(abs(max(ys)), 10.0) * 0.24
    fig.update_yaxes(range=[y_lo, y_hi], title="12 Aylık Değer Değişimi (%)")
    fig.update_layout(margin=dict(l=18, r=16, t=58, b=30))
    return fig


def build_pareto_frontier_chart(pareto_df: pd.DataFrame) -> go.Figure:
    """Budget Pareto Frontier comparing 0-1 ILP Optimum vs Greedy Baselines."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pareto_df["budget_eur_m"],
            y=pareto_df["ilp_objective"],
            mode="lines+markers",
            name="0-1 ILP Optimum",
            line=dict(color=ACCENT_EMERALD, width=2.6),
            marker=dict(size=7, color=ACCENT_EMERALD, line=dict(width=1.0, color=BG_CANVAS)),
            hovertemplate="Bütçe: €%{x:.0f}M<br>0-1 ILP Z*: %{y:.3f}<extra></extra>",
        )
    )
    if "greedy_objective" in pareto_df.columns:
        fig.add_trace(
            go.Scatter(
                x=pareto_df["budget_eur_m"],
                y=pareto_df["greedy_objective"],
                mode="lines+markers",
                name="Açgözlü: Değer/€",
                line=dict(color=ACCENT_GOLD, width=2.0, dash="dash"),
                marker=dict(size=6, symbol="diamond", color=ACCENT_GOLD),
                hovertemplate="Bütçe: €%{x:.0f}M<br>Açgözlü Z: %{y:.3f}<extra></extra>",
            )
        )
    if "greedy_top_objective" in pareto_df.columns:
        fig.add_trace(
            go.Scatter(
                x=pareto_df["budget_eur_m"],
                y=pareto_df["greedy_top_objective"],
                mode="lines+markers",
                name="Açgözlü: Yıldız Önce",
                line=dict(color=ACCENT_CORAL, width=1.8, dash="dot"),
                marker=dict(size=6, symbol="x", color=ACCENT_CORAL),
                hovertemplate="Bütçe: €%{x:.0f}M<br>Yıldız Önce Z: %{y:.3f}<extra></extra>",
            )
        )
    _apply_editorial_layout(fig, height=360, title="Bütçe Pareto Etkin Sınırı (0-1 ILP vs. Açgözlü)")
    fig.update_xaxes(title="Maksimum Bütçe B_max (€M)")
    fig.update_yaxes(title="Amaç Fonksiyonu Değeri (Z*)")
    fig.update_layout(
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center"),
        margin=dict(l=18, r=18, t=46, b=62),
    )
    return fig


def build_weight_tradeoff_chart(weight_df: pd.DataFrame) -> go.Figure:
    """Dual-metric (w1, w2) trade-off frontier: Avg Performance vs Total Financial Opportunity."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=weight_df["w1_perf"],
            y=weight_df["avg_perf_score"],
            mode="lines+markers",
            name="Ort. Performans (0–100)",
            line=dict(color=_NEUTRAL_1, width=2.4),
            marker=dict(size=6.5, color=_NEUTRAL_1, line=dict(width=1.0, color=BG_CANVAS)),
            hovertemplate="w₁=%{x:.2f}<br>Ort. Perf: %{y:.1f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weight_df["w1_perf"],
            y=weight_df["total_delta_v_eur_m"],
            mode="lines+markers",
            name="Net Fırsat ∑ΔV (€M)",
            line=dict(color=ACCENT_EMERALD, width=2.4, dash="dot"),
            marker=dict(size=6.5, symbol="square", color=ACCENT_EMERALD),
            yaxis="y2",
            hovertemplate="w₁=%{x:.2f}<br>∑ΔV: €%{y:+.1f}M<extra></extra>",
        )
    )
    _apply_editorial_layout(fig, height=360, title="Amaç Ağırlık Ödünleşimi (w₁ Performans ↔ w₂ Fırsat)")
    fig.update_layout(
        xaxis_title="Performans Ağırlığı (w₁)",
        yaxis=dict(title="Ort. Performans", gridcolor=_GRID_COLOR, tickfont=dict(family=_MONO_FAMILY, size=10.0, color=TEXT_MUTED)),
        yaxis2=dict(title="Net Fırsat ∑ΔV (€M)", overlaying="y", side="right", showgrid=False, tickfont=dict(family=_MONO_FAMILY, size=10.0, color=ACCENT_EMERALD)),
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center"),
        margin=dict(l=18, r=32, t=46, b=62),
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
            marker=dict(color=[ACCENT_EMERALD, _NEUTRAL_1, ACCENT_GOLD, ACCENT_CORAL][: len(xs)]),
            text=[f"{v:.3f}<br>({p:+.1f}%)" for v, p in zip(ys, pcts)],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=TEXT_PRIMARY, size=10.0, family=_MONO_FAMILY),
            hovertemplate="<b>%{x}</b><br>Z*: %{y:.3f}<extra></extra>",
        )
    )
    _apply_editorial_layout(fig, height=360, title="TFF Yabancı Kontenjanı Karşı-Olgusal Maliyeti")
    fig.update_yaxes(title="Optimal Amaç Değeri (Z*)", range=[0, max(ys) * 1.24 if ys else 10])
    fig.update_layout(margin=dict(l=18, r=16, t=50, b=36))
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
        "Mode_B_Position_Calibrated": "Mod B: Kalibre",
        "Mode_B0_Proposal_Baseline_xGxA": "Mod B0: Ham xG+xA",
        "Mode_A_Slide15_Pure_Anomaly": "Mod A: Saf ΔV",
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
                cliponaxis=False,
                textfont=dict(color=TEXT_PRIMARY, size=9.5, family=_MONO_FAMILY),
                hovertemplate="<b>%{x}</b><br>" + lbl + ": %{y:.1f}/100<extra></extra>",
            )
        )

    _apply_editorial_layout(fig, height=360, title="Amaç Fonksiyonu Ablasyonu · Mevki Kalite Dengesi")
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 114], title="Ort. Kalibre Performans"),
        legend=dict(orientation="h", y=-0.26, x=0.5, xanchor="center"),
        margin=dict(l=18, r=16, t=46, b=62),
    )
    return fig


def build_custom_squad_score_chart(eval_report: dict[str, Any]) -> go.Figure:
    """Horizontal pillar breakdown chart for the Custom Squad Builder Score (0-100)."""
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
            text=[f"{s:.1f}" for s in scores],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=TEXT_PRIMARY, size=10.0, family=_MONO_FAMILY),
            hovertemplate="<b>%{y}</b><br>Puan: %{x:.1f} / 100<extra></extra>",
        )
    )
    fig.add_vline(
        x=70.0,
        line_dash="dash",
        line_color=ACCENT_STEEL,
        line_width=1.2,
        annotation_text="Referans 70",
        annotation_position="top right",
        annotation_font=dict(color=TEXT_MUTED, size=9.5, family=_MONO_FAMILY),
    )
    _apply_editorial_layout(fig, height=270, title="Kadro Değerlendirme Skoru · 5 Boyutlu Kırılım")
    fig.update_xaxes(range=[0, 116], title="Puan (0–100)")
    fig.update_layout(margin=dict(l=10, r=44, t=42, b=30))
    return fig
