"""Tab 3: Finansal Anomali Tarayıcısı & Canva Slayt 12 Vaka Analizi (Grealish, Ünder, En-Nesyri)."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.charts import (
    build_anomaly_scatter_chart,
    build_case_study_trajectory_chart,
    build_local_shap_chart,
    build_player_radar_chart,
)
from app.data_loader import (
    LEAGUE_LABELS_TR,
    compute_player_radar_profile,
    extract_player_local_shap,
)
from app.styles import (
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    fmt_eur_m,
    fmt_pct,
    render_player_dossier_header,
    render_section_header,
)

_UI_REV = "2026-12-26-ux1"


def render_tab_scouting(
    scored_900: pd.DataFrame,
    scored_500: pd.DataFrame | None,
    shap_900: pd.DataFrame | None,
    shap_500: pd.DataFrame | None,
    case_studies_long: pd.DataFrame | None,
    case_studies_json: dict[str, Any] | None,
) -> None:
    """Render Moneyball financial anomaly explorer and real-data Canva Slide 12 case study audits."""
    render_section_header(
        title="🎯 Canva Slayt 12 Referans Vaka Denetimleri",
        eyebrow="GERÇEK OOF + LMDI SHAP VAKA DOSYALARI",
        subtitle=(
            "Sunumdaki üç referans vaka (Jack Grealish, Cengiz Ünder, Youssef En-Nesyri) sabit sayılar yerine "
            "doğrudan sıfır-sızıntılı 10-Katlı Out-of-Fold ML tahminleri, %90 Conformal aralıkları ve 2023–2026 "
            "gerçek Transfermarkt tarihçesiyle denetlenmektedir."
        ),
    )

    slide12 = (case_studies_json or {}).get("canva_slide12_cases", {})
    case_specs = [
        ("jack_grealish", 203460, "Jack Grealish", "İngiliz Primi & İtibar Histerezisi"),
        ("cengiz_under", 341647, "Cengiz Ünder", "Çöken Yerli Kıtlık Primi & Süreklilik"),
        ("youssef_en_nesyri", 433049, "Youssef En-Nesyri", "Saf Gol Verimliliği vs. Süper Lig İskontosu"),
    ]

    cols = st.columns(3, gap="medium")
    for col, (ckey, pid, pname, subtitle) in zip(cols, case_specs):
        with col:
            with st.container(border=True):
                card = slide12.get(ckey) or {}
                has_live_score = "fair_value_eur" in card and card.get("fair_value_eur") is not None

                if has_live_score:
                    mv = float(card["market_value_eur"])
                    fv = float(card["fair_value_eur"])
                    dv = float(card["delta_v_eur"])
                    z = float(card.get("anomaly_z_score", 0.0))
                    cls = str(card.get("anomaly_class", ""))
                    badge_cls = "badge-emerald" if dv >= 0 else "badge-coral"
                    badge_txt = f"{cls} (z={z:+.2f})"
                    accent_bar = ACCENT_EMERALD if dv >= 0 else ACCENT_CORAL
                else:
                    badge_cls = "badge-gold"
                    badge_txt = "2024–25: 30 Dk · 2023–24 OOF"
                    accent_bar = ACCENT_GOLD

                head_html = (
                    f'<div style="border-top:2.5px solid {accent_bar};padding-top:0.5rem;margin-bottom:0.55rem;">'
                    '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.4rem;flex-wrap:wrap;">'
                    f'<div style="font-size:1.06rem;font-weight:800;color:#F8FAFC;">{html.escape(pname)}</div>'
                    f'<span class="{badge_cls} mono-num">{html.escape(badge_txt)}</span>'
                    "</div>"
                    f'<div style="font-size:0.78rem;color:#94A3B8;margin-top:0.2rem;">{html.escape(subtitle)}</div>'
                    "</div>"
                )
                st.markdown(head_html, unsafe_allow_html=True)

                if has_live_score:
                    m1, m2 = st.columns(2, gap="small")
                    m1.metric("2024–25 TM Değeri", fmt_eur_m(mv))
                    m2.metric("ML Adil Değer (V̂)", fmt_eur_m(fv), fmt_eur_m(dv, signed=True))

                    meta_line = (
                        f"{card.get('club_name')} ({card.get('league_id')}) · "
                        f"{card.get('minutes_played')} dk · {card.get('goals')}G {card.get('assists')}A · "
                        f"Havuz: {card.get('cohort')}"
                    )
                    st.caption(meta_line)

                    if card.get("future_market_value_eur") is not None:
                        ret_val = float(card.get("realized_12m_pct_return", 0.0))
                        ret_col = ACCENT_EMERALD if ret_val >= 0 else ACCENT_CORAL
                        shift_html = (
                            '<div class="case-shift-box">'
                            '<span style="color:#94A3B8;font-weight:700;">2024–25 → 2026 Gerçekleşen</span>'
                            f'<span class="mono-num" style="font-weight:800;color:{ret_col};">'
                            f'{fmt_eur_m(card["future_market_value_eur"])} ({fmt_pct(ret_val, signed=True)})'
                            "</span>"
                            "</div>"
                        )
                        st.markdown(shift_html, unsafe_allow_html=True)
                    else:
                        st.markdown(
                            '<div class="case-shift-box">'
                            '<span style="color:#94A3B8;font-weight:700;">2026 İzleme</span>'
                            '<span class="mono-num" style="color:#CBD5E1;">Tarihsel seri aşağıda</span>'
                            "</div>",
                            unsafe_allow_html=True,
                        )
                else:
                    hist = card.get("historical_causal_oof_scores", [])
                    if hist:
                        last_h = hist[-1]
                        m1, m2 = st.columns(2, gap="small")
                        m1.metric(
                            f"{last_h['season_t']}–{str(last_h['season_t']+1)[-2:]} Gerçek TM",
                            fmt_eur_m(last_h["market_value_t"]),
                        )
                        m2.metric(
                            "Nedensel OOF (V̂)",
                            fmt_eur_m(last_h["fair_value_oof_causal_median"]),
                            f"Fark: {last_h['fark_log_t']:+.2f}",
                        )
                    if card.get("note"):
                        st.caption(str(card["note"])[:145] + ("…" if len(str(card["note"])) > 145 else ""))
                    st.markdown(
                        '<div class="case-shift-box">'
                        '<span style="color:#94A3B8;font-weight:700;">2024–25 → 2026 Dönüşüm</span>'
                        '<span class="mono-num" style="font-weight:700;color:#F59E0B;">30 dk eşik altı · Düşüş teyitli</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )

                if case_studies_long is not None:
                    traj = case_studies_long[case_studies_long["player_id"] == pid]
                    if not traj.empty:
                        st.plotly_chart(
                            build_case_study_trajectory_chart(traj, pname),
                            width="stretch",
                            config={"displayModeBar": False},
                        )

    # 2. Interactive Moneyball Scatter & Scout Explorer
    render_section_header(
        title="📊 Küresel Finansal Anomali Haritası & Fırsat Tarayıcısı (6 Lig)",
        eyebrow="LOG-LOG MONEYBALL TARAYICI",
    )
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.45, 1.0, 0.95, 1.15], vertical_alignment="bottom")
        with f1:
            sel_leagues = st.multiselect(
                "Lig Filtresi",
                options=list(LEAGUE_LABELS_TR.keys()),
                default=list(LEAGUE_LABELS_TR.keys()),
                format_func=lambda x: LEAGUE_LABELS_TR[x],
                key="scout_leagues",
            )
        with f2:
            sel_pos = st.multiselect(
                "Mevki Filtresi",
                options=["GK", "DEF", "MID", "FWD"],
                default=["GK", "DEF", "MID", "FWD"],
                key="scout_pos",
            )
        with f3:
            max_age_f = st.slider("Maks. Yaş", 18, 38, 34, key="scout_age")
        with f4:
            max_mv_f = st.slider("Maks. Piyasa Değeri (€M)", 1, 200, 120, key="scout_mv")

        filtered = scored_900[
            scored_900["league_id"].isin(sel_leagues)
            & scored_900["position_group"].isin(sel_pos)
            & (scored_900["age_at_snapshot"] <= max_age_f)
            & (scored_900["market_value_eur"] <= max_mv_f * 1e6)
        ].copy()

        if filtered.empty:
            st.warning("Seçilen filtrelerle eşleşen oyuncu bulunamadı.")
            return

        n_under_f = int((filtered["delta_v_eur"] > 0).sum())
        n_over_f = int((filtered["delta_v_eur"] < 0).sum())
        st.markdown(
            f'<div class="telemetry-bar" style="margin-top:0.35rem;margin-bottom:0.4rem;">'
            f'<span class="badge-cyan mono-num">{len(filtered):,} / {len(scored_900):,} oyuncu</span>'
            f'<span class="badge-emerald mono-num">ΔV &gt; 0: {n_under_f:,}</span>'
            f'<span class="badge-coral mono-num">ΔV &lt; 0: {n_over_f:,}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            build_anomaly_scatter_chart(filtered, highlight_ids=[433049, 203460]),
            width="stretch",
        )

    # Top Undervalued vs Overvalued side-by-side tables
    t_left, t_right = st.columns(2, gap="medium")
    disp_cols = [
        "player_name",
        "club_name",
        "league_id",
        "canonical_sub_pos",
        "age_at_snapshot",
        "minutes_played",
        "perf_score_0_100",
        "market_value_eur",
        "fair_value_eur",
        "delta_v_eur",
        "fark_log",
        "anomaly_z_score",
    ]
    disp_cols = [c for c in disp_cols if c in filtered.columns]

    def _fmt_scout_table(sub: pd.DataFrame) -> pd.DataFrame:
        out = sub[disp_cols].copy()
        for mc in ("market_value_eur", "fair_value_eur", "delta_v_eur"):
            if mc in out.columns:
                out[mc] = (out[mc] / 1e6).round(2)
        if "age_at_snapshot" in out.columns:
            out["age_at_snapshot"] = out["age_at_snapshot"].round(1)
        if "perf_score_0_100" in out.columns:
            out["perf_score_0_100"] = out["perf_score_0_100"].round(1)
        if "fark_log" in out.columns:
            out["fark_log"] = out["fark_log"].round(3)
        if "anomaly_z_score" in out.columns:
            out["anomaly_z_score"] = out["anomaly_z_score"].round(2)
        return out.rename(
            columns={
                "player_name": "Oyuncu",
                "club_name": "Kulüp",
                "league_id": "Lig",
                "canonical_sub_pos": "Mevki",
                "age_at_snapshot": "Yaş",
                "minutes_played": "Dk",
                "perf_score_0_100": "Perf",
                "market_value_eur": "V (€M)",
                "fair_value_eur": "V̂ (€M)",
                "delta_v_eur": "ΔV (€M)",
                "fark_log": "Fark",
                "anomaly_z_score": "Z",
            }
        )

    scout_col_cfg = {
        "Yaş": st.column_config.NumberColumn("Yaş", format="%.1f"),
        "Dk": st.column_config.NumberColumn("Dk", format="%d"),
        "Perf": st.column_config.ProgressColumn("Perf", min_value=0, max_value=100, format="%.1f"),
        "V (€M)": st.column_config.NumberColumn("V (€M)", format="€%.2fM"),
        "V̂ (€M)": st.column_config.NumberColumn("V̂ (€M)", format="€%.2fM"),
        "ΔV (€M)": st.column_config.NumberColumn("ΔV (€M)", format="€%.2fM"),
        "Fark": st.column_config.NumberColumn("Fark", format="%.3f"),
        "Z": st.column_config.NumberColumn("Z", format="%.2f"),
    }

    with t_left:
        with st.container(border=True):
            render_section_header(
                title="💎 En Yüksek Fırsat (Undervalued) 20 Oyuncu",
                eyebrow="POZİTİF ANOMALİ LİDERLERİ",
            )
            top_u = filtered.sort_values("delta_v_eur", ascending=False).head(20)
            st.dataframe(_fmt_scout_table(top_u), width="stretch", hide_index=True, column_config=scout_col_cfg)

    with t_right:
        with st.container(border=True):
            render_section_header(
                title="🚩 En Şişkin Değerli (Overvalued) 20 Oyuncu",
                eyebrow="NEGATİF ANOMALİ RİSK LİSTESİ",
            )
            top_o = filtered.sort_values("delta_v_eur", ascending=True).head(20)
            st.dataframe(_fmt_scout_table(top_o), width="stretch", hide_index=True, column_config=scout_col_cfg)

    # 3. Interactive Single-Player Search + Radar + LMDI SHAP Inspector
    with st.container(border=True):
        render_section_header(
            title="🔎 Bireysel Oyuncu Arama & Yerel SHAP XAI İnceleyici",
            eyebrow="TÜM 500+ DK HAVUZU · ANLIK XAI DOSYASI",
        )
        search_pool = scored_500 if scored_500 is not None else scored_900
        shap_pool = shap_500 if (scored_500 is not None and shap_500 is not None) else shap_900

        names_map = {
            f"{r.player_name} ({r.club_name} · {r.league_id} · {r.canonical_sub_pos} · V={fmt_eur_m(r.market_value_eur, False, 1)})": int(
                r.player_id
            )
            for r in search_pool.sort_values("market_value_eur", ascending=False).itertuples(index=False)
        }
        default_label = next((k for k in names_map if "En-Nesyri" in k), next(iter(names_map)))
        chosen_lbl = st.selectbox(
            "İncelemek istediğiniz oyuncuyu arayın (500+ dk tüm havuz, Grealish & En-Nesyri dahil):",
            options=list(names_map.keys()),
            index=list(names_map.keys()).index(default_label),
            key="scout_player_search",
        )
        if chosen_lbl not in names_map:
            chosen_lbl = default_label
        chosen_pid = names_map[chosen_lbl]
        p_row = search_pool[search_pool["player_id"] == chosen_pid].iloc[0]

        ci_lo = (
            float(p_row["fair_value_ci90_low"])
            if "fair_value_ci90_low" in p_row.index and pd.notna(p_row["fair_value_ci90_low"])
            else None
        )
        ci_hi = (
            float(p_row["fair_value_ci90_high"])
            if "fair_value_ci90_high" in p_row.index and pd.notna(p_row["fair_value_ci90_high"])
            else None
        )
        render_player_dossier_header(
            player_name=str(p_row["player_name"]),
            club_name=str(p_row["club_name"]),
            league_id=str(p_row["league_id"]),
            position_label=f"{p_row['position_group']} · {p_row.get('canonical_sub_pos', '')}",
            age=float(p_row["age_at_snapshot"]),
            delta_v_eur=float(p_row["delta_v_eur"]),
            anomaly_class=str(p_row.get("anomaly_class", "")),
            ci_low_eur=ci_lo,
            ci_high_eur=ci_hi,
            is_turkish=int(p_row.get("is_foreign_tr", 1)) == 0,
        )

        sc1, sc2 = st.columns([1.0, 1.35], gap="large")
        with sc1:
            r_prof = compute_player_radar_profile(search_pool, p_row)
            st.plotly_chart(
                build_player_radar_chart(str(p_row["player_name"]), r_prof),
                width="stretch",
                config={"displayModeBar": False},
            )
        with sc2:
            loc_shap = extract_player_local_shap(shap_pool, chosen_pid, top_n=10)
            if loc_shap is not None:
                st.plotly_chart(
                    build_local_shap_chart(
                        local_shap=loc_shap,
                        player_name=str(p_row["player_name"]),
                        actual_mv_eur=float(p_row["market_value_eur"]),
                        ci_low_eur=ci_lo,
                        ci_high_eur=ci_hi,
                    ),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.info("Bu oyuncu için yerel SHAP matrisi mevcut değil.")
