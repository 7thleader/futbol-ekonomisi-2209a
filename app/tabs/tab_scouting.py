"""Tab 3: Finansal Anomali Tarayıcısı ve Referans Vaka Denetimleri (Grealish, Ünder, En-Nesyri)."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.charts import (
    PLOTLY_CONFIG,
    build_anomaly_scatter_chart,
    build_case_study_trajectory_chart,
    build_local_shap_chart,
    build_player_radar_chart,
)
from app.data_loader import (
    LEAGUE_LABELS_TR,
    POS_LABELS_TR,
    build_player_shap_commentary,
    compute_player_radar_profile,
    extract_player_local_shap,
    humanize_anomaly_class_tr,
    humanize_club_name,
    humanize_cohort_tr,
    humanize_league_name,
    humanize_sub_position_tr,
)
from app.styles import (
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    fmt_eur_m,
    fmt_pct_tr,
    render_chart_guide,
    render_mobile_scroll_hint,
    render_player_dossier_header,
    render_section_header,
)

_UI_REV = "2026-12-27-human2"


def _case_editorial_story(ckey: str, card: dict[str, Any]) -> str:
    """Return authentic, fluent Turkish football-economics commentary grounded in live artifact numbers."""
    if ckey == "jack_grealish":
        mins = int(card.get("minutes_played", 715))
        g = int(card.get("goals", 1))
        a = int(card.get("assists", 1))
        mv = fmt_eur_m(card.get("market_value_eur"), False, 1)
        fv = fmt_eur_m(card.get("fair_value_eur"), False, 1)
        fut = fmt_eur_m(card.get("future_market_value_eur"), False, 1)
        ret = float(card.get("realized_12m_pct_return", -28.6))
        return (
            f"2024–25 sezonunda ligde {mins} dakikada {g} gol ve {a} asist üretmesine rağmen geçmiş €100M şöhreti ve "
            f"İngiliz pasaport primiyle {mv} fiyat etiketini koruyordu; model {fv} adil değerle şişkin fiyatlamayı işaretledi. "
            f"2026'da piyasa değerinin {fut} seviyesine ({fmt_pct_tr(ret, signed=True)}) gerilemesi öngörüyü birebir doğruladı."
        )
    if ckey == "cengiz_under":
        hist = card.get("historical_causal_oof_scores", [])
        last_h = hist[-1] if hist else {}
        mv23 = fmt_eur_m(last_h.get("market_value_t", 14e6), False, 1)
        fv23 = fmt_eur_m(last_h.get("fair_value_oof_causal_median", 9.4e6), False, 1)
        return (
            f"2024–25'te ligde yalnızca 30 dakika süre alabildiği için sezon ana havuzu dışında kaldı; bir önceki sezon "
            f"(2023–24, 1.029 dk, 9G 3A) {mv23} fiyatlanırken model {fv23} adil değer uyarısı vermişti. "
            "Süreklilik kaybı ve yabancı kuralı gevşemesiyle piyasa değeri €14.0M (2024) → €7.5M (2025) → €4.0M (2026) seviyesine indi."
        )
    if ckey == "youssef_en_nesyri":
        mins_str = f"{int(card.get('minutes_played', 2002)):,}".replace(",", ".")
        g = int(card.get("goals", 20))
        a = int(card.get("assists", 6))
        mv = fmt_eur_m(card.get("market_value_eur"), False, 1)
        fv = fmt_eur_m(card.get("fair_value_eur"), False, 1)
        fut = fmt_eur_m(card.get("future_market_value_eur"), False, 1)
        return (
            f"2024–25'te {mins_str} dakikada {g} gol, {a} asistlik bitiricilikle {mv} piyasa değerine karşılık "
            f"model tarafından {fv} adil değer biçilerek Süper Lig iskontosu tespit edildi. "
            f"2026'da 28 yaş eşiği ve ertesi sezonki form/süre dalgalanmasıyla değerinin {fut} seviyesine gerilemesi, "
            "modelin yalnızca tamamlanan sezon verisine baktığını ve sonraki yılki form düşüşünü önceden bilemeyeceğini şeffaf biçimde gösterir."
        )
    return ""


def render_tab_scouting(
    scored_900: pd.DataFrame,
    scored_500: pd.DataFrame | None,
    shap_900: pd.DataFrame | None,
    shap_500: pd.DataFrame | None,
    case_studies_long: pd.DataFrame | None,
    case_studies_json: dict[str, Any] | None,
) -> None:
    """Render reference case study audits, financial anomaly explorer, and player dossier search."""
    render_section_header(
        title="Gerçek Hayat Testi: Üç Referans Oyuncu Vakası",
        eyebrow="2023–2026 Piyasa Takibi",
        subtitle=(
            "Üç dikkat çekici oyuncuyu (Jack Grealish, Cengiz Ünder ve Youssef En-Nesyri) mercek altına aldık: "
            "Modelin oyuncunun kendi verisini görmeden yaptığı adil değer tahminleri, 2023–2026 arasında gerçekleşen "
            "piyasa değeri hareketleriyle ne kadar örtüştü?"
        ),
    )

    slide12 = (case_studies_json or {}).get("canva_slide12_cases", {})
    case_specs = [
        ("jack_grealish", 203460, "Jack Grealish", "Şöhret ve İngiliz pasaportu primi"),
        ("cengiz_under", 341647, "Cengiz Ünder", "Yerli kıtlık primi ve süreklilik kaybı"),
        ("youssef_en_nesyri", 433049, "Youssef En-Nesyri", "Gol verimliliği ve Süper Lig iskontosu"),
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
                    cls = str(card.get("anomaly_class", ""))
                    tag_cls = "tag-pos" if dv >= 0 else "tag-neg"
                    dot_cls = "dot-pos" if dv >= 0 else "dot-neg"
                    tag_txt = humanize_anomaly_class_tr(cls, dv)
                else:
                    tag_cls = "tag-warn"
                    dot_cls = "dot-warn"
                    tag_txt = "2023–24 Kesiti · 30 dk Kısıtı"

                head_html = (
                    '<div class="case-head">'
                    '<div class="case-top">'
                    f'<div class="case-name">{html.escape(pname)}</div>'
                    f'<span class="{tag_cls}"><span class="dot {dot_cls}"></span>{html.escape(tag_txt)}</span>'
                    "</div>"
                    f'<div class="case-sub">{html.escape(subtitle)}</div>'
                    "</div>"
                )
                st.markdown(head_html, unsafe_allow_html=True)

                if has_live_score:
                    m1, m2 = st.columns(2, gap="small")
                    m1.metric("2024–25 Piyasa Değeri", fmt_eur_m(mv))
                    m2.metric("Modelin Biçtiği Değer", fmt_eur_m(fv), fmt_eur_m(dv, signed=True))

                    club_tr = humanize_club_name(str(card.get("club_name", "")))
                    lg_tr = humanize_league_name(str(card.get("league_id", "")), short=True)
                    cohort_tr = humanize_cohort_tr(str(card.get("cohort", "")))
                    mins_fmt = f"{int(card.get('minutes_played', 0)):,}".replace(",", ".")
                    st.caption(
                        f"{club_tr} ({lg_tr}) · {mins_fmt} dk · "
                        f"{card.get('goals', 0)} gol, {card.get('assists', 0)} asist · {cohort_tr}"
                    )

                    if card.get("future_market_value_eur") is not None:
                        ret_val = float(card.get("realized_12m_pct_return", 0.0))
                        ret_col = ACCENT_EMERALD if ret_val >= 0 else ACCENT_CORAL
                        shift_html = (
                            '<div class="case-shift-box">'
                            '<span class="case-shift-lbl">2024–25 → 2026 Gerçekleşen</span>'
                            f'<span class="mono-num" style="font-weight:600;color:{ret_col};">'
                            f'{fmt_eur_m(card["future_market_value_eur"])} ({fmt_pct_tr(ret_val, signed=True)})'
                            "</span>"
                            "</div>"
                        )
                        st.markdown(shift_html, unsafe_allow_html=True)
                else:
                    hist = card.get("historical_causal_oof_scores", [])
                    if hist:
                        last_h = hist[-1]
                        mv_h = float(last_h["market_value_t"])
                        fv_h = float(last_h["fair_value_oof_causal_median"])
                        m1, m2 = st.columns(2, gap="small")
                        m1.metric(
                            f"{last_h['season_t']}–{str(last_h['season_t']+1)[-2:]} Piyasa Değeri",
                            fmt_eur_m(mv_h),
                        )
                        m2.metric(
                            "2023–24 Model Tahmini",
                            fmt_eur_m(fv_h),
                            fmt_eur_m(fv_h - mv_h, signed=True),
                        )
                    st.caption("Fenerbahçe (Süper Lig) · 2024–25'te 30 dk oynadığı için 2023–24 verisiyle değerlendirildi")
                    st.markdown(
                        '<div class="case-shift-box">'
                        '<span class="case-shift-lbl">2024 → 2026 Seyri</span>'
                        f'<span class="mono-num" style="font-weight:600;color:{ACCENT_GOLD};">€14.0M → €7.5M → €4.0M</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )

                story = _case_editorial_story(ckey, card)
                if story:
                    st.markdown(f'<div class="case-story">{html.escape(story)}</div>', unsafe_allow_html=True)

                if case_studies_long is not None:
                    traj = case_studies_long[case_studies_long["player_id"] == pid]
                    if not traj.empty:
                        st.plotly_chart(
                            build_case_study_trajectory_chart(traj, pname),
                            width="stretch",
                            config=PLOTLY_CONFIG,
                        )

    # 2. Interactive Anomaly Scatter & Scout Explorer
    render_section_header(
        title="6 Ligde Piyasa Fiyatı — Adil Değer Haritası",
        eyebrow="Transfer Fırsatı Tarayıcısı",
        subtitle=(
            "Lig, mevki, yaş ve piyasa değeri filtrelerini kullanarak 6 büyük ligde değerinin altında "
            "veya üstünde fiyatlanan oyuncuları anlık tarayın."
        ),
        ruled=True,
    )
    with st.container(border=True):
        f1, f2 = st.columns([1.35, 1.0], gap="small")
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
                format_func=lambda p: POS_LABELS_TR.get(p, p),
                key="scout_pos",
            )

        f3, f4 = st.columns(2, gap="small")
        with f3:
            max_age_f = st.slider("En Yüksek Yaş", 18, 38, 34, key="scout_age")
        with f4:
            max_mv_f = st.slider("En Yüksek Piyasa Değeri (€M)", 1, 200, 120, key="scout_mv")

        filtered = scored_900[
            scored_900["league_id"].isin(sel_leagues)
            & scored_900["position_group"].isin(sel_pos)
            & (scored_900["age_at_snapshot"] <= max_age_f)
            & (scored_900["market_value_eur"] <= max_mv_f * 1e6)
        ].copy()

        if filtered.empty:
            st.warning("Seçilen filtrelerle eşleşen oyuncu bulunamadı. Filtre sınırlarını biraz genişletebilirsiniz.")
            return

        n_under_f = int((filtered["delta_v_eur"] > 0).sum())
        n_over_f = int((filtered["delta_v_eur"] < 0).sum())
        filt_n_str = f"{len(filtered):,}".replace(",", ".")
        tot_n_str = f"{len(scored_900):,}".replace(",", ".")
        st.markdown(
            '<div class="meta-strip" style="margin-top:0.35rem;margin-bottom:0.45rem;">'
            f'<span class="meta-item"><span class="meta-key">Eşleşen Oyuncu</span><span class="meta-val mono-num">{filt_n_str} / {tot_n_str}</span></span>'
            f'<span class="meta-item"><span class="dot dot-pos"></span><span class="meta-val mono-num">Fırsat (Ucuz): {n_under_f:,}</span></span>'.replace(",", ".")
            + f'<span class="meta-item"><span class="dot dot-neg"></span><span class="meta-val mono-num">Pahalı (Şişkin): {n_over_f:,}</span></span>'.replace(",", ".")
            + "</div>",
            unsafe_allow_html=True,
        )
        render_chart_guide(
            "Kesikli altın çizgi tam adil fiyatlama sınırıdır. Çizginin <strong>üzerindeki yeşil noktalar</strong> "
            "performansına kıyasla ucuz (fırsat), <strong>altındaki kırmızı noktalar</strong> ise şöhret veya beklenti primiyle "
            "pahalı fiyatlanan oyuncuları gösterir. Detay görmek için herhangi bir noktanın üzerine gelin."
        )
        st.plotly_chart(
            build_anomaly_scatter_chart(filtered, highlight_ids=[433049, 203460]),
            width="stretch",
            config=PLOTLY_CONFIG,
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
    ]
    disp_cols = [c for c in disp_cols if c in filtered.columns]

    def _fmt_scout_table(sub: pd.DataFrame) -> pd.DataFrame:
        out = sub[disp_cols].copy()
        if "club_name" in out.columns:
            out["club_name"] = out["club_name"].map(lambda c: humanize_club_name(str(c)))
        if "league_id" in out.columns:
            out["league_id"] = out["league_id"].map(lambda l: humanize_league_name(str(l), short=True))
        if "canonical_sub_pos" in out.columns:
            out["canonical_sub_pos"] = out["canonical_sub_pos"].map(lambda p: humanize_sub_position_tr(str(p)))
        for mc in ("market_value_eur", "fair_value_eur", "delta_v_eur"):
            if mc in out.columns:
                out[mc] = (out[mc] / 1e6).round(2)
        if "age_at_snapshot" in out.columns:
            out["age_at_snapshot"] = out["age_at_snapshot"].round(1)
        if "perf_score_0_100" in out.columns:
            out["perf_score_0_100"] = out["perf_score_0_100"].round(1)
        return out.rename(
            columns={
                "player_name": "Oyuncu",
                "club_name": "Kulüp",
                "league_id": "Lig",
                "canonical_sub_pos": "Mevki",
                "age_at_snapshot": "Yaş",
                "minutes_played": "Süre (dk)",
                "perf_score_0_100": "Performans",
                "market_value_eur": "Piyasa (€M)",
                "fair_value_eur": "Adil Değer (€M)",
                "delta_v_eur": "Fark (€M)",
            }
        )

    scout_col_cfg = {
        "Yaş": st.column_config.NumberColumn("Yaş", format="%.1f"),
        "Süre (dk)": st.column_config.NumberColumn("Süre (dk)", format="%d"),
        "Performans": st.column_config.ProgressColumn("Performans", min_value=0, max_value=100, format="%.1f"),
        "Piyasa (€M)": st.column_config.NumberColumn("Piyasa (€M)", format="€%.2fM"),
        "Adil Değer (€M)": st.column_config.NumberColumn("Adil Değer (€M)", format="€%.2fM"),
        "Fark (€M)": st.column_config.NumberColumn(
            "Fark (€M)", format="€%.2fM", help="Adil Değer − Piyasa Değeri"
        ),
    }

    with t_left:
        with st.container(border=True):
            render_section_header(
                title="En Yüksek Değer Fırsatları — İlk 20",
                eyebrow="Değerinin Altında Fiyatlananlar",
            )
            render_mobile_scroll_hint()
            top_u = filtered.sort_values("delta_v_eur", ascending=False).head(20)
            st.dataframe(_fmt_scout_table(top_u), width="stretch", hide_index=True, column_config=scout_col_cfg)

    with t_right:
        with st.container(border=True):
            render_section_header(
                title="En Yüksek Aşırı Fiyatlanma Riski — İlk 20",
                eyebrow="Değerinin Üstünde Fiyatlananlar",
            )
            render_mobile_scroll_hint()
            top_o = filtered.sort_values("delta_v_eur", ascending=True).head(20)
            st.dataframe(_fmt_scout_table(top_o), width="stretch", hide_index=True, column_config=scout_col_cfg)

    # 3. Interactive Single-Player Search + Radar + Valuation Drivers Dossier
    render_section_header(
        title="Bireysel Oyuncu Arama ve Değerleme Karnesi",
        eyebrow="500+ Dakika Geniş Havuzu",
        subtitle="6 ligde en az 500 dakika oynamış herhangi bir oyuncuyu arayıp değerini hangi etkenlerin belirlediğini görün.",
        ruled=True,
    )
    with st.container(border=True):
        search_pool = scored_500 if scored_500 is not None else scored_900
        shap_pool = shap_500 if (scored_500 is not None and shap_500 is not None) else shap_900

        names_map = {
            f"{r.player_name} — {humanize_club_name(str(r.club_name))} "
            f"({humanize_league_name(str(r.league_id), short=True)} · {humanize_sub_position_tr(str(r.canonical_sub_pos))} · "
            f"Piyasa {fmt_eur_m(r.market_value_eur, False, 1)})": int(r.player_id)
            for r in search_pool.sort_values("market_value_eur", ascending=False).itertuples(index=False)
        }
        default_label = next((k for k in names_map if "En-Nesyri" in k), next(iter(names_map)))
        chosen_lbl = st.selectbox(
            "Oyuncu ara (Grealish ve En-Nesyri dâhil 2.229 oyuncu)",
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
        pos_tr = POS_LABELS_TR.get(str(p_row["position_group"]), str(p_row["position_group"]))
        sub_tr = humanize_sub_position_tr(str(p_row.get("canonical_sub_pos", "")))
        render_player_dossier_header(
            player_name=str(p_row["player_name"]),
            club_name=humanize_club_name(str(p_row["club_name"])),
            league_id=humanize_league_name(str(p_row["league_id"]), short=True),
            position_label=f"{pos_tr} · {sub_tr}",
            age=float(p_row["age_at_snapshot"]),
            delta_v_eur=float(p_row["delta_v_eur"]),
            anomaly_class=str(p_row.get("anomaly_class", "")),
            ci_low_eur=ci_lo,
            ci_high_eur=ci_hi,
            is_turkish=int(p_row.get("is_foreign_tr", 1)) == 0,
        )

        loc_shap = extract_player_local_shap(shap_pool, chosen_pid, top_n=10)
        if loc_shap is not None:
            commentary = build_player_shap_commentary(
                str(p_row["player_name"]),
                float(p_row["market_value_eur"]),
                loc_shap,
            )
            if commentary:
                render_chart_guide(commentary, label="Değerleme Yorumu:")

        sc1, sc2 = st.columns([1.0, 1.35], gap="large")
        with sc1:
            r_prof = compute_player_radar_profile(search_pool, p_row)
            st.plotly_chart(
                build_player_radar_chart(str(p_row["player_name"]), r_prof),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
        with sc2:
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
                    config=PLOTLY_CONFIG,
                )
            else:
                st.info("Bu oyuncu için yerel etken ayrıştırması mevcut değil.")
