"""Automated Gate 5 (G5-PAPER) Numerical, Citation, Figure & DOCX Verification Script."""
from __future__ import annotations

import json
import re
from pathlib import Path

import docx
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    md_path = root / "reports" / "bilimsel_makale.md"
    docx_path = root / "reports" / "bilimsel_makale.docx"

    text = md_path.read_text(encoding="utf-8")
    body, refs_sec = text.split("## 9. Kaynakça", 1)

    # 1. Bibliography & zero-orphan citation check
    ref_lines = [l.strip() for l in refs_sec.splitlines() if l.strip() and not l.startswith("#")]
    orphans = []
    for line in ref_lines:
        surname = line.split(",")[0].strip()
        ym = re.search(r"\((\d{4})\)", line)
        year = ym.group(1) if ym else ""
        if not (surname in body and year in body):
            orphans.append((surname, year))
    print(f"Bibliography entries: {len(ref_lines)} | Orphan entries: {orphans}")

    # 2. Figures check
    figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    missing_figs = [f for f in figs if not (md_path.parent / f).resolve().exists()]
    print(f"Markdown figures: {len(figs)} | Missing on disk: {missing_figs}")

    # 3. Ground-truth artifact numerical parity check
    mb = json.loads((root / "reports/tables/model_benchmarks.json").read_text(encoding="utf-8"))
    rd = json.loads((root / "reports/tables/residuals_diagnostics.json").read_text(encoding="utf-8"))
    tb = json.loads((root / "reports/tables/temporal_backtest.json").read_text(encoding="utf-8"))
    se = pd.read_csv(root / "reports/tables/solver_equivalence.csv")
    tff = pd.read_csv(root / "reports/tables/tff_policy_counterfactual.csv")

    checks = {
        "SLSQP Test R2 = 0.9015": ("0,9015" in text) and abs(mb["models"]["Stacking_SLSQP_Convex"]["holdout_test_bootstrap95"]["r2_log"]["point"] - 0.9015) < 0.0005,
        "NNLS Test R2 = 0.9058": ("0,9058" in text) and abs(mb["models"]["Stacking_NNLS_Ridge"]["holdout_test_bootstrap95"]["r2_log"]["point"] - 0.9058) < 0.0005,
        "Duan phi = 1.0830": ("1,0830" in text) and abs(mb["models"]["Stacking_SLSQP_Convex"]["duan_phi_global"] - 1.0830) < 0.0005,
        "TR1 mean_resid = -0.0242": ("-0,0242" in text) and abs(rd["cond_g1_02_tr1_calibration_parity"]["holdout_tr1_mean_resid_log"] - (-0.0242)) < 0.0005,
        "TR1 MCR = 0.9223": ("0,9223" in text or "0{,}9223" in text) and abs(rd["cond_g1_02_tr1_calibration_parity"]["holdout_tr1_mcr_eur"] - 0.9223) < 0.0005,
        "Causal beta = 0.1510": ("0,1510" in text) and abs(tb["historical_causal_panel_2021_2023"]["pooled_oof_results"]["error_correction_regression_hc3"]["beta_fark"] - 0.1510) < 0.0005,
        "Prospective beta = 0.1448": ("0,1448" in text) and abs(tb["prospective_champion_2024_2025_to_2026"]["error_correction_regression_hc3"]["beta_fark"] - 0.1448) < 0.0005,
        "12/12 Solver parity = 0.0": (float(se["abs_diff"].max()) == 0.0) and ("0,0" in text),
        "TFF 25-man shadow = -5.52%": ("-5,52%" in text) and any(abs(float(v) - (-5.52)) < 0.05 for v in tff["shadow_cost_pct"].dropna()),
        "47/47 pytest consistent": ("47/47" in text) and ("46/46" not in text),
        "SHAP 4-pillar 85.2% consistent": ("85,2" in text and "85.2%" in text and "85,1" not in text and "85.1%" not in text),
        "50 Optuna trials (no 60t drift)": ("50" in text) and ("60t" not in text) and ("60 deneme" not in text),
    }
    failed = []
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
        if not ok:
            failed.append(k)

    # 4. DOCX structural audit
    doc = docx.Document(docx_path)
    all_docx_txt = "\n".join(p.text for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                all_docx_txt += "\n" + cell.text
    raw_tex = re.findall(r"\\[a-zA-Z]{2,}", all_docx_txt)
    print(
        f"DOCX size: {docx_path.stat().st_size:,} bytes | Paragraphs: {len(doc.paragraphs)} | "
        f"Tables: {len(doc.tables)} | Embedded images: {len(doc.inline_shapes)}"
    )
    print(f"DOCX raw LaTeX backslashes: {len(raw_tex)} -> {sorted(set(raw_tex))[:15]}")
    print(f"Markdown word count: {len(text.split()):,}")

    assert len(orphans) == 0, f"Orphan references: {orphans}"
    assert len(missing_figs) == 0, f"Missing figures: {missing_figs}"
    assert len(failed) == 0, f"Failed numerical checks: {failed}"
    assert len(doc.inline_shapes) == 9, f"Expected 9 embedded images, got {len(doc.inline_shapes)}"
    assert len(raw_tex) == 0, f"Raw LaTeX backslashes leaked into DOCX: {sorted(set(raw_tex))}"
    print("ALL GATE 5 AUTOMATED CHECKS PASSED (ZERO ORPHANS, ZERO RAW LATEX, 9/9 FIGURES)!")


if __name__ == "__main__":
    main()
