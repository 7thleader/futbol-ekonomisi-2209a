"""Publication-Ready Academic Word (.docx) Exporter for TÜBİTAK 2209-A Manuscript.

Converts `reports/bilimsel_makale.md` into a cleanly typeset Word document
(`reports/bilimsel_makale.docx`) featuring:
  - A4 academic page geometry (2.5 cm margins), running header & dynamic page-number footer
  - Dark-navy executive title & DEÜ TÜBİTAK 2209-A author affiliation banner
  - Full Markdown parsing (H1–H4 headings, bold/italic/inline-code, lists, callout blockquotes)
  - LaTeX-to-Unicode mathematical equation renderer inside shaded equation blocks
  - Styled academic tables (dark-navy header row, repeating header, zebra striping, smart alignment)
  - Automatic 300-DPI figure embedding (6.2 in width) with centered italicized captions
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_MD = PROJECT_ROOT / "reports" / "bilimsel_makale.md"
DEFAULT_OUTPUT_DOCX = PROJECT_ROOT / "reports" / "bilimsel_makale.docx"

# Executive Academic Color Palette
NAVY_HEX = "0F172A"
SLATE_BLUE_HEX = "1E3A5F"
EMERALD_HEX = "059669"
ZEBRA_HEX = "F8FAFC"
EQ_BG_HEX = "F1F5F9"
CALLOUT_BG_HEX = "F0FDF4"
BORDER_HEX = "CBD5E1"

NAVY_RGB = RGBColor(0x0F, 0x17, 0x2A)
SLATE_BLUE_RGB = RGBColor(0x1E, 0x3A, 0x5F)
BODY_RGB = RGBColor(0x1E, 0x29, 0x3B)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)
EMERALD_RGB = RGBColor(0x05, 0x96, 0x69)

# ---------------------------------------------------------------------------
# LaTeX -> Crisp Mathematical Unicode Converter
# ---------------------------------------------------------------------------

_SUP_MAP = str.maketrans("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ")
_SUB_MAP = str.maketrans("0123456789+-=()aeoxhklmnpstij", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼ")

_LATEX_SYMBOLS: list[tuple[str, str]] = [
    (r"\Longleftrightarrow", "⟺"),
    (r"\Longrightarrow", "⟹"),
    (r"\longleftrightarrow", "⟷"),
    (r"\longrightarrow", "⟶"),
    (r"\Leftrightarrow", "⇔"),
    (r"\leftrightarrow", "↔"),
    (r"\Rightarrow", "⇒"),
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\arg\max", "arg max"),
    (r"\arg\min", "arg min"),
    (r"\argmax", "arg max"),
    (r"\argmin", "arg min"),
    (r"\leqslant", "≤"),
    (r"\geqslant", "≥"),
    (r"\approx", "≈"),
    (r"\equiv", "≡"),
    (r"\notin", "∉"),
    (r"\subset", "⊂"),
    (r"\subseteq", "⊆"),
    (r"\infty", "∞"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\forall", "∀"),
    (r"\exists", "∃"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\cdots", "⋯"),
    (r"\ldots", "…"),
    (r"\dots", "…"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\leq", "≤"),
    (r"\geq", "≥"),
    (r"\neq", "≠"),
    (r"\le", "≤"),
    (r"\ge", "≥"),
    (r"\ne", "≠"),
    (r"\in", "∈"),
    (r"\to", "→"),
    (r"\sum", "∑"),
    (r"\prod", "∏"),
    (r"\int", "∫"),
    (r"\cup", "∪"),
    (r"\cap", "∩"),
    (r"\emptyset", "∅"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\Phi", "Φ"),
    (r"\Omega", "Ω"),
    (r"\Gamma", "Γ"),
    (r"\Lambda", "Λ"),
    (r"\Pi", "Π"),
    (r"\Theta", "Θ"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\varepsilon", "ε"),
    (r"\epsilon", "ε"),
    (r"\zeta", "ζ"),
    (r"\eta", "η"),
    (r"\theta", "θ"),
    (r"\kappa", "κ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\nu", "ν"),
    (r"\xi", "ξ"),
    (r"\pi", "π"),
    (r"\rho", "ρ"),
    (r"\sigma", "σ"),
    (r"\tau", "τ"),
    (r"\phi", "φ"),
    (r"\varphi", "φ"),
    (r"\chi", "χ"),
    (r"\psi", "ψ"),
    (r"\omega", "ω"),
    (r"\mathbb{R}", "ℝ"),
    (r"\mathbb{E}", "𝔼"),
    (r"\mathbb{I}", "𝕀"),
    (r"\mathbb{Z}", "ℤ"),
    (r"\mathbb{N}", "ℕ"),
    (r"\mid", "|"),
    (r"\top", "ᵀ"),
    (r"\sim", "~"),
    (r"\ll", "≪"),
    (r"\gg", "≫"),
    (r"\left", ""),
    (r"\right", ""),
    (r"\quad", "  "),
    (r"\qquad", "    "),
    (r"\,", " "),
    (r"\;", " "),
    (r"\:", " "),
    (r"\!", ""),
    (r"\{", "{"),
    (r"\}", "}"),
    (r"\%", "%"),
    (r"\&", "&"),
    (r"\_", "_"),
    (r"\ln", "ln"),
    (r"\log", "log"),
    (r"\exp", "exp"),
    (r"\max", "max"),
    (r"\min", "min"),
    (r"\text{s.t.}", "kısıtlar:"),
]


def _replace_balanced_macro(text: str, macro: str, repl_fn) -> str:
    """Replace 1-argument LaTeX macro like \\hat{V} or \\text{...} handling nested braces."""
    idx = 0
    out: list[str] = []
    n = len(text)
    mlen = len(macro)
    while idx < n:
        pos = text.find(macro + "{", idx)
        if pos == -1:
            out.append(text[idx:])
            break
        out.append(text[idx:pos])
        brace_start = pos + mlen
        depth = 0
        j = brace_start
        while j < n:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth == 0:
            inner = text[brace_start + 1 : j]
            out.append(repl_fn(inner))
            idx = j + 1
        else:
            out.append(text[pos:])
            break
    return "".join(out)


def _replace_frac(text: str) -> str:
    """Replace \\frac{num}{den} cleanly with (num) / (den)."""
    idx = 0
    out: list[str] = []
    n = len(text)
    while idx < n:
        pos = text.find(r"\frac{", idx)
        if pos == -1:
            out.append(text[idx:])
            break
        out.append(text[idx:pos])
        j = pos + 5
        args: list[str] = []
        ok = True
        for _ in range(2):
            if j >= n or text[j] != "{":
                ok = False
                break
            depth = 0
            start = j + 1
            while j < n:
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        args.append(text[start:j])
                        j += 1
                        break
                j += 1
            else:
                ok = False
                break
        if ok and len(args) == 2:
            num, den = args[0].strip(), args[1].strip()
            num_s = f"({num})" if any(op in num for op in (" + ", " - ", "+", "-", " ")) and not (num.startswith("(") and num.endswith(")")) else num
            den_s = f"({den})" if any(op in den for op in (" + ", " - ", "+", "-", " ")) and not (den.startswith("(") and den.endswith(")")) else den
            out.append(f"{num_s} / {den_s}")
            idx = j
        else:
            out.append(text[pos : pos + 6])
            idx = pos + 6
    return "".join(out)


def latex_to_unicode(expr: str) -> str:
    """Convert common academic LaTeX math into crisp readable Unicode typography."""
    s = expr.strip()
    # Strip display delimiters & alignment markers
    s = re.sub(r"\\begin\{(?:aligned|align\*?|equation\*?|cases|gather\*?)\}", "", s)
    s = re.sub(r"\\end\{(?:aligned|align\*?|equation\*?|cases|gather\*?)\}", "", s)
    s = s.replace(r"\\", "\n")
    s = re.sub(r"(?<!\\)&", " ", s)

    # Replace LaTeX command symbols safely (longest command first + word boundary for alphabetic macros)
    _sorted_syms = sorted(_LATEX_SYMBOLS, key=lambda kv: len(kv[0]), reverse=True)
    for cmd, uni in _sorted_syms:
        if cmd[-1].isalpha():
            s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", lambda _m, u=uni: u, s)
        else:
            s = s.replace(cmd, uni)

    # Expand \frac, \sqrt, accents, and text wrappers iteratively AFTER Greek/symbol replacement
    for _ in range(4):
        prev = s
        s = _replace_frac(s)
        s = _replace_balanced_macro(s, r"\sqrt", lambda x: f"√({x})")
        s = _replace_balanced_macro(s, r"\hat", lambda x: f"{x}\u0302" if len(x.strip()) == 1 else f"({x})\u0302")
        s = _replace_balanced_macro(s, r"\widehat", lambda x: f"{x}\u0302" if len(x.strip()) == 1 else f"({x})\u0302")
        s = _replace_balanced_macro(s, r"\bar", lambda x: f"{x}\u0304" if len(x.strip()) == 1 else f"({x})\u0304")
        s = _replace_balanced_macro(s, r"\overline", lambda x: f"{x}\u0304" if len(x.strip()) == 1 else f"({x})\u0304")
        s = _replace_balanced_macro(s, r"\tilde", lambda x: f"{x}\u0303" if len(x.strip()) == 1 else f"({x})\u0303")
        s = _replace_balanced_macro(s, r"\text", lambda x: x)
        s = _replace_balanced_macro(s, r"\mathrm", lambda x: x)
        s = _replace_balanced_macro(s, r"\mathbf", lambda x: x)
        s = _replace_balanced_macro(s, r"\boldsymbol", lambda x: x)
        s = _replace_balanced_macro(s, r"\mathcal", lambda x: x)
        s = _replace_balanced_macro(s, r"\operatorname", lambda x: x)
        if s == prev:
            break

    # Clean LaTeX decimal comma braces {,} and simple \binom{a}{b}
    s = s.replace("{,}", ",")
    s = re.sub(r"\\binom\{([^{}]+)\}\{([^{}]+)\}", r"C(\1, \2)", s)

    # Add space between fraction denominator and trailing summation/symbol if needed
    s = re.sub(r"(\w)(∑|∏|∫)", r"\1 \2", s)

    # Convert simple superscripts & subscripts cleanly
    def _sup_repl(m: re.Match[str]) -> str:
        val = m.group(1) or m.group(2)
        if val == "*":
            return "*"
        if all(ch in "0123456789+-=()in" for ch in val):
            return val.translate(_SUP_MAP)
        return f"^{val}"

    def _sub_repl(m: re.Match[str]) -> str:
        val = m.group(1) or m.group(2)
        if len(val) <= 2 and all(ch in "0123456789+-=()aeoxhklmnpstij" for ch in val):
            return val.translate(_SUB_MAP)
        return f"_{val}"

    s = re.sub(r"\^\{([^{}]+)\}|\^([0-9in\*])", _sup_repl, s)
    s = re.sub(r"_\{([^{}]+)\}|_([0-9a-zA-Z])", _sub_repl, s)

    # Tidy spacing line-by-line
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln)


# ---------------------------------------------------------------------------
# OpenXML Styling Helpers
# ---------------------------------------------------------------------------


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 65, bottom: int = 65, left: int = 95, right: int = 95) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color_hex: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_paragraph_shading_and_border(
    paragraph,
    fill_hex: str,
    left_border_hex: str | None = None,
    left_sz: int = 24,
    bottom_border_hex: str | None = None,
) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    if fill_hex:
        pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))
    parts: list[str] = []
    if left_border_hex:
        parts.append(f'<w:left w:val="single" w:sz="{left_sz}" w:space="8" w:color="{left_border_hex}"/>')
    if bottom_border_hex:
        parts.append(f'<w:bottom w:val="single" w:sz="8" w:space="4" w:color="{bottom_border_hex}"/>')
    if parts:
        pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}>{"".join(parts)}</w:pBdr>'))


def _add_page_number_field(run, field_name: str = "PAGE") -> None:
    fld_begin = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>')
    fld_sep = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld_end = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def _add_formatted_runs(
    paragraph,
    text: str,
    base_font: str = "Calibri",
    base_size_pt: float = 10.5,
    base_color: RGBColor = BODY_RGB,
    force_bold: bool = False,
    force_italic: bool = False,
) -> None:
    """Parse Markdown inline bold, italic, code, links, and $inline math$ into styled runs."""
    # Replace markdown links [label](url) with label cleanly
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    # Remove any stray HTML tags such as <br>
    text = text.replace("<br>", "\n").replace("<br/>", "\n")

    token_re = re.compile(
        r"(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`|\$[^$\n]+\$)"
    )
    parts = token_re.split(text)
    for tok in parts:
        if not tok:
            continue
        if tok.startswith("***") and tok.endswith("***") and len(tok) > 6:
            _add_formatted_runs(
                paragraph, tok[3:-3], base_font=base_font, base_size_pt=base_size_pt,
                base_color=base_color, force_bold=True, force_italic=True,
            )
        elif tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            _add_formatted_runs(
                paragraph, tok[2:-2], base_font=base_font, base_size_pt=base_size_pt,
                base_color=base_color, force_bold=True, force_italic=force_italic,
            )
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            _add_formatted_runs(
                paragraph, tok[1:-1], base_font=base_font, base_size_pt=base_size_pt,
                base_color=base_color, force_bold=force_bold, force_italic=True,
            )
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = paragraph.add_run(tok[1:-1])
            r.bold = force_bold
            r.font.name = "Consolas"
            r.font.size = Pt(max(base_size_pt - 1.0, 8.0))
            r.font.color.rgb = SLATE_BLUE_RGB
        elif tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
            uni = latex_to_unicode(tok[1:-1])
            r = paragraph.add_run(uni)
            r.bold = force_bold
            r.italic = True
            r.font.name = "Cambria Math"
            r.font.size = Pt(base_size_pt)
            r.font.color.rgb = NAVY_RGB
        else:
            r = paragraph.add_run(tok)
            r.bold = force_bold
            r.italic = force_italic
            r.font.name = base_font
            r.font.size = Pt(base_size_pt)
            r.font.color.rgb = base_color


def _resolve_image_path(raw_path: str, md_dir: Path) -> Path | None:
    clean = raw_path.strip().strip('"').strip("'")
    candidates = [
        md_dir / clean,
        PROJECT_ROOT / clean,
        PROJECT_ROOT / "reports" / clean,
        PROJECT_ROOT / "reports" / "figures" / Path(clean).name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def _is_numeric_cell(val: str) -> bool:
    cleaned = re.sub(r"[\*`€$%+,−–\-±\s\(\)\[\]<>≤≥=]", "", val)
    if not cleaned:
        return False
    return bool(re.match(r"^\d+([.,]\d+)?([eE][+-]?\d+)?(M|K|ms|s|dk|y)?$", cleaned))


# ---------------------------------------------------------------------------
# Document Builder
# ---------------------------------------------------------------------------


def build_paper_docx(
    input_md: Path = DEFAULT_INPUT_MD,
    output_docx: Path = DEFAULT_OUTPUT_DOCX,
) -> Path:
    """Parse academic Markdown manuscript and write a publication-ready Word .docx."""
    if not input_md.exists():
        raise FileNotFoundError(f"Input Markdown manuscript not found: {input_md}")

    md_text = input_md.read_text(encoding="utf-8")
    md_dir = input_md.parent.resolve()

    doc = Document()

    # 1. Page Setup — A4 Portrait, 2.5 cm Academic Margins
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.different_first_page_header_footer = True

    # Base Normal style
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = BODY_RGB
    normal_style.paragraph_format.line_spacing = 1.18
    normal_style.paragraph_format.space_after = Pt(5.5)

    # Running Header (pages 2+)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    h_run = hdr.add_run("DEÜ • TÜBİTAK 2209-A — Futbol Ekonomisinde Sürdürülebilirlik: XAI & 0-1 ILP")
    h_run.font.name = "Calibri"
    h_run.font.size = Pt(8.5)
    h_run.font.italic = True
    h_run.font.color.rgb = MUTED_RGB

    # Running Footer (pages 2+) with dynamic Page X / Y
    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f_l = ftr.add_run("Dokuz Eylül Üniversitesi • TÜBİTAK 2209-A   |   Sayfa ")
    f_l.font.name = "Calibri"
    f_l.font.size = Pt(8.5)
    f_l.font.color.rgb = MUTED_RGB
    f_pg = ftr.add_run()
    f_pg.font.name = "Calibri"
    f_pg.font.size = Pt(8.5)
    f_pg.font.color.rgb = MUTED_RGB
    _add_page_number_field(f_pg, "PAGE")
    f_sep = ftr.add_run(" / ")
    f_sep.font.name = "Calibri"
    f_sep.font.size = Pt(8.5)
    f_sep.font.color.rgb = MUTED_RGB
    f_tot = ftr.add_run()
    f_tot.font.name = "Calibri"
    f_tot.font.size = Pt(8.5)
    f_tot.font.color.rgb = MUTED_RGB
    _add_page_number_field(f_tot, "NUMPAGES")

    lines = md_text.splitlines()
    i = 0
    n = len(lines)
    title_banner_rendered = False
    embedded_figures = 0
    rendered_tables = 0
    rendered_equations = 0

    def _add_title_block(title_text: str, meta_lines: list[str]) -> None:
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = True
        cell = tbl.cell(0, 0)
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=180, bottom=180, left=220, right=220)

        p_tag = cell.paragraphs[0]
        p_tag.paragraph_format.space_before = Pt(0)
        p_tag.paragraph_format.space_after = Pt(4)
        r_tag = p_tag.add_run("DOKUZ EYLÜL ÜNİVERSİTESİ  •  TÜBİTAK 2209-A BİLİMSEL ARAŞTIRMA MAKALESİ")
        r_tag.bold = True
        r_tag.font.name = "Calibri"
        r_tag.font.size = Pt(8.5)
        r_tag.font.color.rgb = RGBColor(0x34, 0xD3, 0x99)

        p_title = cell.add_paragraph()
        p_title.paragraph_format.space_before = Pt(2)
        p_title.paragraph_format.space_after = Pt(6)
        p_title.paragraph_format.line_spacing = 1.15
        r_title = p_title.add_run(title_text)
        r_title.bold = True
        r_title.font.name = "Calibri"
        r_title.font.size = Pt(16.0)
        r_title.font.color.rgb = WHITE_RGB

        if meta_lines:
            for ml in meta_lines:
                p_m = cell.add_paragraph()
                p_m.paragraph_format.space_before = Pt(1)
                p_m.paragraph_format.space_after = Pt(2)
                _add_formatted_runs(
                    p_m,
                    ml,
                    base_font="Calibri",
                    base_size_pt=9.5,
                    base_color=RGBColor(0xCB, 0xD5, 0xE1),
                )
        else:
            p_a = cell.add_paragraph()
            p_a.paragraph_format.space_before = Pt(2)
            p_a.paragraph_format.space_after = Pt(0)
            r_a = p_a.add_run(
                "Araştırma Ekibi: Kemal Gezgin, Bilal Asıltaş, Özgür Danışman  |  Dokuz Eylül Üniversitesi"
            )
            r_a.font.name = "Calibri"
            r_a.font.size = Pt(9.5)
            r_a.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)

    def _add_equation_box(raw_latex: str) -> None:
        nonlocal rendered_equations
        rendered_equations += 1
        uni = latex_to_unicode(raw_latex)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.left_indent = Cm(0.4)
        p.paragraph_format.right_indent = Cm(0.4)
        p.paragraph_format.line_spacing = 1.25
        _set_paragraph_shading_and_border(p, EQ_BG_HEX, left_border_hex=SLATE_BLUE_HEX, left_sz=18)
        r = p.add_run(uni)
        r.font.name = "Cambria Math"
        r.font.size = Pt(10.0)
        r.font.color.rgb = NAVY_RGB

    def _add_markdown_table(table_lines: list[str]) -> None:
        nonlocal rendered_tables
        rows_raw: list[list[str]] = []
        for idx_r, raw_ln in enumerate(table_lines):
            stripped = raw_ln.strip()
            if stripped.startswith("|"):
                stripped = stripped[1:]
            if stripped.endswith("|") and not stripped.endswith(r"\|"):
                stripped = stripped[:-1]
            cells = [c.replace(r"\|", "|").strip() for c in re.split(r"(?<!\\)\|", stripped)]
            # Skip alignment separator line (|---|:---:|---:|)
            if idx_r == 1 and all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells if c):
                continue
            rows_raw.append(cells)

        if not rows_raw:
            return
        rendered_tables += 1
        n_cols = max(len(r) for r in rows_raw)
        tbl = doc.add_table(rows=len(rows_raw), cols=n_cols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = True
        _set_table_borders(tbl)

        font_sz = 8.2 if n_cols >= 7 else (8.8 if n_cols >= 5 else 9.3)

        for r_idx, row_vals in enumerate(rows_raw):
            row = tbl.rows[r_idx]
            # Prevent row split across pages; mark header row as repeating
            trPr = row._tr.get_or_add_trPr()
            trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            if r_idx == 0:
                trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

            is_hdr = r_idx == 0
            for c_idx in range(n_cols):
                val = row_vals[c_idx] if c_idx < len(row_vals) else ""
                cell = row.cells[c_idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
                if is_hdr:
                    _set_cell_shading(cell, NAVY_HEX)
                elif r_idx % 2 == 0:
                    _set_cell_shading(cell, ZEBRA_HEX)

                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.08
                if is_hdr:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
                elif _is_numeric_cell(val):
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT

                _add_formatted_runs(
                    p,
                    val,
                    base_font="Calibri",
                    base_size_pt=font_sz,
                    base_color=WHITE_RGB if is_hdr else BODY_RGB,
                    force_bold=is_hdr,
                )

        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)

    # Main Block Parsing Loop
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^(\*{3,}|-{3,}|_{3,})$", stripped):
            i += 1
            continue

        # H1 -> Executive Title Banner (first H1) or Major Heading
        if stripped.startswith("# ") and not stripped.startswith("## "):
            title_txt = stripped[2:].strip()
            if not title_banner_rendered:
                title_banner_rendered = True
                i += 1
                meta_lines: list[str] = []
                # Capture immediate author/institution metadata lines (bold key-value or italic subtitle)
                while i < n:
                    nxt = lines[i].strip()
                    if not nxt:
                        i += 1
                        if meta_lines:
                            break
                        continue
                    if (
                        nxt.startswith("**Yazarlar")
                        or nxt.startswith("**Araştırma")
                        or nxt.startswith("**Kurum")
                        or nxt.startswith("**Tarih")
                        or nxt.startswith("**Program")
                        or nxt.startswith("**Danışman")
                        or (nxt.startswith("*") and nxt.endswith("*") and len(nxt) < 180 and not nxt.startswith("**"))
                    ):
                        meta_lines.append(nxt)
                        i += 1
                    else:
                        break
                _add_title_block(title_txt, meta_lines)
                continue
            else:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(14)
                p.paragraph_format.space_after = Pt(5)
                p.paragraph_format.keep_with_next = True
                _set_paragraph_shading_and_border(p, "", bottom_border_hex=NAVY_HEX)
                _add_formatted_runs(p, title_txt, base_size_pt=14.0, base_color=NAVY_RGB, force_bold=True)
                i += 1
                continue

        # H2 / H3 / H4
        m_hdr = re.match(r"^(#{2,4})\s+(.+)$", stripped)
        if m_hdr:
            lvl = len(m_hdr.group(1))
            htxt = m_hdr.group(2).strip()
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            if lvl == 2:
                p.paragraph_format.space_before = Pt(13)
                p.paragraph_format.space_after = Pt(4)
                _set_paragraph_shading_and_border(p, "", bottom_border_hex=BORDER_HEX)
                _add_formatted_runs(p, htxt, base_size_pt=13.0, base_color=NAVY_RGB, force_bold=True)
            elif lvl == 3:
                p.paragraph_format.space_before = Pt(9.5)
                p.paragraph_format.space_after = Pt(3)
                _add_formatted_runs(p, htxt, base_size_pt=11.5, base_color=SLATE_BLUE_RGB, force_bold=True)
            else:
                p.paragraph_format.space_before = Pt(7)
                p.paragraph_format.space_after = Pt(2)
                _add_formatted_runs(p, htxt, base_size_pt=10.5, base_color=SLATE_BLUE_RGB, force_bold=True)
            i += 1
            continue

        # Display Equation Block: $$...$$ (single-line or multi-line)
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                _add_equation_box(stripped[2:-2])
                i += 1
                continue
            eq_lines = [stripped[2:]]
            i += 1
            while i < n:
                if lines[i].strip().endswith("$$"):
                    eq_lines.append(lines[i].strip()[:-2])
                    i += 1
                    break
                eq_lines.append(lines[i])
                i += 1
            _add_equation_box("\n".join(eq_lines))
            continue

        # Fenced Code Block
        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.left_indent = Cm(0.3)
            p.paragraph_format.right_indent = Cm(0.3)
            p.paragraph_format.line_spacing = 1.05
            _set_paragraph_shading_and_border(p, EQ_BG_HEX, left_border_hex=BORDER_HEX, left_sz=12)
            r = p.add_run("\n".join(code_lines))
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
            r.font.color.rgb = BODY_RGB
            continue

        # Image / Figure Line: ![caption](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt_cap = m_img.group(1).strip()
            img_ref = m_img.group(2).strip()
            img_path = _resolve_image_path(img_ref, md_dir)

            # Check if next non-empty line is a standalone italic caption (*Şekil X: ...*)
            caption_txt = alt_cap
            j_next = i + 1
            while j_next < n and not lines[j_next].strip():
                j_next += 1
            if j_next < n:
                cand_cap = lines[j_next].strip()
                if (
                    (cand_cap.startswith("*") and cand_cap.endswith("*") and not cand_cap.startswith("**"))
                    or cand_cap.startswith("**Şekil")
                    or cand_cap.startswith("Şekil")
                ):
                    caption_txt = cand_cap.strip("*")
                    i = j_next + 1
                else:
                    i += 1
            else:
                i += 1

            if img_path is not None:
                embedded_figures += 1
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                # Portrait pitches (height > width) look crisper at 4.3 in; landscape charts at 6.2 in
                fig_width = Inches(4.4) if "pitch" in img_path.name.lower() else Inches(6.2)
                p_img.add_run().add_picture(str(img_path), width=fig_width)
            else:
                p_miss = doc.add_paragraph(f"[Görsel bulunamadı: {img_ref}]")
                p_miss.alignment = WD_ALIGN_PARAGRAPH.CENTER

            if caption_txt:
                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(8)
                _add_formatted_runs(
                    p_cap,
                    caption_txt,
                    base_font="Calibri",
                    base_size_pt=9.0,
                    base_color=MUTED_RGB,
                    force_italic=True,
                )
            continue

        # Markdown Table Block
        if stripped.startswith("|") and "|" in stripped[1:]:
            tbl_lines: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            _add_markdown_table(tbl_lines)
            continue

        # Blockquote / Academic Callout
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.left_indent = Cm(0.45)
            p.paragraph_format.right_indent = Cm(0.35)
            _set_paragraph_shading_and_border(p, CALLOUT_BG_HEX, left_border_hex=EMERALD_HEX, left_sz=24)
            _add_formatted_runs(p, " ".join(q_lines), base_size_pt=10.0, base_color=NAVY_RGB)
            continue

        # Bulleted List
        m_ul = re.match(r"^(\s*)[-*•]\s+(.+)$", line)
        if m_ul:
            indent_lv = len(m_ul.group(1)) // 2
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.15
            if indent_lv > 0:
                p.paragraph_format.left_indent = Cm(1.0 + 0.55 * indent_lv)
            _add_formatted_runs(p, m_ul.group(2).strip())
            i += 1
            continue

        # Numbered List
        m_ol = re.match(r"^(\s*)\d+\.\s+(.+)$", line)
        if m_ol:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.15
            _add_formatted_runs(p, m_ol.group(2).strip())
            i += 1
            continue

        # Standard Paragraph (merge wrapped continuation lines cleanly)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith(">")
                or nxt.startswith("$$")
                or nxt.startswith("```")
                or nxt.startswith("![")
                or re.match(r"^[-*•]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^(\*{3,}|-{3,}|_{3,})$", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5.5)
        p.paragraph_format.line_spacing = 1.18
        _add_formatted_runs(p, " ".join(para_lines))

    output_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_docx))
    print(
        f"Word manuscript saved: {output_docx} "
        f"(Figures embedded: {embedded_figures}, Tables: {rendered_tables}, Equations: {rendered_equations})"
    )
    return output_docx


def main() -> None:
    parser = argparse.ArgumentParser(description="Build publication-ready Word (.docx) from Markdown manuscript.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_MD, help="Path to source Markdown file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DOCX, help="Path to output .docx file.")
    args = parser.parse_args()
    build_paper_docx(args.input, args.output)


if __name__ == "__main__":
    main()
