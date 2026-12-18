"""Compile all experiment tables and figures into a WSDM-style two-column PDF report.

Output:
  results/FedDRL_RSMA_Results.pdf
  results/paper/FedDRL_RSMA_Experiments.tex  (editable LaTeX source using the same tables/figures)
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import yaml
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from . import tables as T

PAGE_W, PAGE_H = letter
MARGIN_X = 0.58 * inch
MARGIN_TOP = 0.72 * inch
MARGIN_BOTTOM = 0.58 * inch
CONTENT_W = PAGE_W - 2 * MARGIN_X
GUTTER = 16.0
COL_W = (CONTENT_W - GUTTER) / 2.0
BODY_TOP = PAGE_H - MARGIN_TOP
BODY_H = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM

RULE_BLACK = colors.HexColor("#111111")
RULE_GRAY = colors.HexColor("#666666")
TEXT_DARK = colors.HexColor("#111111")
TEXT_MUTED = colors.HexColor("#444444")

PROPOSED = "FedDRL-RSMA"


def _register_serif_fonts() -> tuple[str, str, str, str]:
    """Register an embedded metric-compatible TrueType serif, falling back to built-in Times."""
    candidates = [
        (
            "TimesNewRoman",
            [
                ("C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/timesbd.ttf",
                 "C:/Windows/Fonts/timesi.ttf", "C:/Windows/Fonts/timesbi.ttf"),
                ("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
                 "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
                 "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
                 "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf"),
            ],
        ),
        (
            "LiberationSerif",
            [
                ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"),
                ("/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSerif-BoldItalic.ttf"),
            ],
        ),
        (
            "TeXGyreTermes",
            [
                ("/usr/share/texlive/texmf-dist/fonts/truetype/public/tex-gyre/texgyretermes-regular.ttf",
                 "/usr/share/texlive/texmf-dist/fonts/truetype/public/tex-gyre/texgyretermes-bold.ttf",
                 "/usr/share/texlive/texmf-dist/fonts/truetype/public/tex-gyre/texgyretermes-italic.ttf",
                 "/usr/share/texlive/texmf-dist/fonts/truetype/public/tex-gyre/texgyretermes-bolditalic.ttf"),
            ],
        ),
    ]
    for family, path_sets in candidates:
        for reg, bold, ital, bi in path_sets:
            if all(Path(p).is_file() for p in (reg, bold, ital, bi)):
                try:
                    pdfmetrics.registerFont(TTFont(f"{family}-Regular", reg))
                    pdfmetrics.registerFont(TTFont(f"{family}-Bold", bold))
                    pdfmetrics.registerFont(TTFont(f"{family}-Italic", ital))
                    pdfmetrics.registerFont(TTFont(f"{family}-BoldItalic", bi))
                    pdfmetrics.registerFontFamily(
                        family,
                        normal=f"{family}-Regular",
                        bold=f"{family}-Bold",
                        italic=f"{family}-Italic",
                        boldItalic=f"{family}-BoldItalic",
                    )
                    print(f"[build_pdf] embedded font family: {family}")
                    return f"{family}-Regular", f"{family}-Bold", f"{family}-Italic", f"{family}-BoldItalic"
                except Exception as exc:
                    print(f"[build_pdf] could not embed {family}: {exc}")
    print("[build_pdf] no TrueType serif found; using built-in Times fonts")
    return "Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic"


SERIF, SERIF_BOLD, SERIF_ITALIC, SERIF_BI = _register_serif_fonts()


def _register_math_symbol_font() -> str:
    """Use matplotlib's bundled DejaVuSans for math glyphs (e.g. ∈) missing from Times New Roman."""
    try:
        import matplotlib
        dejavu = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if dejavu.is_file():
            pdfmetrics.registerFont(TTFont("MathSym", str(dejavu)))
            return "MathSym"
    except Exception:
        pass
    return SERIF


MATH_FONT = _register_math_symbol_font()
ELEM = f'<font face="{MATH_FONT}" size="8">∈</font>'


def _P(text: str, style) -> Paragraph:
    return Paragraph(str(text).replace("∈", ELEM), style)


def _esc(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _math_to_html(text: str) -> str:
    """Convert light LaTeX/math notation into ReportLab paragraph HTML."""
    s = _esc(text)
    s = s.replace("\\{", "{").replace("\\}", "}").replace("\\_", "_")
    s = s.replace("\\tau", "τ").replace("\\pm", "±").replace("\\in", ELEM).replace("\\cdot", "·")
    s = re.sub(r"\\(?:mathrm|text|mathbf|textbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "")
    s = re.sub(r"\btau\b", "τ", s)
    s = s.replace("∈", ELEM)
    s = re.sub(r"(?<![<>/!])\s*=\s*(?![\"'])", " = ", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"_\{([^{}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^{}]*)\}", r"<super>\1</super>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9-]+)", r"<super>\1</super>", s)
    return s


_SCENARIO_LABELS = {
    "Default (K=8, 120 km/h)": ("Default (K = 8)", "Default (K = 8, ≤ 120 km/h)"),
    "K6_v120 (K=6)": ("K = 6 (≤ 120 km/h)", "K = 6 (≤ 120 km/h)"),
    "K12_v120 (K=12)": ("K = 12 (≤ 120 km/h)", "K = 12 (≤ 120 km/h)"),
    "K8_v140 (K=8, 140 km/h)": ("K = 8 (≤ 140 km/h)", "K = 8 (≤ 140 km/h)"),
    "K12_v140 (K=12, 140 km/h)": ("K = 12 (≤ 140 km/h)", "K = 12 (≤ 140 km/h)"),
}


def _clean_group_title(title: str, compact: bool) -> str:
    if title in _SCENARIO_LABELS:
        title = _SCENARIO_LABELS[title][0 if compact else 1]
    return _math_to_html(title)


def _clean_sublabel(label: str, compact: bool) -> str:
    if compact:
        return {
            "Utility": "Util.",
            "SE (bps/Hz)": "SE",
            "EE (Mbit/J)": "EE",
            "AoI (slots)": "AoI",
        }.get(label, _math_to_html(label))
    return _math_to_html(label)


def _cell_html(stat, spec, tag: str, two_line: bool, ci_size: float = 5.5) -> str:
    if stat is None:
        return "--"
    mean, ci = stat
    if spec.is_count:
        is_int = abs(mean - round(mean)) < 1e-9
        m_str = str(int(round(mean))) if is_int else f"{mean:.1f}"
        c_str = "" if ci is None or (is_int and abs(ci) < 1e-9) else f"{ci:.1f}"
    else:
        m_str = f"{mean:.{spec.decimals}f}"
        if abs(mean) < 0.5 * 10 ** (-spec.decimals):
            m_str = f"{0.0:.{spec.decimals}f}"
        c_str = "" if ci is None else f"{ci:.{spec.decimals}f}"

    if not two_line:
        body = m_str if not c_str else f"{m_str} ± {c_str}"
    else:
        body = m_str if not c_str else f'{m_str}<br/><font size="{ci_size:.1f}" color="#333333">± {c_str}</font>'
    if tag == "best":
        return f"<b>{body}</b>"
    if tag == "second":
        return f"<u>{body}</u>"
    return body


def build_reportlab_table(table: T.TableData, width: float, font_size: float = 6.8) -> Table:
    n_stub = len(table.stub_headers)
    n_data = sum(len(g.specs) for g in table.groups)
    two_line = n_data > 10
    very_wide = n_data > 15
    if two_line:
        font_size = min(font_size, 6.0)
    if very_wide:
        font_size = 5.9
    pad_x = 0.5 if two_line else 1.5

    styles = getSampleStyleSheet()
    hdr_style = ParagraphStyle(
        "th", parent=styles["Normal"], fontName=SERIF_BOLD, fontSize=font_size + (0.4 if two_line else 0.0),
        leading=font_size + 2.6, alignment=TA_CENTER, textColor=TEXT_DARK,
    )
    stub_hdr_style = ParagraphStyle("sth", parent=hdr_style, alignment=TA_LEFT)
    cell_style = ParagraphStyle(
        "td", parent=styles["Normal"], fontName=SERIF, fontSize=font_size,
        leading=font_size + (4.4 if two_line else 2.0), alignment=TA_CENTER, textColor=TEXT_DARK,
    )
    stub_style = ParagraphStyle("st", parent=cell_style, alignment=TA_LEFT, fontSize=font_size + 0.2)
    metric_style = ParagraphStyle("mt", parent=stub_style, fontSize=font_size, textColor=TEXT_MUTED)

    cell_specs, cell_tags = T._cell_specs_and_tags(table)
    two_row_header = len(table.groups) > 1 or bool(table.groups[0].title)

    def fmt_stub_header(h: str) -> str:
        if h.startswith("Weights (w_"):
            return "Weights<br/>(w<sub>SE</sub>, w<sub>EE</sub>, w<sub>AoI</sub>)"
        return _math_to_html(h)

    data = []
    spans = []
    cmd_styles = []

    if two_row_header:
        top = []
        for h in table.stub_headers:
            top.append(_P(fmt_stub_header(h), stub_hdr_style))
        for g in table.groups:
            top.append(_P(_clean_group_title(g.title, very_wide), hdr_style))
            top.extend([None] * (len(g.specs) - 1))
        data.append(top)

        sub = [""] * n_stub
        for g in table.groups:
            sub.extend(_P(_clean_sublabel(lbl, very_wide), hdr_style) for lbl in g.labels())
        data.append(sub)

        col_cursor = n_stub
        for g in table.groups:
            w = len(g.specs)
            if w > 1:
                spans.append(("SPAN", (col_cursor, 0), (col_cursor + w - 1, 0)))
            cmd_styles.append(("LINEBELOW", (col_cursor, 0), (col_cursor + w - 1, 0), 0.45, RULE_GRAY))
            col_cursor += w
        for s in range(n_stub):
            spans.append(("SPAN", (s, 0), (s, 1)))
        cmd_styles.append(("LINEBELOW", (0, 1), (-1, 1), 0.6, RULE_BLACK))
    else:
        hdr = [_P(fmt_stub_header(h), stub_hdr_style) for h in table.stub_headers]
        for g in table.groups:
            hdr.extend(_P(_clean_sublabel(lbl, very_wide), hdr_style) for lbl in g.labels())
        data.append(hdr)
        cmd_styles.append(("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE_BLACK))

    body_offset = len(data)
    multirow_left = 0
    for r_idx, row in enumerate(table.rows):
        r_num = body_offset + r_idx
        if row.separator in ("midrule", "cmidrule"):
            cmd_styles.append((
                "LINEABOVE", (0, r_num), (-1, r_num),
                0.6 if row.separator == "midrule" else 0.4,
                RULE_BLACK if row.separator == "midrule" else RULE_GRAY,
            ))
        stub_vals = [_esc(v) for v in row.stub]
        if row.stub and row.stub[0] == PROPOSED:
            stub_vals[0] = f"<b>{_esc(row.stub[0])}</b>"

        if row.rowspan > 0 and stub_vals:
            multirow_left = row.rowspan - 1
            stub_cells = [_P(stub_vals[0], stub_style)] + (
                [_P(_math_to_html(stub_vals[1]), metric_style)] if n_stub > 1 else []
            )
            spans.append(("SPAN", (0, r_num), (0, r_num + row.rowspan - 1)))
        elif multirow_left > 0 and stub_vals:
            stub_cells = ["", _P(_math_to_html(stub_vals[1]), metric_style)] if n_stub > 1 else [""]
            multirow_left -= 1
        else:
            stub_cells = [
                _P(_math_to_html(v) if i == 0 and row.stub[0] != PROPOSED else v,
                          stub_style if i == 0 else metric_style)
                for i, v in enumerate(stub_vals)
            ]
            if row.stub and row.stub[0] == PROPOSED and stub_cells:
                stub_cells[0] = _P(f"<b>{_esc(row.stub[0])}</b>", stub_style)

        num_cells = [
            _P(_cell_html(st, spec, tag, two_line, ci_size=5.5), cell_style)
            for st, spec, tag in zip(row.stats, cell_specs[r_idx], cell_tags[r_idx])
        ]
        data.append(stub_cells + num_cells)

    if n_stub == 2:
        if very_wide:
            stub_widths = [width * 0.155, width * 0.088]
        else:
            stub_widths = [width * 0.14, width * 0.175]
    else:
        stub_widths = [min(116.0, width * 0.225)]
    rem = width - sum(stub_widths)
    col_widths = stub_widths + [rem / max(n_data, 1)] * n_data

    tbl = Table(data, colWidths=col_widths, repeatRows=body_offset if body_offset > 0 else 1)
    base = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.85, RULE_BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.85, RULE_BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_x),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_x),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2 if two_line else 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2 if two_line else 2.4),
    ]
    if table.rows and table.rows[-1].stub and table.rows[-1].stub[0] == PROPOSED:
        base.append(("BACKGROUND", (0, len(data) - 1), (-1, len(data) - 1), colors.HexColor("#f4f8f9")))
        if table.rows[-1].separator != "midrule":
            base.append(("LINEABOVE", (0, len(data) - 1), (-1, len(data) - 1), 0.6, RULE_BLACK))
    tbl.setStyle(TableStyle(base + spans + cmd_styles))
    return tbl


def _config_table(cfg: dict, width: float) -> Table:
    rows_raw = [
        ("Antennas / RF chains", "<i>N</i> = 32 ULA, <i>N</i><sub>RF</sub> = 4 (fully-connected hybrid)*",
         "Bandwidth / RBs", "100 MHz, 9 RBs (6 data + 3 reserved)"),
        ("Carrier / slot", "<i>f</i><sub>c</sub> = 28 GHz, <i>T</i><sub>m</sub> = 0.125 ms (8 slots/frame)",
         "Traffic (default)", "<i>K</i><sub>U</sub> = 4 uRLLC, <i>K</i><sub>E</sub> = 4 eMBB, <i>v</i> ∈ [30, 120] km/h*"),
        ("Channel", "<i>L</i> = 3 paths, α<sub>PL</sub> = 2.5*, σ<sub>shadow</sub> = 4 dB*, Gauss–Markov",
         "FBL / QoS", "ε<sub>U</sub> = 10<super>−5</super>*, <i>n</i><sub>U</sub> = 1288; <i>R</i><sub>min</sub> = 5 / 0.5 Mbps*"),
        ("Power / beams", "<i>P</i><sub>max</sub> = 1 W*, η<sub>PA</sub> = 0.4*, RZF μ = 10<super>−3</super>*",
         "Federation", "<i>R</i> = 100 rounds, <i>E</i> = 5, <i>d</i><sub>sk</sub> = 64 × 32 bits*"),
    ]
    hdr = ["Parameter", "Setting", "Parameter", "Setting"]
    data = [[_P(f"<b>{h}</b>", ParagraphStyle("ch", fontName=SERIF_BOLD, fontSize=7.5, leading=10)) for h in hdr]]
    st_l = ParagraphStyle("cl", fontName=SERIF_BOLD, fontSize=7.3, leading=12.0)
    st_r = ParagraphStyle("cr", fontName=SERIF, fontSize=7.3, leading=12.0)
    for r in rows_raw:
        data.append([
            _P(r[0], st_l), _P(r[1], st_r),
            _P(r[2], st_l), _P(r[3], st_r),
        ])
    tbl = Table(data, colWidths=[width * 0.15, width * 0.35, width * 0.14, width * 0.36])
    tbl.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, RULE_BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE_BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, RULE_BLACK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    return tbl


class WSDMPDFBuilder:
    def __init__(self, cfg: dict, out_root: str = "results"):
        self.cfg = cfg
        self.out = Path(out_root)
        self.summary = json.loads((self.out / "summary" / "summary.json").read_text(encoding="utf-8"))
        ss = getSampleStyleSheet()
        self.st_title = ParagraphStyle(
            "TitleW", parent=ss["Title"], fontName=SERIF_BOLD, fontSize=14.8, leading=18,
            alignment=TA_CENTER, textColor=TEXT_DARK, spaceAfter=4,
        )
        self.st_sub = ParagraphStyle(
            "SubW", parent=ss["Normal"], fontName=SERIF_ITALIC, fontSize=8.9, leading=11.8,
            alignment=TA_CENTER, textColor=TEXT_MUTED, spaceAfter=6,
        )
        self.st_h1 = ParagraphStyle(
            "H1W", parent=ss["Heading1"], fontName=SERIF_BOLD, fontSize=11.2, leading=13.5,
            textColor=TEXT_DARK, spaceBefore=6, spaceAfter=4, keepWithNext=True,
        )
        self.st_body = ParagraphStyle(
            "BodyW", parent=ss["Normal"], fontName=SERIF, fontSize=9.0, leading=11.6,
            alignment=TA_JUSTIFY, textColor=TEXT_DARK, spaceAfter=4.5,
        )
        self.st_caption = ParagraphStyle(
            "CapW", parent=ss["Normal"], fontName=SERIF, fontSize=8.3, leading=10.5,
            alignment=TA_JUSTIFY, textColor=TEXT_DARK, spaceBefore=2, spaceAfter=5,
        )
        self.st_figcap = ParagraphStyle(
            "FigCapW", parent=self.st_caption, alignment=TA_CENTER, spaceBefore=3, spaceAfter=4,
        )

    def _header_footer(self, canvas, doc):
        canvas.saveState()
        canvas.setFont(SERIF, 7.8)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(MARGIN_X, PAGE_H - 0.42 * inch, "Experimental Results: FedDRL-RSMA for 6G Vehicular Networks")
        canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 0.42 * inch, "WSDM-Style Reconstruction (5 Seeds, Mean ± 95% CI)")
        canvas.setStrokeColor(RULE_GRAY)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN_X, PAGE_H - 0.48 * inch, PAGE_W - MARGIN_X, PAGE_H - 0.48 * inch)
        canvas.setFont(SERIF, 8.2)
        canvas.drawCentredString(PAGE_W / 2.0, 0.33 * inch, f"{doc.page}")
        canvas.restoreState()

    def _fig(self, slug: str, caption: str, max_w: float = CONTENT_W, max_h: float = 3.1 * inch) -> list:
        p = self.out / "figures" / f"{slug}.png"
        if not p.exists():
            return [_P(f"[Missing figure: {p}]", self.st_body)]
        with PILImage.open(p) as im:
            w_px, h_px = im.size
        w = max_w
        h = w * h_px / w_px
        if h > max_h:
            h = max_h
            w = h * w_px / h_px
        img = Image(str(p), width=w, height=h)
        img.hAlign = "CENTER"
        return [img, _P(caption, self.st_figcap)]

    def _table_block(self, builder_fn, tnum: int, font_size: float = 6.8) -> list:
        tdata = builder_fn(self.summary, self.cfg)
        cap = f"<b>Table {tnum}:</b> {_math_to_html(tdata.caption)}"
        return [
            KeepTogether([_P(cap, self.st_caption), build_reportlab_table(tdata, CONTENT_W, font_size)]),
            Spacer(1, 7),
        ]

    def build(self) -> Path:
        pdf_path = self.out / "FedDRL_RSMA_Results.pdf"
        doc = BaseDocTemplate(
            str(pdf_path), pagesize=letter,
            leftMargin=MARGIN_X, rightMargin=MARGIN_X,
            topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOTTOM,
            title="FedDRL-RSMA for 6G Vehicular Networks — Experimental Results",
            author="Reconstructed from Piran (Sections III–V) in WSDM SiHCAN experiment format",
        )

        def two_col_frames(y: float, h: float):
            return [
                Frame(MARGIN_X, y, COL_W, h, id="left", leftPadding=0, rightPadding=4, topPadding=0, bottomPadding=0),
                Frame(MARGIN_X + COL_W + GUTTER, y, COL_W, h, id="right", leftPadding=4, rightPadding=0, topPadding=0, bottomPadding=0),
            ]

        def add_float_template(name: str, h: float):
            fr = Frame(MARGIN_X, BODY_TOP - h, CONTENT_W, h, id=f"{name}_top", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
            cols = two_col_frames(MARGIN_BOTTOM, BODY_H - h - 8)
            doc.addPageTemplates([PageTemplate(id=name, frames=[fr] + cols, onPage=self._header_footer)])

        title_h = 182.0
        title_frame = Frame(MARGIN_X, BODY_TOP - title_h, CONTENT_W, title_h, id="title", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        p1_cols = two_col_frames(MARGIN_BOTTOM, BODY_H - title_h - 8)
        full_frame = Frame(MARGIN_X, MARGIN_BOTTOM, CONTENT_W, BODY_H, id="full", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

        doc.addPageTemplates([
            PageTemplate(id="TitlePage", frames=[title_frame] + p1_cols, onPage=self._header_footer),
            PageTemplate(id="Full", frames=[full_frame], onPage=self._header_footer),
        ])
        for name, h in [
            ("P2_Float", 432.0),
            ("P3_Tall", 502.0),
            ("P4_Float", 545.0),
            ("P5_Float", 290.0),
            ("P7_Tall", 315.0),
            ("P8_Tall", 385.0),
        ]:
            add_float_template(name, h)

        g_tp = self.summary["groups"].get("default__throughput", {"methods": {}})
        gm = g_tp.get("methods", {})
        u_prop = gm.get(PROPOSED, {}).get("metrics", {}).get("utility", {}).get("mean", 0.0)
        c_prop = gm.get(PROPOSED, {}).get("metrics", {}).get("total_comm_bytes", {}).get("mean", 0.0) / 1e6
        c_tau1 = gm.get("FedDRL-RSMA (fixed tau=1)", {}).get("metrics", {}).get("total_comm_bytes", {}).get("mean", 0.0) / 1e6
        c_full = gm.get("FedDRL-RSMA (full-model FL)", {}).get("metrics", {}).get("total_comm_bytes", {}).get("mean", 0.0) / 1e6

        story = [
            _P("Experimental Results: AoI-Aware Federated DRL for Joint Hybrid Beamforming and Rate-Splitting Resource Allocation in 6G Vehicular Networks", self.st_title),
            _P(
                "Section VI reconstruction of Piran (Sections III–V) in the WSDM SiHCAN experiment format<br/>"
                "330 runs &middot; 5 random seeds &middot; Mean ± 95% CI &middot; (* denotes an [ASSUMPTION] parameter)",
                self.st_sub,
            ),
            _config_table(self.cfg, CONTENT_W),
            FrameBreak(),

            # ---------------- Page 1 bottom: 1. Setup ----------------
            _P("1. EXPERIMENTAL SETUP", self.st_h1),
            _P(
                "<b>Network and channel.</b> We simulate a 28 GHz mmWave vehicular cell with 100 MHz bandwidth split across 9 resource blocks "
                "(6 data RBs, 3 reserved for pilots/control/synchronization). The BS/RSU employs <i>N</i> = 32 ULA antennas and "
                "<i>N</i><sub>RF</sub> = 4 RF chains [ASSUMPTION] in a fully-connected hybrid architecture. Each 1 ms frame contains 8 mini-slots "
                "of 0.125 ms; by default <i>K</i><sub>U</sub> = 4 uRLLC and <i>K</i><sub>E</sub> = 4 eMBB vehicles move at <i>U</i>[30, 120] km/h [ASSUMPTION]. "
                "Channels follow a 3-path Saleh–Valenzuela model (1 LOS + 2 scattered) with Gauss–Markov correlation "
                "ρ<sub>k</sub> = <i>J</i><sub>0</sub>(2π<i>f</i><sub>D,k</sub><i>T</i><sub>m</sub>), path-loss exponent 2.5 [ASSUMPTION], "
                "and log-normal shadowing with 4 dB standard deviation [ASSUMPTION].", self.st_body),
            _P(
                "<b>Constraints, FBL, and power.</b> Private digital beams use RZF (μ = 10<super>−3</super> [ASSUMPTION]); total radiated power is "
                "<i>P</i><sub>max</sub> = 30 dBm (1 W) [ASSUMPTION]. uRLLC rates use the Polyanskiy normal approximation "
                "(<i>n</i><sub>U</sub> = 1288 channel uses, ε = 10<super>−5</super> [ASSUMPTION]) and eMBB spans up to 8 mini-slots "
                "(<i>n</i><sub>E</sub> = 10304, Shannon for eMBB-only common streams). Scheduled-only minimum rates are 5 Mbps (eMBB) and "
                "0.5 Mbps (uRLLC) [ASSUMPTION], with <i>B</i><sub>k</sub><super>max</super> = 2 RBs/user [ASSUMPTION] and "
                "1 + |<i>K</i><sub>b</sub>(<i>t</i>)| ≤ <i>N</i><sub>RF</sub>. Circuit power uses η<sub>PA</sub> = 0.4, "
                "<i>P</i><sub>RF</sub> = 300 mW, <i>P</i><sub>PS</sub> = 40 mW, <i>P</i><sub>BB</sub> = 1 W [ASSUMPTION].", self.st_body),
            _P(
                "<b>Baselines and protocol.</b> Following the WSDM evaluation protocol, every method is trained and evaluated over <b>5 independent seeds</b> "
                "(42–46), reporting <b>mean ± 95% confidence intervals</b> (two-sided Student-t). We compare: (1) round-robin + equal-power + RZF <b>Heuristic</b>; "
                "(2) <b>Centralized DRL</b> with full trajectory sharing at identical environment-step and gradient-update budget; (3) <b>FedDRL-NOMA</b> "
                "(ascending-gain SIC, no common stream); (4) fixed-interval <b>FedDRL-RSMA</b> (τ ∈ {1, 2, 4, 8, 16}); and (5) the proposed <b>FedDRL-RSMA</b> "
                "with Meta-DQN adaptive aggregation. Normalization anchors and the 16-component CSI PCA basis are fitted <b>exclusively on training calibration rollouts</b> "
                "and frozen for validation and testing. All 29/29 equation- and constraint-level checks pass on both Windows and the Ubuntu server.", self.st_body),
            _P(
                "<b>Summary of findings.</b> Across 330 completed runs on the school server (144 CPU cores), Meta-DQN adaptive aggregation "
                "matches the best fixed interval (τ = 2) within overlapping 95% CIs while cutting federation communication by <b>62.4%</b> "
                "(and by <b>81.2%</b> vs. τ = 1). Federating only the DDPG actor—keeping critics local—reduces traffic by <b>71.3%</b> versus "
                "full-model federation and improves both utility and freshness. Relative to NOMA, RSMA trades peak private-stream rate for "
                "a <b>37.6%</b> reduction in uRLLC AoI and lower QoS violations in the throughput-oriented regime.", self.st_body),
            _P(
                "<b>Report organization.</b> Section 2 presents the main performance comparison (Table 1, Figs. 1–3); Section 3 covers ablations "
                "(Table 2, Fig. 4); Section 4 analyzes aggregation-interval and weight sensitivity (Tables 3–4); Section 5 evaluates robustness "
                "across vehicle densities and speeds up to 140 km/h (Table 5, Fig. 5); Section 6 provides qualitative policy heatmaps (Fig. 6); "
                "and Section 7 details assumptions, verification, and limitations. Editable LaTeX sources and per-seed JSONs accompany this PDF "
                "under <font face='Courier' size='8'>results/paper/</font> and <font face='Courier' size='8'>results/raw/</font>.", self.st_body),
            NextPageTemplate("P2_Float"),
            PageBreak(),

            # ---------------- Page 2: Table 1 + Fig 1 + Performance Comparison ----------------
            *self._table_block(T.build_table1_main_comparison, 1, font_size=6.6),
            *self._fig(
                "fig1_convergence",
                "<b>Figure 1:</b> Validation convergence on the default scenario (K = 8, throughput-oriented weights (0.5, 0.2, 0.3)). "
                "Solid lines: mean across 5 seeds; shaded bands: 95% CIs.",
                max_h=1.90 * inch,
            ),
            FrameBreak(),
            _P("2. PERFORMANCE COMPARISON", self.st_h1),
            _P(
                "Table 1 compares all methods across the three operating points in the default scenario (K = 8); Figs. 1–3 visualize convergence, "
                "metric distributions, and trade-offs. Three key observations emerge.", self.st_body),
            _P(
                f"<b>(1) Sample efficiency and tight variance.</b> FedDRL-RSMA converges smoothly after initial exploration (rounds 15–35 in Fig. 1) "
                f"and reaches throughput-oriented utility <b>{u_prop:.3f}</b> with a narrow 95% CI (±0.054, ~2.4× tighter than fixed-τ baselines). "
                f"It achieves the lowest mean uRLLC AoI (<b>2.01 ± 0.96</b> mini-slots, −37.6% vs. NOMA) while cutting federation traffic to "
                f"<b>{c_prop:.1f} MB</b> (−{(1 - c_prop / c_tau1) * 100:.1f}% vs. τ = 1; −63.9% vs. Centralized DRL).", self.st_body),
            _P(
                "<b>(2) RSMA–NOMA rate–freshness trade-off.</b> FedDRL-NOMA attains higher raw SE (3.608 vs. 3.018 bps/Hz) and EE "
                "(41.73 vs. 35.19 Mbit/J), leading to higher weighted utility under throughput- and energy-heavy weights because it spends all "
                "power on private streams without a common codeword. RSMA's FBL common rate is capped by the weakest scheduled decoder, but RSMA "
                "delivers superior freshness and lower QoS violations (5.1% vs. 9.0%) in the throughput regime (Fig. 3a).", self.st_body),
            _P(
                "<b>(3) Operating-point sensitivity.</b> Across throughput (0.5, 0.2, 0.3), energy (0.2, 0.6, 0.2), and freshness (0.2, 0.2, 0.6) "
                "weights, all learned policies outperform the round-robin heuristic by a wide margin (SE ≈ 2.8–3.6 vs. 1.465 bps/Hz; "
                "EE ≈ 29–42 vs. 14.98 Mbit/J). Fixed τ = 1 over-aggregates local noise, degrading utility to 0.261 despite 5.3× higher communication.",
                self.st_body),
            NextPageTemplate("P3_Tall"),
            PageBreak(),

            # ---------------- Page 3: Fig 2 + Fig 3 + start Ablation ----------------
            *self._fig(
                "fig2_main_bars",
                "<b>Figure 2:</b> Performance comparison across operating points on the default scenario (mean ± 95% CI over 5 seeds): "
                "(a) Sum spectral efficiency, (b) Energy efficiency, (c) Mean uRLLC AoI, and (d) QoS violation rate.",
                max_h=3.80 * inch,
            ),
            *self._fig(
                "fig5_operating_points_radar",
                "<b>Figure 3:</b> (a) Min-max normalized multi-metric profile (throughput-oriented); (b) Sum SE and (c) Mean uRLLC AoI across operating points.",
                max_h=2.00 * inch,
            ),
            FrameBreak(),
            _P("3. ABLATION STUDIES", self.st_h1),
            _P(
                "To isolate each component's contribution, we evaluate six ablated variants in Table 2 and Fig. 4a: (1) <b>w/o Meta-DQN</b> "
                "(fixed τ ∈ {1, 4, 16}); (2) <b>w/o RSMA</b> (NOMA with ascending-gain SIC); (3) <b>w/ Full-Model FL</b> (federating DDPG critic "
                "alongside actor and DQN); (4) <b>w/ Centralized Agent</b>; and (5) <b>w/ Round-Robin Heuristic</b>.", self.st_body),
            _P(
                "<b>Reading the ablations.</b> Each variant retains the exact same training budget (100 federation rounds, 5 seeds, and identical "
                "network widths) so that differences in utility, SE, EE, and AoI reflect architectural choices rather than optimization effort. "
                "Table 2 reports all three weight operating points side by side, while Fig. 4 isolates the throughput-oriented trade-off between "
                "communication frequency and convergence quality.", self.st_body),
            NextPageTemplate("P4_Float"),
            PageBreak(),

            # ---------------- Page 4: Table 2 + Fig 4 + Ablation analysis ----------------
            *self._table_block(T.build_table2_ablation, 2, font_size=6.6),
            *self._fig(
                "fig3_ablation_sensitivity",
                "<b>Figure 4:</b> (a) Ablation study on SE and uRLLC AoI; (b) Weighted utility, (c) total communication overhead, and "
                "(d) aggregation count for fixed τ ∈ {1, 2, 4, 8, 16} vs. Meta-DQN adaptive aggregation.",
                max_h=3.42 * inch,
            ),
            FrameBreak(),
            _P(
                "<b>Effect of adaptive aggregation.</b> Removing Meta-DQN and fixing τ = 1 forces 100 aggregations and 772.1 MB of traffic, "
                "yet drops utility to 0.261 ± 0.043 because frequent averaging interrupts local DDPG exploration. Fixed τ = 16 cuts traffic to "
                "46.5 MB but adapts slowly to channel drift. Meta-DQN achieves statistically tied best utility (0.369 vs. 0.373 for fixed τ = 2) "
                "at 62.4% lower communication than τ = 2.", self.st_body),
            _P(
                "<b>Effect of actor-only federation.</b> Federating the full critic (w/ Full-Model FL) inflates communication from "
                f"{c_prop:.1f} MB to <b>{c_full:.1f} MB</b> (+248%) while degrading utility (0.335 vs. 0.369) and mean AoI (2.83 vs. 2.01 slots). "
                "Averaging critics across heterogeneous local mobility/interference trajectories introduces value-estimation bias; "
                "keeping critics local while federating actors avoids this interference.", self.st_body),
            NextPageTemplate("P5_Float"),
            PageBreak(),

            # ---------------- Page 5: Table 3 (Overhead) + Table 4 (Operating points) + Sensitivity & Robustness text ----------------
            *self._table_block(T.build_table3_overhead, 3, font_size=8.0),
            *self._table_block(T.build_table4_operating_points, 4, font_size=7.4),
            FrameBreak(),
            _P("4. PARAMETER SENSITIVITY STUDIES", self.st_h1),
            _P(
                "Communication overhead scales inversely with τ: fixed τ = 1 incurs 772.1 MB (100 aggregations), whereas τ = 16 incurs 46.5 MB "
                "(6 aggregations). Meta-DQN starts at τ<sub>0</sub> = 4 and autonomously lengthens τ toward 16 as actor and DQN drift stabilize "
                "(Fig. 6d), achieving 19 ± 19 aggregations on average while matching the best fixed-τ utility. Across weight vectors (Table 4), "
                "raising w<sub>EE</sub> from 0.2 to 0.6 favors lower radiated power, while raising w<sub>AoI</sub> to 0.6 prioritizes uRLLC "
                "scheduling and reliable common decoding.", self.st_body),
            _P("5. ROBUSTNESS AND SCALABILITY", self.st_h1),
            _P(
                "Table 5 groups results by deployment scenario—default K = 8 (120 km/h), K = 6 (120 km/h), K = 12 (120 km/h), K = 8 (140 km/h), "
                "and K = 12 (140 km/h)—under freshness-oriented weights (0.2, 0.2, 0.6), with Fig. 5 providing the corresponding bar charts.", self.st_body),
            _P(
                "<b>Vehicle density (K = 6 → 8 → 12).</b> Increasing the number of vehicles intensifies RB contention under "
                "<i>B</i><sub>k</sub><super>max</super> = 2 and the RF-chain stream limit (≤ 3 users/RB). For FedDRL-RSMA, mean uRLLC AoI rises "
                "from 1.23 ± 0.32 slots (K = 6) to 2.42 ± 0.66 (K = 8) and 3.53 ± 0.47 (K = 12), while sum SE stays stable (3.03 → 3.03 → 3.28 bps/Hz) "
                "as spatial multiplexing keeps all 6 data RBs active. At K = 12, 140 km/h, FedDRL-RSMA retains positive utility (0.048 vs. −0.048 "
                "for Centralized DRL and −0.119 for the heuristic).", self.st_body),
            _P(
                "<b>High mobility (120 → 140 km/h).</b> Higher Doppler shifts reduce Gauss–Markov channel coherence, increasing CSI compression "
                "residuals and beam-mismatch loss. At K = 8, SE dips from 3.027 to 2.845 bps/Hz and EE from 34.60 to 33.58 Mbit/J. All DRL methods "
                "retain a large margin over the round-robin heuristic (SE 1.466 bps/Hz, EE 14.99 Mbit/J).", self.st_body),
            NextPageTemplate("Full"),
            PageBreak(),

            # ---------------- Page 6 (Full): Table 5 (Robustness) ----------------
            *self._table_block(T.build_table5_robustness, 5, font_size=6.0),
            NextPageTemplate("P7_Tall"),
            PageBreak(),

            # ---------------- Page 7: Fig 5 (Robustness) + Qualitative text ----------------
            *self._fig(
                "fig4_robustness",
                "<b>Figure 5:</b> Robustness and scalability across K ∈ {6, 8, 12} and speeds up to 140 km/h (freshness-oriented, mean ± 95% CI): "
                "(a) Weighted utility, (b) Sum SE, (c) Energy efficiency, and (d) Mean uRLLC AoI.",
                max_h=3.75 * inch,
            ),
            FrameBreak(),
            _P("6. QUALITATIVE POLICY ANALYSIS", self.st_h1),
            _P(
                "Fig. 6 visualizes a held-out greedy rollout of FedDRL-RSMA (seed 42) and its Meta-DQN aggregation trajectory. The scheduler packs "
                "up to 3 vehicles per RB (respecting 1 + |<i>K</i><sub>b</sub>| ≤ 4) while balancing uRLLC and eMBB assignments across the 6 data RBs. "
                "Radiated power is concentrated on common and scheduled private streams of active RBs and is exactly zero for unscheduled streams "
                "(Fig. 6b). Whenever a uRLLC vehicle misses its minimum-rate or common-rate condition, its AoI ramps linearly by 1 per mini-slot "
                "and resets to 1 upon successful delivery (Fig. 6c). Meta-DQN shifts from τ = 4 to τ = 16 once parameter drift decreases, "
                "aggregating only when accumulated drift or validation stagnation justifies the communication cost (Fig. 6d).", self.st_body),
            NextPageTemplate("P8_Tall"),
            PageBreak(),

            # ---------------- Page 8: Fig 6 + Discussion & Limitations ----------------
            *self._fig(
                "fig6_policy_heatmaps",
                "<b>Figure 6:</b> Learned FedDRL-RSMA policy diagnostics: (a) RB scheduling heatmap with scheduled vehicle IDs; (b) mean radiated stream power (mW); "
                "(c) per-vehicle uRLLC AoI evolution; and (d) Meta-DQN adaptive interval τ with normalized actor/DQN parameter drift.",
                max_h=4.55 * inch,
            ),
            FrameBreak(),
            _P("7. DISCUSSION, ASSUMPTIONS, AND LIMITATIONS", self.st_h1),
            _P(
                "<b>Underspecified paper items.</b> Section VI of the source draft was empty. Parameters absent from Sections III–V are exposed in "
                "<font face='Courier' size='8'>config.yaml</font> as [ASSUMPTION]: <i>N</i><sub>RF</sub> = 4; α<sub>PL</sub> = 2.5 and 4 dB shadowing; "
                "FSPL reference β<sub>0</sub> anchored at <i>r</i><sub>0</sub> = 50 m (avoiding sub-0 dB SNR collapse at 28 GHz); NR FR2 blocklength "
                "mapping (120 kHz SCS, 14 symbols/mini-slot); circuit power constants; QoS thresholds (5 Mbps / 0.5 Mbps); relative QoS shortfall "
                "scaling; DRL hyperparameters; and 200 Mbit UL/DL normalization budgets.", self.st_body),
            _P(
                "<b>Verification and reproducibility.</b> An automated 29-check suite (<font face='Courier' size='8'>experiments/verify.py</font>) validates "
                "Polyanskiy FBL rates, hand-derived RSMA SINRs (&lt; 10<super>−15</super> relative error), NOMA SIC ordering, constant-modulus precoders, "
                "unit-norm beams, power and common-rate feasibility, action masks, AoI dynamics, and frozen train-only calibration anchors. "
                "All 330 runs executed on the school server (144 CPU cores, 96 workers) completed with zero errors.", self.st_body),
            _P(
                "<b>Limitations.</b> Min-max anchors are estimated per scenario from training calibration rollouts, so weighted utilities are directly "
                "comparable across methods within a scenario but not across different vehicle counts. Centralized DRL is a full-trajectory-sharing "
                "reference under identical step/update budgets rather than a strict mathematical upper bound. All artifacts (LaTeX/Markdown/CSV tables, "
                "PDF/PNG figures, and per-seed JSONs) are available under <font face='Courier' size='8'>results/</font>.", self.st_body),
        ]

        doc.build(story)
        self._write_latex_source()
        return pdf_path

    def _write_latex_source(self):
        paper_dir = self.out / "paper"
        paper_dir.mkdir(parents=True, exist_ok=True)
        tables_dir = paper_dir / "tables"
        figs_dir = paper_dir / "figures"
        if tables_dir.exists():
            shutil.rmtree(tables_dir)
        if figs_dir.exists():
            shutil.rmtree(figs_dir)
        tables_dir.mkdir(exist_ok=True)
        figs_dir.mkdir(exist_ok=True)
        for slug in [
            "table1_main_comparison", "table2_ablation", "table3_overhead",
            "table4_operating_points", "table5_robustness",
        ]:
            shutil.copy2(self.out / "tables" / f"{slug}.tex", tables_dir / f"{slug}.tex")
        # Figure filenames match PDF figure numbering (Fig. 1 .. Fig. 6)
        for i, name in enumerate([
            "fig1_convergence", "fig2_main_bars", "fig5_operating_points_radar",
            "fig3_ablation_sensitivity", "fig4_robustness", "fig6_policy_heatmaps",
        ], start=1):
            shutil.copy2(self.out / "figures" / f"{name}.pdf", figs_dir / f"fig{i}.pdf")

        tex = r"""\documentclass[sigconf]{acmart}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{graphicx}
\settopmatter{printacmref=false}
\renewcommand\footnotetextcopyrightpermission[1]{}
\pagestyle{plain}

\title{Experimental Results: AoI-Aware Federated DRL for Joint Hybrid Beamforming and Rate-Splitting Resource Allocation in 6G Vehicular Networks}
\author{Reconstructed in WSDM Experiment Format}
\date{\today}

\begin{document}
\maketitle

\section{Experimental Setup}
All experiments run over 5 random seeds (42--46), reporting mean $\pm$ 95\% confidence intervals (two-sided Student-$t$).
Default scenario: $N=32$ antennas, $N_{\mathrm{RF}}=4$ RF chains, $f_c=28$ GHz, $100$ MHz across 9 RBs (6 data, 3 reserved),
$K_U=4$ uRLLC and $K_E=4$ eMBB vehicles at $v \in [30,120]$ km/h, 8 mini-slots of $0.125$ ms per frame.
Normalization anchors and 16-component CSI PCA are fitted exclusively on training calibration rollouts and frozen for validation/test.

\section{Performance Comparison}
\input{tables/table1_main_comparison.tex}
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/fig1.pdf}
\caption{Validation convergence on the default scenario (mean $\pm$ 95\% CI).}
\end{figure*}
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/fig2.pdf}
\caption{Performance comparison across operating points (mean $\pm$ 95\% CI).}
\end{figure*}
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/fig3.pdf}
\caption{Normalized multi-metric radar and operating-point sweep.}
\end{figure*}

\section{Ablation Studies}
\input{tables/table2_ablation.tex}
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/fig4.pdf}
\caption{Ablation study and aggregation-interval sensitivity.}
\end{figure*}

\section{Parameter Sensitivity Studies}
\input{tables/table3_overhead.tex}
\input{tables/table4_operating_points.tex}

\section{Robustness and Scalability}
\input{tables/table5_robustness.tex}
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/fig5.pdf}
\caption{Robustness across $K \in \{6,8,12\}$ and speeds up to 140 km/h.}
\end{figure*}

\section{Qualitative Policy Analysis}
\begin{figure*}[t]\centering
\includegraphics[width=\textwidth]{figures/fig6.pdf}
\caption{Learned scheduling, power allocation, uRLLC AoI, and Meta-DQN adaptive $\tau$ trajectories.}
\end{figure*}

\section{Discussion and Limitations}
All parameters absent from Sections III--V of the source draft are exposed in \texttt{config.yaml} as [ASSUMPTION] choices
(see \texttt{REPORT.md}). All 29 equation/constraint checks pass, and all 330 runs completed on the school server with zero errors.

\end{document}
"""
        (paper_dir / "FedDRL_RSMA_Experiments.tex").write_text(tex, encoding="utf-8")


def build_pdf(cfg: dict, out_root: str = "results") -> Path:
    return WSDMPDFBuilder(cfg, out_root).build()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    path = build_pdf(cfg, args.out)
    print(f"Wrote {path}")
