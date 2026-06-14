from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"
PAPER_FIGURES_DIR = FIGURES_DIR / "paper"
OUT_PATH = PAPER_DIR / "covid_pharma_stock_study_20260614.docx"

BLACK = RGBColor(0, 0, 0)
BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
MUTED = RGBColor(90, 90, 90)

CONTENT_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120
TABLE_HEADER_FILL = "F4F6F9"
TABLE_BORDER = "B7C4D6"


def read_table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required results table: {path}")
    return pd.read_csv(path)


def set_run_font(run, name: str = "Calibri", size: float | None = None, color: RGBColor | None = None, bold=None, italic=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, bottom=80, start=120, end=120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in {"top": top, "bottom": bottom, "start": start, "end": end}.items():
        elem = tc_mar.find(qn(f"w:{side}"))
        if elem is None:
            elem = OxmlElement(f"w:{side}")
            tc_mar.append(elem)
        elem.set(qn("w:w"), str(value))
        elem.set(qn("w:type"), "dxa")


def set_table_borders(table, color: str = TABLE_BORDER, size: str = "6") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def mark_header_row(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = tr_pr.find(qn("w:tblHeader"))
    if header is None:
        header = OxmlElement("w:tblHeader")
        tr_pr.append(header)
    header.set(qn("w:val"), "true")


def set_table_geometry(table, widths_dxa: list[int], indent_dxa: int = TABLE_INDENT_DXA) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")

    tbl_grid = table._tbl.tblGrid
    if tbl_grid is None:
        tbl_grid = OxmlElement("w:tblGrid")
        table._tbl.insert(0, tbl_grid)
    for child in list(tbl_grid):
        tbl_grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        tbl_grid.append(col)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            width = widths_dxa[min(idx, len(widths_dxa) - 1)]
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_paragraph_border_bottom(paragraph, color: str = "D7DBE2") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    bottom = p_bdr.find(qn("w:bottom"))
    if bottom is None:
        bottom = OxmlElement("w:bottom")
        p_bdr.append(bottom)
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "8")
    bottom.set(qn("w:space"), "6")
    bottom.set(qn("w:color"), color)


def set_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_char_1 = OxmlElement("w:fldChar")
    fld_char_1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_char_2 = OxmlElement("w:fldChar")
    fld_char_2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_1)
    run._r.append(instr)
    run._r.append(fld_char_2)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    pf = normal.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(8)
    pf.line_spacing = 1.333
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT

    for style_name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.25

    caption = styles.add_style("Paper Caption", 1)
    caption.font.name = "Calibri"
    caption._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    caption.font.size = Pt(9.5)
    caption.font.color.rgb = MUTED
    caption.font.italic = True
    caption.paragraph_format.space_before = Pt(2)
    caption.paragraph_format.space_after = Pt(10)
    caption.paragraph_format.line_spacing = 1.15

    table_note = styles.add_style("Table Note", 1)
    table_note.font.name = "Calibri"
    table_note._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    table_note._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    table_note.font.size = Pt(9)
    table_note.font.color.rgb = MUTED
    table_note.paragraph_format.space_before = Pt(4)
    table_note.paragraph_format.space_after = Pt(8)
    table_note.paragraph_format.line_spacing = 1.15

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.space_before = Pt(0)
    footer.paragraph_format.space_after = Pt(0)
    run = footer.add_run("COVID-19 External Shock Study | Draft through 2026-06-14 | Page ")
    set_run_font(run, size=9, color=MUTED)
    set_page_number(footer)


def add_title_page(doc: Document) -> None:
    for _ in range(5):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("COVID-19 External Shocks and Pharmaceutical Stock Returns")
    set_run_font(run, size=25, color=RGBColor(32, 55, 72), bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(22)
    run = p.add_run("Prediction Limits and Event-Study Evidence")
    set_run_font(run, size=15, color=RGBColor(43, 81, 99), italic=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(22)
    run = p.add_run("Study draft generated from the G:\\GenAI research pipeline")
    set_run_font(run, size=10.5, color=MUTED)

    metadata = [
        ("Research question", "Do COVID-related external shock variables improve pharmaceutical stock return prediction beyond historical price-based models?"),
        ("Sample", "11 pharmaceutical and biotech tickers, with vaccine-exposed, treatment-exposed, and comparison firms."),
        ("Study period", "2018-01-31 to 2023-12-21 after feature construction."),
        ("Evidence date", "Pipeline results through 2026-06-14."),
        ("Status", "Academic research draft. Not investment advice."),
    ]
    table = doc.add_table(rows=len(metadata), cols=2)
    set_table_geometry(table, [1900, 7460])
    set_table_borders(table)
    mark_header_row(table.rows[0])
    for row, (label, value) in zip(table.rows, metadata):
        row.cells[0].text = label
        row.cells[1].text = value
        set_cell_shading(row.cells[0], TABLE_HEADER_FILL)
        for idx, cell in enumerate(row.cells):
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    set_run_font(run, size=9.8, color=BLACK, bold=(idx == 0))

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Generated on June 14, 2026")
    set_run_font(run, size=10.5, color=MUTED)
    doc.add_page_break()


def add_paragraph(doc: Document, text: str, *, style: str | None = None, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        set_run_font(r1, bold=True)
        r2 = p.add_run(text[len(bold_prefix):])
        set_run_font(r2)
    else:
        run = p.add_run(text)
        set_run_font(run)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def fmt_float(value: float, digits: int = 4) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.{digits}f}"


def add_dataframe_table(
    doc: Document,
    df: pd.DataFrame,
    columns: list[str],
    headers: list[str],
    widths_dxa: list[int],
    *,
    title: str | None = None,
    note: str | None = None,
) -> None:
    if title:
        p = doc.add_paragraph(style="Paper Caption")
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(title)
        set_run_font(r, size=9.5, color=MUTED, italic=True)

    table = doc.add_table(rows=len(df) + 1, cols=len(columns))
    set_table_geometry(table, widths_dxa)
    set_table_borders(table)
    mark_header_row(table.rows[0])
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = header
        set_cell_shading(cell, TABLE_HEADER_FILL)
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(0)
            for run in paragraph.runs:
                set_run_font(run, size=8.8, bold=True)
    for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
        for col_idx, col in enumerate(columns):
            value = row[col]
            if isinstance(value, float):
                text = fmt_float(value)
            else:
                text = "" if pd.isna(value) else str(value)
            cell = table.rows[row_idx].cells[col_idx]
            cell.text = text
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_run_font(run, size=8.4)

    if note:
        p = doc.add_paragraph(style="Table Note")
        r = p.add_run(note)
        set_run_font(r, size=9, color=MUTED)


def add_figure(doc: Document, image_path: Path, caption: str, width_inches: float = 6.1) -> None:
    if not image_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    shape = p.add_run().add_picture(str(image_path), width=Inches(width_inches))
    shape._inline.docPr.set("title", caption.split(".")[0])
    shape._inline.docPr.set("descr", caption)
    cap = doc.add_paragraph(style="Paper Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    set_run_font(run, size=9.5, color=MUTED, italic=True)


def get_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_text_center(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, fill: str = "#111111") -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    draw.text((xy[0] - (bbox[2] - bbox[0]) / 2, xy[1] - (bbox[3] - bbox[1]) / 2), text, font=font, fill=fill)


def draw_grouped_bar_chart(
    path: Path,
    title: str,
    groups: list[str],
    series: list[str],
    values: list[list[float]],
    *,
    y_label: str,
    colors: list[str],
) -> None:
    width, height = 1900, 1050
    margin_left, margin_right, margin_top, margin_bottom = 170, 90, 130, 250
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = get_font(42)
    label_font = get_font(24)
    small_font = get_font(21)
    tick_font = get_font(18)

    flat = [v for row in values for v in row if pd.notna(v)]
    y_min = min(0, min(flat) * 1.18)
    y_max = max(0, max(flat) * 1.18)
    if abs(y_max - y_min) < 1e-9:
        y_min, y_max = -1.0, 1.0

    def y_to_px(value: float) -> float:
        return margin_top + (y_max - value) / (y_max - y_min) * plot_h

    draw_text_center(draw, (width / 2, 54), title, title_font)
    draw.line((margin_left, margin_top, margin_left, margin_top + plot_h), fill="#333333", width=3)
    zero_y = y_to_px(0)
    draw.line((margin_left, zero_y, margin_left + plot_w, zero_y), fill="#333333", width=2)
    draw.line((margin_left, margin_top + plot_h, margin_left + plot_w, margin_top + plot_h), fill="#333333", width=2)

    for idx in range(6):
        value = y_min + idx * (y_max - y_min) / 5
        y = y_to_px(value)
        draw.line((margin_left - 8, y, margin_left + plot_w, y), fill="#E6EAF0", width=1)
        draw.text((18, y - 11), f"{value:.2f}", font=tick_font, fill="#333333")
    draw.text((20, margin_top - 44), y_label, font=label_font, fill="#333333")

    n_groups = len(groups)
    n_series = len(series)
    group_w = plot_w / max(n_groups, 1)
    bar_gap = group_w * 0.08
    bar_w = (group_w - 2 * bar_gap) / max(n_series, 1) * 0.82
    for group_idx, group in enumerate(groups):
        group_left = margin_left + group_idx * group_w
        center = group_left + group_w / 2
        for series_idx, _ in enumerate(series):
            value = values[group_idx][series_idx]
            if pd.isna(value):
                continue
            x0 = group_left + bar_gap + series_idx * (bar_w * 1.13)
            x1 = x0 + bar_w
            y_val = y_to_px(value)
            top = min(y_val, zero_y)
            bottom = max(y_val, zero_y)
            draw.rectangle((x0, top, x1, bottom), fill=colors[series_idx], outline="#FFFFFF")
        label = group.replace("_", " ")
        words = label.split()
        lines = []
        current = ""
        for word in words:
            proposed = f"{current} {word}".strip()
            if len(proposed) > 13 and current:
                lines.append(current)
                current = word
            else:
                current = proposed
        if current:
            lines.append(current)
        for line_idx, line in enumerate(lines[:3]):
            draw_text_center(draw, (center, margin_top + plot_h + 36 + line_idx * 23), line, tick_font, "#333333")

    legend_x = margin_left
    legend_y = height - 72
    for idx, label in enumerate(series):
        x = legend_x + idx * 270
        draw.rectangle((x, legend_y, x + 28, legend_y + 28), fill=colors[idx])
        draw.text((x + 40, legend_y + 2), label, font=small_font, fill="#333333")
    image.save(path)


def create_event_figures() -> dict[str, Path]:
    PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = read_table("event_study_summary.csv")
    by_type = summary[summary["grouping"].eq("window+event_type")].copy()
    by_type = by_type[by_type["event_type"].isin(["pandemic", "vaccine_result", "vaccine_authorization", "vaccine_approval", "variant"])]
    order = ["pandemic", "vaccine_result", "vaccine_authorization", "vaccine_approval", "variant"]
    by_type["event_type"] = pd.Categorical(by_type["event_type"], categories=order, ordered=True)
    pivot = by_type.pivot_table(index="event_type", columns="window", values="mean_car", aggfunc="first", observed=False)
    pivot = pivot.reindex(order)
    event_path = PAPER_FIGURES_DIR / "event_study_mean_car.png"
    event_windows = ["[-1,1]", "[-2,2]", "[-5,5]"]
    draw_grouped_bar_chart(
        event_path,
        "Mean CAR by COVID/Vaccine Event Type",
        order,
        event_windows,
        [[float(pivot.loc[event_type, window]) for window in event_windows] for event_type in order],
        y_label="Mean CAR",
        colors=["#5179A8", "#84A98C", "#D08C60"],
    )

    rob = read_table("event_study_robustness_summary.csv")
    pandemic = rob[
        (rob["grouping"] == "benchmark+estimation_window+window+event_type")
        & (rob["event_type"] == "pandemic")
        & (rob["window"] == "[-1,1]")
    ].copy()
    vaccine = rob[
        (rob["grouping"] == "benchmark+estimation_window+window+event_type")
        & (rob["event_type"] == "vaccine_authorization")
        & (rob["window"] == "[-2,2]")
    ].copy()
    pandemic["spec"] = pandemic["benchmark"] + " " + pandemic["estimation_window"]
    vaccine["spec"] = vaccine["benchmark"] + " " + vaccine["estimation_window"]
    spec_order = sorted(set(pandemic["spec"]).intersection(vaccine["spec"]))
    p_map = pandemic.set_index("spec")["mean_car"].to_dict()
    v_map = vaccine.set_index("spec")["mean_car"].to_dict()
    robust_path = PAPER_FIGURES_DIR / "event_study_robustness.png"
    draw_grouped_bar_chart(
        robust_path,
        "Event-Study Robustness Across Specifications",
        spec_order,
        ["Pandemic [-1,+1]", "Vaccine auth. [-2,+2]"],
        [[float(p_map[spec]), float(v_map[spec])] for spec in spec_order],
        y_label="Mean CAR",
        colors=["#5179A8", "#D08C60"],
    )
    return {"event": event_path, "robust": robust_path}


def selected_baseline_table() -> pd.DataFrame:
    base = read_table("baseline_model_results.csv")
    test = base[base["split"].eq("test")].copy()
    rows = []
    for model in ["naive_zero", "lasso", "random_forest"]:
        one = test[test["model"].eq(model)].sort_values("rmse").head(1)
        rows.append(one)
    out = pd.concat(rows, ignore_index=True)
    return out[["model", "feature_group", "rmse", "mae", "r2", "directional_accuracy"]]


def selected_advanced_table() -> pd.DataFrame:
    rows = []
    specs = [
        ("lstm_results.csv", "LSTM"),
        ("gru_results.csv", "GRU"),
        ("transformer_results.csv", "Transformer"),
        ("neural_tuning_results.csv", "Tuned neural"),
        ("tree_ensemble_results.csv", "Tree ensembles"),
        ("hybrid_lstm_results.csv", "Hybrid LSTM"),
    ]
    for file_name, label in specs:
        df = read_table(file_name)
        if "split" in df.columns:
            df = df[df["split"].eq("test")]
        best = df.sort_values("rmse").iloc[0].copy()
        best["family"] = label
        rows.append(best)
    out = pd.DataFrame(rows)
    return out[["family", "model", "feature_group", "rmse", "mae", "r2", "directional_accuracy"]]


def selected_event_table() -> pd.DataFrame:
    es = read_table("event_study_summary.csv")
    out = es[
        (es["grouping"] == "window+event_type")
        & (es["event_type"].isin(["pandemic", "vaccine_result", "vaccine_authorization", "vaccine_approval", "variant"]))
        & (es["window"].isin(["[-1,1]", "[-2,2]"]))
    ].copy()
    order = {
        "pandemic": 0,
        "vaccine_result": 1,
        "vaccine_authorization": 2,
        "vaccine_approval": 3,
        "variant": 4,
    }
    out["sort"] = out["event_type"].map(order)
    out = out.sort_values(["sort", "window"])
    return out[["event_type", "window", "n", "mean_car", "t_stat", "p_value"]]


def selected_horizon_table() -> pd.DataFrame:
    th = read_table("target_horizon_results.csv")
    test = th[th["split"].eq("test")].copy()
    best = test.sort_values("rmse").groupby("horizon", as_index=False).head(1)
    return best[["horizon", "model", "feature_group", "rmse", "mae", "r2", "n_obs"]]


def selected_subperiod_table() -> pd.DataFrame:
    subperiod = read_table("subperiod_rolling_origin_results.csv")
    best = subperiod.sort_values("rmse").groupby("regime", as_index=False).head(1)
    order = {
        "pre_covid_2019": 0,
        "covid_crash_2020": 1,
        "acute_covid_2020": 2,
        "vaccine_rollout_2020_2021": 3,
        "omicron_wave_2021_2022": 4,
        "post_acute_2022_2023": 5,
    }
    best["sort"] = best["regime"].map(order)
    best = best.sort_values("sort")
    return best[["regime_label", "model", "feature_group", "rmse", "mae", "r2", "directional_accuracy", "n_obs"]]


def selected_all_model_test_subperiod_table() -> pd.DataFrame:
    all_models = read_table("subperiod_all_models_regression_results.csv")
    focus = all_models[
        all_models["strict_original_oos"].eq(True)
        & all_models["regime"].isin(["year_2022", "year_2023", "post_acute_2022_2023"])
    ].copy()
    best = focus.sort_values("rmse").groupby("regime", as_index=False).head(1)
    order = {"year_2022": 0, "year_2023": 1, "post_acute_2022_2023": 2}
    best["sort"] = best["regime"].map(order)
    best = best.sort_values("sort")
    best["model_family"] = best["prediction_source"].astype(str) + " / " + best["model_detail"].astype(str)
    return best[["regime_label", "model_family", "feature_group", "rmse", "mae", "r2", "directional_accuracy", "n_obs"]]


def add_abstract(doc: Document) -> None:
    add_heading(doc, "Abstract", 1)
    add_paragraph(
        doc,
        "This study asks whether COVID-19 external shock variables improve out-of-sample pharmaceutical stock return prediction beyond price-based models. "
        "Using an unbalanced daily panel of 11 U.S.-listed pharmaceutical and biotech firms from 2018 through 2023, the pipeline constructs price, market, COVID severity, event-window, and company exposure features. "
        "The main prediction target is the future 5-trading-day adjusted-close return, evaluated with time-based train, validation, and test splits. "
        "Naive, Lasso, Random Forest, tree ensemble, recurrent neural network, Transformer, direction-classification, ranking, and hybrid LSTM variants do not produce a stable RMSE improvement over a zero-return baseline. "
        "In contrast, an event study using pre-event market models finds abnormal returns around major COVID and vaccine events, especially negative short-window CAR around the WHO pandemic declaration and negative vaccine authorization CAR in the current sample. "
        "The combined evidence supports a cautious interpretation: public COVID and vaccine shocks mattered for market prices around event dates, but those shocks did not translate into stable daily return predictability in this project. All-model subperiod checks add nuance but do not overturn that interpretation."
    )
    add_paragraph(
        doc,
        "Keywords: COVID-19, pharmaceutical stocks, event study, abnormal returns, machine learning, LSTM, market efficiency."
    )


def add_introduction(doc: Document) -> None:
    add_heading(doc, "1. Introduction", 1)
    add_paragraph(
        doc,
        "COVID-19 created a rare external shock for pharmaceutical firms. Vaccine developers, treatment producers, diversified pharmaceutical companies, and comparison firms faced the same public health crisis but different channels of exposure. "
        "This makes the period useful for asking a narrow empirical question: do external shock variables improve stock return prediction beyond price-based and market-based information?"
    )
    add_paragraph(
        doc,
        "The answer from this repository through June 14, 2026 is deliberately cautious. The predictive models do not reliably beat a zero-return benchmark on out-of-sample RMSE, though rolling-origin subperiod tests show a few tiny improvements in selected regimes. "
        "That result is not a project failure. It is consistent with the empirical difficulty of predicting short-horizon stock returns and with the idea that public information is rapidly incorporated into prices. "
        "The more persuasive evidence appears in the event-study layer, which asks a different question: did major COVID and vaccine events coincide with abnormal returns around the event date?"
    )
    add_paragraph(
        doc,
        "The paper therefore separates prediction from impact measurement. Prediction models test whether features at date t forecast future returns. Event studies test whether realized returns around known information shocks differ from normal market-model returns. "
        "This distinction is the core contribution of the current project draft."
    )


def add_data_methods(doc: Document) -> None:
    summary = read_table("dataset_summary.csv").set_index("metric")["value"]
    events = pd.read_csv(ROOT / "data" / "external" / "covid_events.csv")
    add_heading(doc, "2. Data and Research Design", 1)
    add_paragraph(
        doc,
        "The analysis uses a daily unbalanced panel because several firms do not have identical price histories. The final modeling table contains "
        f"{summary['modeling_rows']} rows across {summary['tickers']} tickers, beginning on {str(summary['start_date'])[:10]} and ending on {str(summary['end_date'])[:10]}. "
        f"The time split uses {summary['train_rows']} training rows, {summary['validation_rows']} validation rows, and {summary['test_rows']} test rows. "
        "No missing COVID or market rows remain in the required modeling data."
    )
    add_paragraph(
        doc,
        "The main target is the future 5-trading-day adjusted-close return: target_next_5d_return = (Adjusted_Close[t+5] - Adjusted_Close[t]) / Adjusted_Close[t]. "
        "All features at date t are designed to use only information available on or before date t. Training covers 2018-2020, validation covers 2021, and the final test period covers 2022-2023."
    )

    feature_rows = pd.DataFrame(
        [
            ["A", "Price-only", "Stock-level lagged returns, volatility, and price-derived features."],
            ["B", "Price plus market", "Group A plus SPY, QQQ, and XLV market/sector controls."],
            ["C", "Price, market, COVID", "Group B plus U.S. COVID severity and vaccination features."],
            ["D", "All features", "Group C plus event-window indicators and company exposure labels."],
        ],
        columns=["group", "label", "description"],
    )
    add_dataframe_table(
        doc,
        feature_rows,
        ["group", "label", "description"],
        ["Group", "Label", "Inputs"],
        [900, 2100, 6360],
        title="Table 1. Feature-group design.",
        note="Feature groups are nested so that the marginal value of COVID and event/exposure variables can be compared against price and market controls.",
    )

    event_table = events[["event_date", "event_type", "affected_company", "event_direction", "event_importance"]].copy()
    add_dataframe_table(
        doc,
        event_table,
        ["event_date", "event_type", "affected_company", "event_direction", "event_importance"],
        ["Date", "Type", "Affected", "Direction", "Importance"],
        [1600, 2450, 1650, 2450, 1210],
        title="Table 2. Curated COVID and vaccine events.",
        note="Events are curated before modeling and are not selected based on observed stock returns.",
    )

    add_heading(doc, "2.1 Predictive Models", 2)
    add_paragraph(
        doc,
        "The baseline prediction layer compares a zero-return benchmark, a train-mean benchmark, Lasso regression with train-only scaling, and a validation-tuned Random Forest. "
        "Additional robustness models include LSTM, GRU, Transformer, tuned recurrent networks, direction classification, cross-sectional ranking, event-window CAR prediction, tree ensembles, and five hybrid LSTM variants."
    )
    add_heading(doc, "2.2 Event Study", 2)
    add_paragraph(
        doc,
        "For each ticker-event pair, a market model is estimated on pre-event trading days [-120,-10]: R_stock = alpha + beta * R_market. "
        "Abnormal return is AR = actual return - expected market-model return. Cumulative abnormal return is calculated over [-1,+1], [-2,+2], and [-5,+5] windows. "
        "The estimation window is strictly before the event window, which protects the event-study design from look-ahead leakage."
    )


def add_results(doc: Document, fig_paths: dict[str, Path]) -> None:
    add_heading(doc, "3. Predictive Modeling Results", 1)
    add_paragraph(
        doc,
        "The main predictive result is stark: the zero-return baseline has the lowest test RMSE among the baseline models. Lasso collapses to the train-mean prediction, and Random Forest does not outperform the naive benchmark. "
        "This means the COVID and event variables do not provide stable incremental out-of-sample predictability for 5-day returns in the current setup."
    )
    baseline = selected_baseline_table()
    add_dataframe_table(
        doc,
        baseline,
        ["model", "feature_group", "rmse", "mae", "r2", "directional_accuracy"],
        ["Model", "Best feature group", "RMSE", "MAE", "R2", "Dir. acc."],
        [1850, 2700, 1200, 1200, 1100, 1310],
        title="Table 3. Best baseline test result by model family.",
        note="Directional accuracy for the zero-return baseline is not substantively meaningful because sign(0) rarely equals a nonzero realized return.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "model_performance_rmse.png",
        "Figure 1. Test RMSE comparison for baseline models and feature groups.",
    )

    add_heading(doc, "3.1 Neural and Tree Extensions", 2)
    add_paragraph(
        doc,
        "Increasing model complexity does not change the main conclusion. The best tuned neural model comes extremely close to the zero-return RMSE, and the best hybrid CNN-LSTM is also close, but neither creates a robust predictive breakthrough. "
        "Tree ensembles and gradient boosting similarly remain worse than the zero-return benchmark on RMSE."
    )
    advanced = selected_advanced_table()
    add_dataframe_table(
        doc,
        advanced,
        ["family", "model", "feature_group", "rmse", "mae", "r2", "directional_accuracy"],
        ["Family", "Model", "Feature group", "RMSE", "MAE", "R2", "Dir. acc."],
        [1550, 1700, 2250, 900, 900, 830, 1230],
        title="Table 4. Best test result from advanced predictive model families.",
        note="These models are treated as robustness checks, not as evidence of reliable trading predictability.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "hybrid_lstm_rmse.png",
        "Figure 2. Hybrid LSTM RMSE comparison. The closest hybrid remains near, but not below, the zero-return benchmark.",
    )

    add_heading(doc, "4. Event-Study Results", 1)
    add_paragraph(
        doc,
        "The event study provides the stronger evidence of market impact. The baseline event-study run produces 30 ticker-event market-model estimates, 330 daily abnormal-return observations, and 90 CAR observations. "
        "The WHO pandemic declaration is associated with significantly negative short-window CAR, while vaccine-result announcements show positive mean CAR but very small sample size. Vaccine authorization windows are negative in the current event sample."
    )
    event_results = selected_event_table()
    add_dataframe_table(
        doc,
        event_results,
        ["event_type", "window", "n", "mean_car", "t_stat", "p_value"],
        ["Event type", "Window", "n", "Mean CAR", "t-stat", "p-value"],
        [2600, 1200, 700, 1500, 1500, 1600],
        title="Table 5. Event-study CAR by event type.",
        note="CAR values are cumulative abnormal returns from the pre-event market model using SPY in the baseline specification.",
    )
    add_figure(
        doc,
        fig_paths["event"],
        "Figure 3. Mean CAR by event type and event window.",
    )

    add_heading(doc, "5. Robustness Checks", 1)
    add_paragraph(
        doc,
        "Four robustness checks address the most likely objections. First, the event study is rerun with SPY and XLV benchmarks and three estimation windows: [-120,-10], [-90,-10], and [-60,-5]. "
        "Second, prediction targets are recomputed for 1, 5, 10, and 20 trading-day horizons. Third, selected prediction models are re-evaluated by COVID market regime using rolling-origin splits so each regime is evaluated after training only on earlier dates. "
        "Fourth, every saved row-level prediction file is scored across 2020-2023 subperiods, including neural, hybrid, ranking, and classification models."
    )
    horizons = selected_horizon_table()
    add_dataframe_table(
        doc,
        horizons,
        ["horizon", "model", "feature_group", "rmse", "mae", "r2", "n_obs"],
        ["Horizon", "Best model", "Feature group", "RMSE", "MAE", "R2", "Test n"],
        [1000, 1850, 2400, 950, 950, 900, 1310],
        title="Table 6. Best test RMSE by target horizon.",
        note="The zero-return naive baseline is the lowest-RMSE model at every tested horizon.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "target_horizon_rmse.png",
        "Figure 4. Target-horizon robustness. RMSE rises with horizon, but the ordering does not produce a predictive win.",
    )
    add_figure(
        doc,
        fig_paths["robust"],
        "Figure 5. Event-study robustness across benchmarks and estimation windows.",
    )
    subperiod = selected_subperiod_table()
    add_dataframe_table(
        doc,
        subperiod,
        ["regime_label", "model", "feature_group", "rmse", "mae", "r2", "directional_accuracy", "n_obs"],
        ["Regime", "Best model", "Feature group", "RMSE", "MAE", "R2", "Dir. acc.", "n"],
        [1800, 1550, 2050, 800, 800, 750, 860, 750],
        title="Table 7. Best rolling-origin test RMSE by COVID market regime.",
        note="Training and validation windows end before each evaluated regime. The post-acute all-feature Random Forest improvement is real but very small.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "subperiod_rolling_origin_best_rmse.png",
        "Figure 6. Best rolling-origin RMSE by COVID market regime.",
    )
    all_model_subperiod = selected_all_model_test_subperiod_table()
    add_dataframe_table(
        doc,
        all_model_subperiod,
        ["regime_label", "model_family", "feature_group", "rmse", "mae", "r2", "directional_accuracy", "n_obs"],
        ["Test subperiod", "Best model", "Feature group", "RMSE", "MAE", "R2", "Dir. acc.", "n"],
        [1450, 2600, 1600, 780, 780, 700, 780, 670],
        title="Table 8. Best strict original-test RMSE from all saved model families.",
        note="Only original test rows are used here. 2020/2021 all-model scores are diagnostic because they overlap original train/validation periods.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "subperiod_all_models_best_rmse.png",
        "Figure 7. Best all-model regression RMSE by strict test subperiod.",
    )


def add_discussion(doc: Document) -> None:
    add_heading(doc, "6. Discussion", 1)
    add_paragraph(
        doc,
        "The findings are not contradictory. Prediction and event impact are different empirical claims. The prediction models ask whether features available at date t can forecast future 5-day returns in broad or regime-specific out-of-sample windows. "
        "The event study asks whether realized returns around major information dates were abnormal relative to a pre-event market model. A market can show event-day abnormal returns while still being hard to predict out of sample."
    )
    add_paragraph(
        doc,
        "The project therefore supports an efficient-market-style interpretation rather than a trading signal. Public COVID and vaccine information appears to be incorporated quickly. "
        "Daily returns after the initial shock contain substantial noise, and adding COVID severity, event-window indicators, and exposure labels does not create a stable forecasting edge."
    )
    add_heading(doc, "6.1 What Went Right", 2)
    add_paragraph(
        doc,
        "The pipeline enforces time-based splits, avoids random train/test splitting, keeps event dates curated outside the return-fitting process, and separates predictive modeling from event-study inference. "
        "It also records negative results rather than hiding them, which is important for an honest academic paper."
    )
    add_heading(doc, "6.2 What Went Wrong or Remained Weak", 2)
    add_paragraph(
        doc,
        "The sample is small for deep learning, especially after splitting by time and ticker. Event-window prediction has only 90 CAR observations. "
        "Some event categories contain only two or four ticker-event observations, so statistical significance must be interpreted cautiously. "
        "The daily frequency may miss intraday reaction and may blur exact announcement timing."
    )
    add_heading(doc, "7. Limitations", 1)
    add_paragraph(
        doc,
        "The study relies on U.S. COVID severity features, a manually curated event table, and a selected set of pharmaceutical firms. It does not yet include intraday data, options-implied information, analyst revisions, firm fundamentals, text sentiment, Google Trends, or China-specific policy shocks. "
        "The event-study tests are simple one-sample t-tests and do not fully solve cross-sectional dependence among firms exposed to the same macro event. "
        "Finally, the project evaluates statistical prediction quality rather than implementable trading performance after transaction costs."
    )
    add_heading(doc, "8. Conclusion", 1)
    add_paragraph(
        doc,
        "As of June 14, 2026, the best interpretation is that COVID-related external shocks affected pharmaceutical stock returns around event dates but did not improve stable out-of-sample short-horizon return prediction. "
        "The ML baseline, neural extensions, tree ensembles, target-horizon robustness, and all-model subperiod evaluation all point to weak or unstable predictability. "
        "The event study supplies the more convincing empirical evidence: major public health and vaccine events coincide with abnormal returns in short event windows. "
        "For the final essay, the clean thesis is therefore not that COVID variables predict stocks, but that event-study methods reveal immediate market impact where forecasting models fail."
    )


def add_reproducibility_appendix(doc: Document) -> None:
    doc.add_page_break()
    add_heading(doc, "Appendix A. Reproducibility Notes", 1)
    add_paragraph(
        doc,
        "Core commands used by the project include python -m src.build_dataset, python -m src.run_baselines, python -m src.event_study, python -m src.models_lstm, python -m src.models_gru, python -m src.models_tree_ensembles, python -m src.models_hybrid_lstm, python -m src.neural_tuning, python -m src.event_study_robustness, python -m src.target_horizon_robustness, python -m src.subperiod_evaluation, and python -m src.subperiod_all_models."
    )
    add_paragraph(
        doc,
        "Generated result tables are stored under outputs/tables and generated figures under outputs/figures. These directories are intentionally ignored by git because they are reproducible artifacts. "
        "The paper source notes are stored in paper/*.md, while this DOCX is also treated as a generated deliverable."
    )
    add_heading(doc, "Appendix B. Source Notes", 1)
    add_paragraph(
        doc,
        "Stock and market data were built from the repository's Yahoo price-download workflow. COVID features were built from the local Our World in Data-derived processed data. "
        "Event dates and company exposure labels are curated local tables under data/external. This document should not be read as financial advice or as a trading system specification."
    )


def build_docx(output_path: Path = OUT_PATH) -> Path:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fig_paths = create_event_figures()
    doc = Document()
    configure_document(doc)
    add_title_page(doc)
    add_abstract(doc)
    add_introduction(doc)
    add_data_methods(doc)
    add_results(doc, fig_paths)
    add_discussion(doc)
    add_reproducibility_appendix(doc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the COVID pharma stock study DOCX draft.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output DOCX path.")
    args = parser.parse_args()
    path = build_docx(args.out)
    print(path)
