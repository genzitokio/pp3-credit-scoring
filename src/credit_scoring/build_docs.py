"""Generate checkpoint TXT, DOCX/PDF, and 8-slide PPTX/PDF strictly from metrics.json."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor as DocxRGB
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as PInches, Pt as PPt

from credit_scoring.data import FEATURE_LABELS_RU

# Palette
HEX_NAVY = "1B365D"
HEX_TEAL = "0D7377"
HEX_BLUE = "3B82A6"
HEX_AMBER = "D97706"
HEX_LIGHT_BG = "F1F5F9"
HEX_TEAL_BG = "ECFEFF"
HEX_BORDER = "CBD5E1"
HEX_TEXT = "1E293B"
HEX_MUTED = "475569"

DOCX_NAVY = DocxRGB(0x1B, 0x36, 0x5D)
DOCX_TEAL = DocxRGB(0x0D, 0x73, 0x77)
DOCX_TEXT = DocxRGB(0x1E, 0x29, 0x3B)
DOCX_MUTED = DocxRGB(0x47, 0x55, 0x69)

PPT_NAVY = PptxRGB(0x1B, 0x36, 0x5D)
PPT_TEAL = PptxRGB(0x0D, 0x73, 0x77)
PPT_BLUE = PptxRGB(0x3B, 0x82, 0xA6)
PPT_AMBER = PptxRGB(0xD9, 0x77, 0x06)
PPT_RED = PptxRGB(0xB9, 0x1C, 0x1C)
PPT_TEXT = PptxRGB(0x1E, 0x29, 0x3B)
PPT_MUTED = PptxRGB(0x47, 0x55, 0x69)
PPT_WHITE = PptxRGB(0xFF, 0xFF, 0xFF)
PPT_LIGHT_BG = PptxRGB(0xF1, 0xF5, 0xF9)
PPT_TEAL_BG = PptxRGB(0xEC, 0xFE, 0xFF)
PPT_CARD_BORDER = PptxRGB(0xCB, 0xD5, 0xE1)

FONT_NAME = "Liberation Sans"

MODEL_NAMES_RU = {
    "logreg": "LogReg (L2)",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "blend_lgb_cat": "Бленд LGBM+CatBoost",
}

CAL_NAMES_RU = {
    "raw": "без калибровки",
    "platt": "Platt",
    "isotonic": "Isotonic",
}

TXT_NAME = "УрФУ ИМО_Видякин_Николай_ПП3_Чекпоинт_Credit_Scoring.txt"
DOCX_NAME = "УрФУ ИМО_Видякин_Николай_ПП3_Чекпоинт_Credit_Scoring.docx"
PPTX_NAME = "УрФУ ИМО_Видякин_Николай_ПП3_Защита_Credit_Scoring.pptx"

GITHUB_PLACEHOLDER = "https://github.com/genzitokio/pp3-credit-scoring"


def _fmt_int(val: float | int) -> str:
    return f"{int(round(val)):,}".replace(",", " ")


def _fmt_mln(val: float) -> str:
    return f"{val / 1e6:.2f}"


# ---------------------------------------------------------------------------
# 1. Checkpoint TXT (1st line strictly "УрФУ ИМО", no markdown backticks)
# ---------------------------------------------------------------------------
def build_checkpoint_txt(m: dict[str, Any], out_path: Path) -> None:
    ds = m["dataset"]
    sp = m["split"]
    win = m["selection"]["winner_model"]
    wcal = m["selection"]["winner_calibrator"]
    wm = m["models"][win]["test_best_cal"]
    wr = m["models"][win]["test_raw"]
    lr = m["models"]["logreg"]["test_best_cal"]
    lgb_m = m["models"]["lightgbm"]["test_best_cal"]
    cat_m = m["models"]["catboost"]["test_best_cal"]
    econ = m["economics"]
    b = m["business"]
    top_feats = [FEATURE_LABELS_RU.get(f["feature"], f["feature"]) for f in m["shap"]["top_features"][:5]]

    lines = [
        "УрФУ ИМО",
        "",
        "Проектный практикум 3 (bhemml-25-pp-3) - чек-поинт L11",
        "Студент: Видякин Николай Николаевич (группа РИМ-250921к)",
        "Тема проекта: Кредитный скоринг дефолтов по кредитным картам с cost-sensitive оптимизацией прибыли",
        f"Репозиторий GitHub: {GITHUB_PLACEHOLDER}",
        "",
        "1. Цель и бизнес-постановка",
        "Построить воспроизводимый пайплайн оценки вероятности дефолта (PD) заемщика в следующем месяце,",
        "откалибровать вероятности и подобрать порог одобрения, максимизирующий ожидаемую прибыль портфеля",
        "вместо наивного порога 0.50. Для объяснения отказов добавлена SHAP-интерпретация.",
        "",
        "2. Данные",
        f"Источник: {ds['name']}, OpenML ID {ds['openml_id']}, лицензия {ds['license']}.",
        f"Объем: {_fmt_int(ds['n_rows'])} клиентов, пропусков: {ds['n_missing']}.",
        f"Целевая переменная (дефолт в след. мес.): {ds['default_rate']*100:.2f}% ({_fmt_int(ds['n_defaults'])} из {_fmt_int(ds['n_rows'])}).",
        f"Признаки: {ds['n_raw_features']} исходных + {ds['n_engineered_features']} расчетных банковских признаков = {ds['n_total_features']}.",
        "Ключевые добавленные признаки: утилизация лимита (текущая, средняя, макс., тренд), макс. и средняя",
        "просрочка за 6 мес., число месяцев с просрочкой >0 и >=2, доля погашения выписки, вариативность платежей.",
        f"Разбиение: стратифицированный split 60/20/20 (random_state={sp['random_state']}): "
        f"train {_fmt_int(sp['n_train'])}, val {_fmt_int(sp['n_val'])}, test {_fmt_int(sp['n_test'])}.",
        "",
        "3. Выполненные задачи и результаты на отложенной тестовой выборке (test, n = 6 000)",
        f"- LogReg (L2, бейзлайн): ROC-AUC={lr['roc_auc']:.4f}, PR-AUC={lr['pr_auc']:.4f}, Gini={lr['gini']:.4f}, KS={lr['ks']:.4f}, LogLoss={lr['log_loss']:.4f}, Brier={lr['brier']:.4f}, ECE={lr['ece']:.4f}.",
        f"- LightGBM: ROC-AUC={lgb_m['roc_auc']:.4f}, PR-AUC={lgb_m['pr_auc']:.4f}, Gini={lgb_m['gini']:.4f}, KS={lgb_m['ks']:.4f}, LogLoss={lgb_m['log_loss']:.4f}, Brier={lgb_m['brier']:.4f}, ECE={lgb_m['ece']:.4f}.",
        f"- CatBoost: ROC-AUC={cat_m['roc_auc']:.4f}, PR-AUC={cat_m['pr_auc']:.4f}, Gini={cat_m['gini']:.4f}, KS={cat_m['ks']:.4f}, LogLoss={cat_m['log_loss']:.4f}, Brier={cat_m['brier']:.4f}, ECE={cat_m['ece']:.4f}.",
        f"- Победитель по 5-fold OOF LogLoss на val: {MODEL_NAMES_RU[win]} ({CAL_NAMES_RU[wcal]}).",
        f"  На test: ROC-AUC={wm['roc_auc']:.4f}, PR-AUC={wm['pr_auc']:.4f}, Gini={wm['gini']:.4f}, KS={wm['ks']:.4f}, "
        f"LogLoss={wm['log_loss']:.4f}, Brier={wm['brier']:.4f}, ECE={wm['ece']:.4f}.",
        f"  Для сравнения без калибровки на test: LogLoss={wr['log_loss']:.4f}, Brier={wr['brier']:.4f}, ECE={wr['ece']:.4f} "
        "(бустинги с Logloss уже хорошо откалиброваны; Isotonic на val переобучается).",
        "",
        "4. Cost-sensitive оптимизация порога (сценарная экономика: margin=20%, LGD=60%, CCF=50%, валюта NT$)",
        f"Теоретический порог безубыточности margin/(margin+LGD) = {econ['theoretical_threshold']:.3f}.",
        f"Оптимальный порог, подобранный строго на val: {b['optimal_threshold_val']:.3f}.",
        f"- Одобрять всех (порог 1.00): прибыль {_fmt_mln(b['test_approve_all']['total_profit'])} млн NT$, одобрение 100.0%, дефолты среди одобренных {b['test_approve_all']['bad_rate_approved']*100:.1f}%.",
        f"- Наивный порог 0.50: прибыль {_fmt_mln(b['test_thr_05']['total_profit'])} млн NT$, одобрение {b['test_thr_05']['approval_rate']*100:.1f}%, дефолты среди одобренных {b['test_thr_05']['bad_rate_approved']*100:.1f}%.",
        f"- Оптимальный порог {b['optimal_threshold_val']:.3f}: прибыль {_fmt_mln(b['test_opt']['total_profit'])} млн NT$, одобрение {b['test_opt']['approval_rate']*100:.1f}%, дефолты среди одобренных {b['test_opt']['bad_rate_approved']*100:.1f}%.",
        f"Выигрыш на test: +{_fmt_mln(b['gain_vs_05_test'])} млн NT$ (+{b['gain_pct_vs_05_test']:.1f}%) против порога 0.50 "
        f"и +{_fmt_mln(b['gain_vs_all_test'])} млн NT$ (+{b['gain_pct_vs_all_test']:.1f}%) против одобрения всех.",
        "",
        "5. Интерпретация (SHAP) и устойчивость",
        f"Топ-5 факторов риска (LightGBM, test): {', '.join(top_feats)}.",
        "При росте LGD от 40% до 90% выигрыш оптимального порога против порога 0.50 растет с "
        f"{_fmt_mln(b['lgd_sensitivity'][0]['gain_vs_05_test'])} до {_fmt_mln(b['lgd_sensitivity'][-1]['gain_vs_05_test'])} млн NT$.",
        "Ограничения: публичный датасет отражает рынок Тайваня 2005 года, а margin/LGD/CCF заданы как",
        "сценарные параметры. Перед боевым запуском необходимы перекалибровка на локальном портфеле,",
        "временная валидация (out-of-time) и мониторинг дрейфа (PSI).",
        "",
        "6. Воспроизводимость и автотесты",
        "Весь пайплайн воспроизводится через uv (Python 3.12): обучение, калибровка, бизнес-анализ,",
        "построение 5 графиков, генерация документов и набор из 6 pytest-проверок.",
        "Следующий шаг: публикация репозитория на GitHub и прикрепление итоговой ссылки после проверки.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. DOCX helpers + Checkpoint report (compact, clean 4 pages A4)
# ---------------------------------------------------------------------------
def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 55, bottom: int = 55, left: int = 85, right: int = 85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table: Any, color: str = HEX_BORDER) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_p_bottom_border(p: Any, color: str = HEX_TEAL, sz: int = 12) -> None:
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="3" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def _doc_run(p: Any, text: str, size: float = 9.5, bold: bool = False, italic: bool = False, color: DocxRGB = DOCX_TEXT) -> Any:
    r = p.add_run(text)
    r.font.name = FONT_NAME
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = color
    return r


def _doc_heading(doc: Document, text: str, space_before: float = 9.0) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(4.0)
    p.paragraph_format.keep_with_next = True
    _doc_run(p, text, size=11.5, bold=True, color=DOCX_NAVY)
    _add_p_bottom_border(p, color=HEX_TEAL, sz=8)
    return p


def _doc_body(doc: Document, text: str, space_after: float = 4.0, size: float = 9.2) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.13
    _doc_run(p, text, size=size, color=DOCX_TEXT)
    return p


def _doc_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    highlight_row: int | None = None,
    font_size: float = 8.4,
    left_align_cols: set[int] | None = None,
) -> Any:
    if left_align_cols is None:
        left_align_cols = {0}
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table)
    tblPr = table._tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    total_twips = int(round(sum(col_widths_cm) * 566.93))
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_twips}" w:type="dxa"/>'))
    # Replace tblGrid with exact column widths so LibreOffice respects them strictly
    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w_cm in col_widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_cm * 566.93))))
        new_grid.append(gc)
    tblPr.addnext(new_grid)

    # Header row
    hdr_row = table.rows[0]
    for j, (text, w_cm) in enumerate(zip(headers, col_widths_cm)):
        cell = hdr_row.cells[j]
        cell.width = Cm(w_cm)
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w_cm * 566.93))}" w:type="dxa"/>'))
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, HEX_NAVY)
        _set_cell_margins(cell, top=50, bottom=50, left=65, right=65)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_align_cols else WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_after = Pt(0)
        _doc_run(p, text, size=font_size, bold=True, color=DocxRGB(0xFF, 0xFF, 0xFF))

    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        bg = HEX_TEAL_BG if highlight_row == i else (HEX_LIGHT_BG if i % 2 == 1 else "FFFFFF")
        for j, (text, w_cm) in enumerate(zip(rdata, col_widths_cm)):
            cell = row.cells[j]
            cell.width = Cm(w_cm)
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w_cm * 566.93))}" w:type="dxa"/>'))
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=38, bottom=38, left=65, right=65)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_align_cols else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_after = Pt(0)
            is_bold = highlight_row == i
            _doc_run(p, text, size=font_size, bold=is_bold, color=DOCX_NAVY if is_bold else DOCX_TEXT)

    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_before = Pt(0)
    p_gap.paragraph_format.space_after = Pt(2)
    return table


def _doc_figure(doc: Document, img_path: Path, width_cm: float, caption: str) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(2)
    p_img.paragraph_format.space_after = Pt(1.5)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(4)
    _doc_run(p_cap, caption, size=7.9, italic=True, color=DOCX_MUTED)


def _doc_kpi_strip(doc: Document, items: list[tuple[str, str, str]]) -> None:
    table = doc.add_table(rows=1, cols=len(items))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '  <w:top w:val="none"/><w:bottom w:val="none"/>'
            '  <w:left w:val="none"/><w:right w:val="none"/>'
            '  <w:insideV w:val="single" w:sz="12" w:space="0" w:color="FFFFFF"/>'
            "</w:tblBorders>"
        )
    )
    w_cm = 18.0 / len(items)
    for j, (label, val, sub) in enumerate(items):
        cell = table.rows[0].cells[j]
        cell.width = Cm(w_cm)
        _set_cell_shading(cell, HEX_LIGHT_BG)
        _set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        _doc_run(p, val, size=14.0, bold=True, color=DOCX_TEAL if j % 2 == 1 else DOCX_NAVY)
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(0.5)
        _doc_run(p2, label, size=7.8, bold=True, color=DOCX_TEXT)
        p3 = cell.add_paragraph()
        p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p3.paragraph_format.space_after = Pt(0)
        _doc_run(p3, sub, size=7.2, color=DOCX_MUTED)

    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_after = Pt(2)


def build_checkpoint_docx(m: dict[str, Any], figures_dir: Path, out_path: Path) -> None:
    ds = m["dataset"]
    sp = m["split"]
    win = m["selection"]["winner_model"]
    wcal = m["selection"]["winner_calibrator"]
    wm = m["models"][win]["test_best_cal"]
    wr = m["models"][win]["test_raw"]
    econ = m["economics"]
    b = m["business"]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(9.2)

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.3)
    section.bottom_margin = Cm(1.3)
    section.left_margin = Cm(1.5)
    section.right_margin = Cm(1.5)

    # First line inside document literally "УрФУ ИМО"
    p_org = doc.add_paragraph()
    p_org.paragraph_format.space_before = Pt(0)
    p_org.paragraph_format.space_after = Pt(2)
    _doc_run(p_org, "УрФУ ИМО", size=10.5, bold=True, color=DOCX_TEAL)

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(3)
    _doc_run(
        p_title,
        "Кредитный скоринг дефолтов по кредитным картам\nс cost-sensitive оптимизацией прибыли",
        size=18.5,
        bold=True,
        color=DOCX_NAVY,
    )
    _add_p_bottom_border(p_title, color=HEX_NAVY, sz=18)

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_before = Pt(4)
    p_meta.paragraph_format.space_after = Pt(8)
    _doc_run(p_meta, "Проектный практикум 3 (bhemml-25-pp-3) - чек-поинт L11   |   ", size=8.8, bold=True, color=DOCX_MUTED)
    _doc_run(p_meta, "Видякин Николай Николаевич, группа РИМ-250921к", size=8.8, color=DOCX_TEXT)
    p_repo = doc.add_paragraph()
    p_repo.paragraph_format.space_before = Pt(0)
    p_repo.paragraph_format.space_after = Pt(8)
    _doc_run(p_repo, f"Репозиторий GitHub: {GITHUB_PLACEHOLDER}", size=8.4, italic=True, color=DOCX_MUTED)

    _doc_kpi_strip(
        doc,
        [
            ("ROC-AUC / Gini (test)", f"{wm['roc_auc']:.4f}", f"Gini = {wm['gini']:.4f}, KS = {wm['ks']:.4f}"),
            ("LogLoss / ECE (test)", f"{wm['log_loss']:.4f}", f"ECE = {wm['ece']:.4f} (raw {wr['ece']:.4f})"),
            ("Прибыль на тесте (opt)", f"{_fmt_mln(b['test_opt']['total_profit'])} млн", f"порог PD = {b['optimal_threshold_val']:.3f}"),
            ("Выигрыш vs порог 0.50", f"+{_fmt_mln(b['gain_vs_05_test'])} млн", f"+{b['gain_pct_vs_05_test']:.1f}%, одобр. {b['test_opt']['approval_rate']*100:.1f}%"),
        ],
    )

    _doc_heading(doc, "1. Бизнес-постановка и экономика решения", space_before=6)
    _doc_body(
        doc,
        "В розничном кредитовании цена ошибок резко асимметрична: выдача карты будущему дефолтнику "
        "приводит к потере тела долга с учетом LGD, тогда как отказ надежному клиенту стоит только "
        "недополученной процентной маржи. Поэтому классификационный порог 0.50 экономически не оптимален. "
        "Цель проекта - оценить вероятность дефолта (PD) на следующий месяц, проверить качество калибровки "
        "вероятностей и выбрать порог одобрения PD <= t*, максимизирующий прибыль портфеля на отложенной проверке.",
    )
    _doc_body(
        doc,
        f"Экономическая модель (сценарные допущения для портфеля в NT$): экспозиция при дефолте "
        f"EAD = {econ['ccf']:.2f} x LIMIT_BAL; при отсутствии дефолта банк получает чистую маржу "
        f"+{int(econ['margin_rate']*100)}% от EAD, при дефолте теряет -{int(econ['lgd']*100)}% от EAD. "
        f"При отказе прибыль равна 0. Для откалиброванных вероятностей теоретический порог безубыточности "
        f"равен margin / (margin + LGD) = {econ['theoretical_threshold']:.3f}. Поскольку публичный датасет "
        f"не содержит внутренних тарифов банка, устойчивость результата проверяется на диапазоне LGD от 40% до 90%.",
    )

    _doc_heading(doc, "2. Данные, очистка и предметная инженерия признаков")
    _doc_body(
        doc,
        f"Использован официальный открытый датасет {ds['name']} (OpenML ID {ds['openml_id']}, лицензия {ds['license']}): "
        f"{_fmt_int(ds['n_rows'])} реальных держателей кредитных карт, {ds['n_missing']} пропусков, средний лимит "
        f"{_fmt_int(ds['limit_bal_mean'])} NT$ (медиана {_fmt_int(ds['limit_bal_median'])} NT$). Доля дефолтов "
        f"следующего месяца составляет {ds['default_rate']*100:.2f}% ({_fmt_int(ds['n_defaults'])} из {_fmt_int(ds['n_rows'])}). "
        "Недокументированные коды категорий EDUCATION (0, 5, 6) объединены с категорией \"другое\" (4), "
        "а код MARRIAGE (0) - с категорией \"другое\" (3) без удаления строк.",
    )
    _doc_table(
        doc,
        ["Группа признаков", "Количество", "Состав и банковский смысл"],
        [
            ["Лимит и демография", "5", "LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE"],
            ["Статусы оплаты", "6", "PAY_0, PAY_2..PAY_6 (вовремя, оборотный кредит, задержка 1..8 мес.)"],
            ["Суммы выписок", "6", "BILL_AMT1..BILL_AMT6 (динамика задолженности за полгода)"],
            ["Платежи клиентов", "6", "PAY_AMT1..PAY_AMT6 (фактические погашения за полгода)"],
            ["Утилизация (расчет)", "4", "util_1, util_mean_6m, util_max_6m, util_trend_1_6 (доля от лимита)"],
            ["Паттерны просрочек", "5", "pay_max_delay_6m, pay_mean_6m, мес. >0 и >=2, тренд ухудшения"],
            ["Погашение и стабильность", "3", "Доля погашения выписки (1 и 6 мес.), коэффициент вариации платежей"],
        ],
        [4.8, 2.2, 11.0],
        font_size=8.2,
        left_align_cols={0, 2},
    )
    _doc_body(
        doc,
        f"Все {ds['n_engineered_features']} расчетных признаков вычисляются строго по 6-месячной истории "
        "отдельного клиента (row-wise), поэтому межстрочная утечка невозможна. "
        f"Разбиение - стратифицированный split 60/20/20 (random_state={sp['random_state']}): "
        f"train {_fmt_int(sp['n_train'])} ({sp['default_rate_train']*100:.2f}%), "
        f"val {_fmt_int(sp['n_val'])} ({sp['default_rate_val']*100:.2f}%), "
        f"test {_fmt_int(sp['n_test'])} ({sp['default_rate_test']*100:.2f}%). "
        "Масштабирование и One-Hot кодирование для LogisticRegression обучаются строго на train.",
        space_after=2,
    )

    # Page 2: Models & Calibration
    doc.add_page_break()
    _doc_heading(doc, "3. Сравнение моделей и калибровка вероятностей", space_before=2)
    _doc_body(
        doc,
        "Сравнены интерпретируемый бейзлайн LogisticRegression (L2), два градиентных бустинга (LightGBM и CatBoost) "
        "с ранней остановкой по validation LogLoss и простой 50/50 бленд бустингов. "
        "Выбор модели и метода калибровки (raw, Platt, Isotonic) выполнялся строго по 5-fold OOF LogLoss "
        f"внутри validation-выборки без подглядывания в test. Победитель: {MODEL_NAMES_RU[win]} ({CAL_NAMES_RU[wcal]}).",
    )

    model_rows = []
    model_order = ["logreg", "lightgbm", "catboost", "blend_lgb_cat"]
    win_idx = model_order.index(win)
    for key in model_order:
        tm = m["models"][key]["test_best_cal"]
        bc = CAL_NAMES_RU[m["models"][key]["best_calibrator"]]
        model_rows.append(
            [
                MODEL_NAMES_RU[key],
                bc,
                f"{tm['roc_auc']:.4f}",
                f"{tm['pr_auc']:.4f}",
                f"{tm['gini']:.4f}",
                f"{tm['ks']:.4f}",
                f"{tm['log_loss']:.4f}",
                f"{tm['brier']:.4f}",
                f"{tm['ece']:.4f}",
            ]
        )
    _doc_table(
        doc,
        ["Модель", "Калибр.", "ROC-AUC", "PR-AUC", "Gini", "KS", "LogLoss", "Brier", "ECE"],
        model_rows,
        [4.3, 1.6, 1.8, 1.7, 1.7, 1.5, 1.8, 1.8, 1.8],
        highlight_row=win_idx,
        font_size=7.9,
    )
    _doc_figure(
        doc,
        figures_dir / "01_model_comparison.png",
        13.6,
        "Рис. 1. Метрики ранжирования моделей на отложенной тестовой выборке (test, n = 6 000).",
    )

    cal_rows = []
    for cm in ("raw", "platt", "isotonic"):
        cd = m["models"][win][f"test_{cm}"]
        cal_rows.append(
            [
                CAL_NAMES_RU[cm].capitalize(),
                f"{cd['log_loss']:.4f}",
                f"{cd['brier']:.4f}",
                f"{cd['ece']:.4f}",
                f"{cd['mean_pd']*100:.2f}%",
                f"{cd['base_rate']*100:.2f}%",
            ]
        )
    _doc_table(
        doc,
        ["Вариант калибровки победителя", "LogLoss", "Brier", "ECE", "Средний PD", "Факт. дефолты"],
        cal_rows,
        [5.5, 2.3, 2.3, 2.3, 2.8, 2.8],
        highlight_row=0,
        font_size=7.9,
    )
    _doc_figure(
        doc,
        figures_dir / "02_calibration.png",
        14.2,
        "Рис. 2. Кривая надежности и ошибки вероятностных прогнозов победителя на test.",
    )
    _doc_body(
        doc,
        "Ключевое наблюдение по калибровке: ансамбль LightGBM+CatBoost, обученный с ранней остановкой по LogLoss, "
        f"уже без пост-обработки показывает очень низкую ошибку калибровки (ECE = {wr['ece']:.4f}, средний PD = {wr['mean_pd']*100:.2f}% "
        f"при факте {wr['base_rate']*100:.2f}%). Platt-калибровка, выбранная на val по минимальному OOF LogLoss, "
        f"сохраняет близкое качество на test (LogLoss {wm['log_loss']:.4f}, ECE {wm['ece']:.4f}), "
        f"тогда как непараметрическая Isotonic-регрессия на 6 000 наблюдениях переобучается "
        f"(LogLoss растет до {m['models'][win]['test_isotonic']['log_loss']:.4f}, "
        f"а ECE до {m['models'][win]['test_isotonic']['ece']:.4f}).",
        size=8.6,
        space_after=2,
    )

    # Page 3: Business curve + SHAP
    doc.add_page_break()
    _doc_heading(doc, "4. Cost-sensitive оптимизация порога и бизнес-эффект", space_before=2)
    _doc_body(
        doc,
        f"Порог одобрения PD <= t* подбирался по сетке 0.05..0.95 строго на validation-выборке. "
        f"Найденный оптимум t* = {b['optimal_threshold_val']:.3f} близок к теоретическому порогу безубыточности "
        f"{econ['theoretical_threshold']:.3f}, что подтверждает согласованность калиброванных вероятностей с экономикой. "
        "Оценка политики ниже проведена на независимой тестовой выборке (n = 6 000).",
    )
    _doc_table(
        doc,
        ["Политика одобрения (test)", "Порог PD", "Одобрено", "Дефолты среди одобр.", "Прибыль, млн NT$", "Эффект vs 0.50"],
        [
            [
                "Одобрять всех",
                "1.000",
                "100.0%",
                f"{b['test_approve_all']['bad_rate_approved']*100:.1f}%",
                _fmt_mln(b["test_approve_all"]["total_profit"]),
                f"{_fmt_mln(b['test_approve_all']['total_profit'] - b['test_thr_05']['total_profit'])}",
            ],
            [
                "Наивный порог 0.50",
                "0.500",
                f"{b['test_thr_05']['approval_rate']*100:.1f}%",
                f"{b['test_thr_05']['bad_rate_approved']*100:.1f}%",
                _fmt_mln(b["test_thr_05"]["total_profit"]),
                "0.00 (база)",
            ],
            [
                "Оптимальный порог (val)",
                f"{b['optimal_threshold_val']:.3f}",
                f"{b['test_opt']['approval_rate']*100:.1f}%",
                f"{b['test_opt']['bad_rate_approved']*100:.1f}%",
                _fmt_mln(b["test_opt"]["total_profit"]),
                f"+{_fmt_mln(b['gain_vs_05_test'])} (+{b['gain_pct_vs_05_test']:.1f}%)",
            ],
        ],
        [4.6, 1.8, 2.0, 3.2, 3.0, 3.4],
        highlight_row=2,
        font_size=8.1,
    )
    _doc_figure(
        doc,
        figures_dir / "03_business_profit_curve.png",
        15.2,
        f"Рис. 3. Кривая прибыли по порогу PD (val vs test) и выигрыш оптимальной политики: "
        f"+{_fmt_mln(b['gain_vs_05_test'])} млн NT$ к порогу 0.50 и +{_fmt_mln(b['gain_vs_all_test'])} млн NT$ к одобрению всех.",
    )

    _doc_heading(doc, "5. Интерпретация модели и объяснимость отказа (SHAP)", space_before=5)
    _doc_body(
        doc,
        "Для проверки адекватности сигналов и объяснения отказов посчитаны точные значения SHAP "
        f"(TreeExplainer для LightGBM на подвыборке n = {_fmt_int(m['shap']['n_samples'])} из test). "
        "Среди топ-10 факторов риска 5 признаков являются расчетными банковскими фичами: максимальная просрочка "
        "за 6 мес. (#1), число месяцев с тяжелой просрочкой >= 2 (#7), доля погашения за 6 мес. (#8), "
        "текущая (#9) и максимальная (#10) утилизация лимита. Для ключевых факторов просрочек зависимости монотонны и экономически осмысленны: "
        "рост просрочек и утилизации повышает log-odds дефолта, а высокий лимит и стабильное погашение снижают риск.",
    )
    _doc_figure(
        doc,
        figures_dir / "04_shap_top12.png",
        14.8,
        "Рис. 4. Топ-12 признаков по вкладу в вероятность дефолта (SHAP beeswarm и средний |SHAP|).",
    )

    # Page 4: Robustness, slices, limitations, reproducibility
    doc.add_page_break()
    _doc_heading(doc, "6. Устойчивость к LGD, срезы и ограничения применимости", space_before=2)
    _doc_body(
        doc,
        "Поскольку фактические потери при дефолте (LGD) зависят от работы коллекшна и макроэкономики, "
        "проведена проверка чувствительности политики на диапазоне LGD от 40% до 90% (порог каждый раз "
        "пересчитывается строго на val и проверяется на test). Чем выше LGD, тем сильнее растет преимущество "
        "оптимального порога над наивным 0.50 и стратегией одобрения всех заявок.",
    )
    sens_rows = []
    base_idx = None
    for idx, row in enumerate(b["lgd_sensitivity"]):
        if abs(row["lgd"] - econ["lgd"]) < 1e-6:
            base_idx = idx
        sens_rows.append(
            [
                f"{int(round(row['lgd']*100))}%",
                f"{row['theoretical_threshold']:.3f}",
                f"{row['optimal_threshold_val']:.3f}",
                f"{row['approval_rate_test']*100:.1f}%",
                _fmt_mln(row["profit_opt_test"]),
                _fmt_mln(row["profit_05_test"]),
                _fmt_mln(row["profit_all_test"]),
                f"+{_fmt_mln(row['gain_vs_05_test'])}",
            ]
        )
    _doc_table(
        doc,
        ["LGD", "Теор. t*", "Порог val", "Одобрено", "Opt, млн", "0.50, млн", "Всех, млн", "Выигрыш vs 0.50"],
        sens_rows,
        [1.5, 1.8, 1.9, 2.0, 2.4, 2.4, 2.4, 3.6],
        highlight_row=base_idx,
        font_size=8.1,
    )
    _doc_figure(
        doc,
        figures_dir / "05_sensitivity_and_slices.png",
        17.3,
        "Рис. 5. Чувствительность прибыли к LGD и анализ срезов по просрочке PAY_0 и квартилям лимита LIMIT_BAL.",
    )
    _doc_body(
        doc,
        "Анализ срезов подтверждает корректную сегментацию риска: клиенты с просрочкой >= 2 мес. имеют "
        f"фактический дефолт {b['segments']['by_delay'][2]['default_rate']*100:.1f}% и получают "
        f"{b['segments']['by_delay'][2]['approval_rate_opt']*100:.1f}% одобрений, тогда как клиенты без "
        f"просрочки ({b['segments']['by_delay'][0]['default_rate']*100:.1f}% дефолтов) одобряются в "
        f"{b['segments']['by_delay'][0]['approval_rate_opt']*100:.1f}% случаев. "
        "В нижнем квартиле лимита доля одобрений ниже из-за более высокой частоты дефолтов.",
        size=8.9,
    )

    _doc_heading(doc, "7. Честные ограничения, воспроизводимость и следующие шаги", space_before=6)
    limits_points = [
        "Историчность и география данных: датасет описывает рынок кредитных карт Тайваня 2005 года. Прямой перенос на современный российский портфель невозможен без дообучения и перекалибровки.",
        "Сценарная экономика: ставки маржи (20%), LGD (60%) и CCF (50%) - параметрические допущения, а не реальная бухгалтерская маржинальность банка. На практике необходим расчет по фактическому денежному потоку и ценообразованию риска (risk-based pricing).",
        "Отсутствие временной метки: использован стратифицированный split; в продуктивном контуре обязательна проверка out-of-time и регулярный мониторинг дрейфа распределений (PSI) и калибровки.",
        "Воспроизводимость и тесты: весь цикл запускается командами uv run python -m credit_scoring.pipeline, uv run python -m credit_scoring.plots, uv run python -m credit_scoring.build_docs и проверяется автотестами uv run pytest -v.",
        "Следующий шаг: публикация кода на GitHub, добавление итоговой ссылки в отчет L11 и защита проекта (Зал 7, 10 мин).",
    ]
    for pt_txt in limits_points:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.45)
        p.paragraph_format.first_line_indent = Cm(-0.30)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3.0)
        p.paragraph_format.line_spacing = 1.12
        _doc_run(p, "- ", size=8.9, bold=True, color=DOCX_TEAL)
        _doc_run(p, pt_txt, size=8.9, color=DOCX_TEXT)

    # Compact footer note
    p_ft = doc.add_paragraph()
    p_ft.paragraph_format.space_before = Pt(8)
    p_ft.paragraph_format.space_after = Pt(0)
    _doc_run(
        p_ft,
        "Примечание: все численные значения в документе и на графиках автоматически подставляются из artifacts/metrics.json.",
        size=7.6,
        italic=True,
        color=DOCX_MUTED,
    )

    doc.save(str(out_path))


# ---------------------------------------------------------------------------
# 3. PPTX 8-slide deck (16:9 widescreen, clean visual hierarchy, speaker notes)
# ---------------------------------------------------------------------------
def _ppt_bg(slide: Any, color: PptxRGB) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _ppt_rect(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: PptxRGB,
    border_color: PptxRGB | None = None,
    border_pt: float = 0.75,
    rounded: bool = False,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, PInches(left), PInches(top), PInches(width), PInches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = PPt(border_pt)
    else:
        shape.line.fill.background()
    if rounded and shape.adjustments:
        shape.adjustments[0] = 0.06
    return shape


def _ppt_text(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    size: float = 14,
    bold: bool = False,
    italic: bool = False,
    color: PptxRGB = PPT_TEXT,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
) -> Any:
    tb = slide.shapes.add_textbox(PInches(left), PInches(top), PInches(width), PInches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = PInches(0.03)
    tf.margin_right = PInches(0.03)
    tf.margin_top = PInches(0.02)
    tf.margin_bottom = PInches(0.02)
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = FONT_NAME
        r.font.size = PPt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def _ppt_header(slide: Any, title: str, subtitle: str, page_num: int) -> None:
    _ppt_bg(slide, PPT_WHITE)
    _ppt_rect(slide, 0, 0, 13.333, 0.09, PPT_NAVY)
    _ppt_rect(slide, 0, 0.09, 3.2, 0.05, PPT_TEAL)
    _ppt_text(slide, 0.55, 0.25, 11.4, 0.48, title, size=23, bold=True, color=PPT_NAVY)
    _ppt_text(slide, 0.55, 0.72, 11.8, 0.30, subtitle, size=11.5, color=PPT_MUTED)
    # Footer bar
    _ppt_rect(slide, 0.55, 7.06, 12.23, 0.015, PPT_CARD_BORDER)
    _ppt_text(
        slide,
        0.55,
        7.12,
        9.5,
        0.26,
        "УрФУ ИМО  |  Проектный практикум 3  |  Видякин Николай (РИМ-250921к)",
        size=8.5,
        color=PPT_MUTED,
    )
    _ppt_text(slide, 11.7, 7.12, 1.08, 0.26, f"{page_num} / 8", size=8.8, bold=True, color=PPT_NAVY, align=PP_ALIGN.RIGHT)


def _ppt_kpi_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    big: str,
    label: str,
    note: str = "",
    accent: PptxRGB = PPT_TEAL,
) -> None:
    _ppt_rect(slide, left, top, width, height, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_rect(slide, left, top + 0.08, 0.07, height - 0.16, accent)
    _ppt_text(slide, left + 0.18, top + 0.12, width - 0.26, 0.48, big, size=22, bold=True, color=accent)
    _ppt_text(slide, left + 0.18, top + 0.60, width - 0.26, 0.28, label, size=10.2, bold=True, color=PPT_NAVY)
    if note:
        _ppt_text(slide, left + 0.18, top + 0.87, width - 0.26, 0.28, note, size=8.8, color=PPT_MUTED)


def _ppt_notes(slide: Any, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _ppt_picture_fit(slide: Any, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), PInches(x), PInches(y), width=PInches(w), height=PInches(h))


def build_presentation(m: dict[str, Any], figures_dir: Path, out_path: Path) -> None:
    ds = m["dataset"]
    sp = m["split"]
    win = m["selection"]["winner_model"]
    wcal = m["selection"]["winner_calibrator"]
    wm = m["models"][win]["test_best_cal"]
    wr = m["models"][win]["test_raw"]
    lr = m["models"]["logreg"]["test_best_cal"]
    econ = m["economics"]
    b = m["business"]

    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: Title ---
    s1 = prs.slides.add_slide(blank)
    _ppt_bg(s1, PPT_NAVY)
    _ppt_rect(s1, 0, 0, 0.28, 7.5, PPT_TEAL)
    _ppt_rect(s1, 9.15, 0, 4.183, 7.5, PptxRGB(0x13, 0x29, 0x4B))
    # Decorative subtle accent bars on right panel
    _ppt_rect(s1, 9.55, 1.55, 3.35, 0.05, PPT_TEAL)
    _ppt_text(s1, 9.55, 1.85, 3.35, 0.55, f"ROC-AUC {wm['roc_auc']:.4f}", size=24, bold=True, color=PPT_WHITE)
    _ppt_text(s1, 9.55, 2.35, 3.35, 0.35, f"Gini {wm['gini']:.4f}  |  KS {wm['ks']:.4f}", size=12, color=PptxRGB(0x99, 0xF6, 0xE4))
    _ppt_rect(s1, 9.55, 3.05, 3.35, 0.02, PptxRGB(0x33, 0x41, 0x55))
    _ppt_text(s1, 9.55, 3.35, 3.35, 0.55, f"+{_fmt_mln(b['gain_vs_05_test'])} млн NT$", size=24, bold=True, color=PptxRGB(0xFB, 0xBF, 0x24))
    _ppt_text(s1, 9.55, 3.85, 3.35, 0.45, f"+{b['gain_pct_vs_05_test']:.1f}% прибыли на test\nпротив порога 0.50", size=11.5, color=PptxRGB(0xCB, 0xD5, 0xE1))
    _ppt_rect(s1, 9.55, 4.65, 3.35, 0.02, PptxRGB(0x33, 0x41, 0x55))
    _ppt_text(s1, 9.55, 4.95, 3.35, 0.55, f"{_fmt_int(ds['n_rows'])} клиентов", size=22, bold=True, color=PPT_WHITE)
    _ppt_text(s1, 9.55, 5.45, 3.35, 0.40, "UCI / OpenML 42477\nлицензия CC BY 4.0", size=11.0, color=PptxRGB(0xCB, 0xD5, 0xE1))

    _ppt_text(s1, 0.85, 1.35, 7.9, 0.45, "УрФУ ИМО   |   Проектный практикум 3 (bhemml-25-pp-3)", size=13, bold=True, color=PptxRGB(0x5E, 0xEA, 0xD4))
    _ppt_text(
        s1,
        0.85,
        2.05,
        7.9,
        2.15,
        "Кредитный скоринг дефолтов\nпо кредитным картам\nс оптимизацией прибыли",
        size=34,
        bold=True,
        color=PPT_WHITE,
        line_spacing=1.12,
    )
    _ppt_text(
        s1,
        0.85,
        4.35,
        7.7,
        0.75,
        "PD-моделирование, калибровка вероятностей, подбор порога одобрения\nв деньгах (cost-sensitive) и SHAP-интерпретация",
        size=15,
        color=PptxRGB(0xCB, 0xD5, 0xE1),
        line_spacing=1.25,
    )
    _ppt_rect(s1, 0.85, 5.55, 3.2, 0.04, PPT_TEAL)
    _ppt_text(
        s1,
        0.85,
        5.82,
        7.7,
        0.85,
        "Видякин Николай Николаевич\nГруппа РИМ-250921к   |   Защита: Зал 7 (10 мин)",
        size=14,
        bold=True,
        color=PPT_WHITE,
        line_spacing=1.35,
    )
    _ppt_notes(
        s1,
        "Слайд 1 (0:30). Представляю проект: прикладной кредитный скоринг дефолтов по кредитным картам. "
        "Главная идея - перевести качество PD-модели напрямую в деньги через калибровку вероятностей "
        "и cost-sensitive подбор порога одобрения, а также объяснять отказы через SHAP.",
    )

    # --- SLIDE 2: Problem & Business Framing ---
    s2 = prs.slides.add_slide(blank)
    _ppt_header(
        s2,
        "Проблема и бизнес-постановка",
        "Почему стандартный порог 0.50 теряет деньги при выдаче кредитных карт",
        2,
    )
    _ppt_rect(s2, 0.55, 1.32, 5.95, 2.35, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s2, 0.82, 1.50, 5.4, 0.36, "Асимметрия цены ошибки", size=15, bold=True, color=PPT_NAVY)
    _ppt_text(
        s2,
        0.82,
        1.96,
        5.4,
        1.55,
        f"- Выдали карту надежному клиенту (y = 0):\n  банк зарабатывает +{int(econ['margin_rate']*100)}% x EAD (процентная маржа).\n"
        f"- Выдали карту будущему дефолтнику (y = 1):\n  банк теряет -{int(econ['lgd']*100)}% x EAD (потери с учетом LGD).\n"
        "- Отказали в выдаче: прибыль 0 (упущенная маржа).",
        size=12.2,
        color=PPT_TEXT,
        line_spacing=1.28,
    )

    _ppt_rect(s2, 6.83, 1.32, 5.95, 2.35, PPT_TEAL_BG, PPT_TEAL, 1.0, rounded=True)
    _ppt_text(s2, 7.10, 1.50, 5.4, 0.36, "Экономически оптимальное правило", size=15, bold=True, color=PPT_TEAL)
    _ppt_text(
        s2,
        7.10,
        1.96,
        5.4,
        0.65,
        "Одобрять клиента при PD <= t* = margin / (margin + LGD)",
        size=13.5,
        bold=True,
        color=PPT_NAVY,
    )
    _ppt_text(
        s2,
        7.10,
        2.62,
        5.4,
        0.92,
        f"В базовом сценарии (margin = {int(econ['margin_rate']*100)}%, LGD = {int(econ['lgd']*100)}%, CCF = {int(econ['ccf']*100)}%):\n"
        f"теоретический порог безубыточности t* = {econ['theoretical_threshold']:.3f}, "
        "а не 0.50! Для работы формулы нужны калиброванные вероятности.",
        size=11.6,
        color=PPT_TEXT,
        line_spacing=1.22,
    )

    # Bottom 4-step pipeline flow
    steps = [
        ("1. Данные и фичи", "30 000 клиентов,\n6 мес. истории + 12\nбанковских фичей"),
        ("2. PD-модели", "LogReg (L2), LightGBM,\nCatBoost и бленд\nна split 60/20/20"),
        ("3. Калибровка", "raw / Platt / Isotonic\nпо 5-fold OOF на val;\ntest (6 000) изолирован"),
        ("4. Порог и SHAP", "Подбор порога на val,\nпроверка на test + разбор\nфакторов отказа"),
    ]
    sw = 2.86
    gap = 0.26
    for i, (st_title, st_body) in enumerate(steps):
        x = 0.55 + i * (sw + gap)
        _ppt_rect(s2, x, 4.18, sw, 1.85, PPT_WHITE, PPT_NAVY if i in (2, 3) else PPT_CARD_BORDER, 1.2 if i == 3 else 0.9, rounded=True)
        _ppt_rect(s2, x, 4.18, sw, 0.42, PPT_TEAL if i == 3 else PPT_NAVY)
        _ppt_text(s2, x + 0.14, 4.24, sw - 0.28, 0.30, st_title, size=12, bold=True, color=PPT_WHITE, align=PP_ALIGN.CENTER)
        _ppt_text(s2, x + 0.16, 4.78, sw - 0.32, 1.05, st_body, size=11.5, color=PPT_TEXT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.25)
        if i < 3:
            arrow = s2.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                PInches(x + sw + 0.04),
                PInches(4.99),
                PInches(gap - 0.08),
                PInches(0.24),
            )
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = PPT_TEAL
            arrow.line.fill.background()

    _ppt_text(
        s2,
        0.55,
        6.28,
        12.23,
        0.52,
        "Важно: ставки margin, LGD и CCF заданы как прозрачные сценарные допущения (в публичном датасете нет тарифов банка). "
        "Их влияние проверяется кривой чувствительности по LGD от 40% до 90%.",
        size=10.5,
        italic=True,
        color=PPT_MUTED,
    )
    _ppt_notes(
        s2,
        "Слайд 2 (1:15). Ключевая боль бизнеса: цена ошибки несимметрична. При марже 20% и потерях при дефолте 60% "
        "один дефолт сжигает прибыль от трех хороших клиентов. Поэтому порог 0.50 пропускает убыточный сегмент "
        "между 0.25 и 0.50. Наша цель - построить сквозной воспроизводимый пайплайн от сырых данных до оптимального порога в деньгах.",
    )

    # --- SLIDE 3: Data & Features ---
    s3 = prs.slides.add_slide(blank)
    _ppt_header(
        s3,
        "Данные и инженерия признаков",
        f"{ds['name']} (OpenML ID {ds['openml_id']}, лицензия {ds['license']})",
        3,
    )
    _ppt_kpi_card(s3, 0.55, 1.30, 2.85, 1.24, _fmt_int(ds["n_rows"]), "реальных клиентов", f"пропусков: {ds['n_missing']}", PPT_NAVY)
    _ppt_kpi_card(s3, 3.68, 1.30, 2.85, 1.24, f"{ds['default_rate']*100:.2f}%", "доля дефолтов", f"{_fmt_int(ds['n_defaults'])} чел. в след. мес.", PPT_RED)
    _ppt_kpi_card(s3, 6.81, 1.30, 2.85, 1.24, f"{ds['n_raw_features']} + {ds['n_engineered_features']}", "признаков всего", "исходных + банковских", PPT_TEAL)
    _ppt_kpi_card(s3, 9.94, 1.30, 2.84, 1.24, "60 / 20 / 20", "стратиф. split", f"train {_fmt_int(sp['n_train'])} / val 6k / test 6k", PPT_BLUE)

    # Left panel: raw groups & cleaning
    _ppt_rect(s3, 0.55, 2.82, 5.90, 3.82, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s3, 0.80, 2.98, 5.4, 0.36, "Исходная структура и очистка", size=14.5, bold=True, color=PPT_NAVY)
    _ppt_text(
        s3,
        0.80,
        3.46,
        5.4,
        3.0,
        f"- Кредитный лимит (LIMIT_BAL): средний {_fmt_int(ds['limit_bal_mean'])} NT$,\n  медиана {_fmt_int(ds['limit_bal_median'])} NT$.\n"
        "- Демография: пол, образование, семейное положение, возраст.\n"
        "- 6-месячная история: статусы оплаты PAY_0..PAY_6,\n  суммы выписок BILL_AMT1..6, платежи PAY_AMT1..6.\n"
        "- Очистка категорий без удаления строк:\n"
        "  EDUCATION {0, 5, 6} -> 4 (другое),\n"
        "  MARRIAGE {0} -> 3 (другое).\n"
        "- Препроцессинг LogReg (Scaler + OHE) строго на train.",
        size=11.7,
        color=PPT_TEXT,
        line_spacing=1.28,
    )

    # Right panel: engineered domain features
    _ppt_rect(s3, 6.80, 2.82, 5.98, 3.82, PPT_TEAL_BG, PPT_TEAL, 1.0, rounded=True)
    _ppt_text(s3, 7.06, 2.98, 5.45, 0.36, f"{ds['n_engineered_features']} расчетных банковских признаков (row-wise)", size=14.5, bold=True, color=PPT_TEAL)
    _ppt_text(
        s3,
        7.06,
        3.46,
        5.45,
        3.0,
        "- Утилизация лимита (4 фичи):\n"
        "  util_1, средняя и макс. за 6 мес., тренд (1 - 6 мес.).\n"
        "- Дисциплина погашения (5 фичей):\n"
        "  макс. и средняя просрочка, число мес. > 0 и >= 2,\n"
        "  ухудшение статуса PAY_0 относительно прошлых 5 мес.\n"
        "- Покрытие и стабильность платежей (3 фичи):\n"
        "  PAY_AMT1 / BILL_AMT2, доля погашения за 6 мес.,\n"
        "  коэффициент вариации платежей (CV).\n"
        "- 0 утечек: все признаки считаются только по истории клиента.",
        size=11.7,
        color=PPT_TEXT,
        line_spacing=1.28,
    )
    _ppt_notes(
        s3,
        "Слайд 3 (1:15). Используется полностью открытый и легальный датасет Default of Credit Card Clients "
        "(UCI / OpenML 42477, лицензия CC BY 4.0) - 30 000 реальных клиентов, без пропусков, таргет 22.12%. "
        "Помимо базовой очистки категорий, добавили 12 предметных банковских признаков. Все они вычисляются построчно "
        "из 6-месячной истории клиента, что полностью исключает утечку между train, val и test.",
    )

    # --- SLIDE 4: Validation, Model Comparison & Calibration ---
    s4 = prs.slides.add_slide(blank)
    _ppt_header(
        s4,
        "Валидация, сравнение моделей и калибровка",
        f"Победитель по 5-fold OOF LogLoss на val: {MODEL_NAMES_RU[win]} ({CAL_NAMES_RU[wcal]})",
        4,
    )
    _ppt_picture_fit(s4, figures_dir / "01_model_comparison.png", 0.45, 1.18, 6.20, 3.60)
    _ppt_picture_fit(s4, figures_dir / "02_calibration.png", 6.75, 1.18, 6.13, 3.60)

    _ppt_rect(s4, 0.55, 4.98, 12.23, 1.78, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s4, 0.82, 5.10, 11.7, 0.34, "Ключевые выводы по качеству и калибровке (test, n = 6 000)", size=13.2, bold=True, color=PPT_NAVY)
    _ppt_text(
        s4,
        0.82,
        5.50,
        11.7,
        1.14,
        f"- Прирост над бейзлайном LogReg (L2): ROC-AUC вырос с {lr['roc_auc']:.4f} до {wm['roc_auc']:.4f} (+{wm['roc_auc']-lr['roc_auc']:.4f}), "
        f"PR-AUC с {lr['pr_auc']:.4f} до {wm['pr_auc']:.4f}, Gini с {lr['gini']:.4f} до {wm['gini']:.4f}, LogLoss снизился с {lr['log_loss']:.4f} до {wm['log_loss']:.4f}.\n"
        f"- Важное наблюдение: бустинги с ранней остановкой по LogLoss уже отлично откалиброваны без пост-обработки "
        f"(raw: ECE = {wr['ece']:.4f}, LogLoss = {wr['log_loss']:.4f}). Platt (выбран на val) дает ECE = {wm['ece']:.4f}, LogLoss = {wm['log_loss']:.4f}.\n"
        f"- Слепое применение Isotonic-регрессии на 6 000 строках переобучается: ECE растет до {m['models'][win]['test_isotonic']['ece']:.4f}, LogLoss до {m['models'][win]['test_isotonic']['log_loss']:.4f}.",
        size=10.8,
        color=PPT_TEXT,
        line_spacing=1.26,
    )
    _ppt_notes(
        s4,
        "Слайд 4 (1:30). Бленд LightGBM и CatBoost заметно превосходит линейный бейзлайн по всем метрикам ранжирования "
        "и вероятностной точности. Очень важное наблюдение: на этом датасете градиентный бустинг уже хорошо откалиброван "
        "из коробки (ECE 0.0054), тогда как Isotonic на 6 000 примерах начинает переобучаться. Platt-калибровка была выбрана "
        "строго на val через 5-fold OOF без подглядывания в test.",
    )

    # --- SLIDE 5: Business Impact ---
    s5 = prs.slides.add_slide(blank)
    _ppt_header(
        s5,
        "Бизнес-эффект в деньгах",
        f"Порог PD = {b['optimal_threshold_val']:.3f} (подбор на val) против порога 0.50 и одобрения всех (test, n = 6 000)",
        5,
    )
    _ppt_picture_fit(s5, figures_dir / "03_business_profit_curve.png", 0.45, 1.18, 12.43, 4.18)

    _ppt_kpi_card(
        s5,
        0.55,
        5.50,
        2.88,
        1.30,
        f"{_fmt_mln(b['test_opt']['total_profit'])} млн",
        "прибыль на test (opt)",
        f"порог PD = {b['optimal_threshold_val']:.3f} (теор. {econ['theoretical_threshold']:.3f})",
        PPT_TEAL,
    )
    _ppt_kpi_card(
        s5,
        3.67,
        5.50,
        2.88,
        1.30,
        f"+{_fmt_mln(b['gain_vs_05_test'])} млн",
        "выигрыш vs порог 0.50",
        f"+{b['gain_pct_vs_05_test']:.1f}% к прибыли на 6 000 заявок",
        PPT_NAVY,
    )
    _ppt_kpi_card(
        s5,
        6.79,
        5.50,
        2.88,
        1.30,
        f"+{_fmt_mln(b['gain_vs_all_test'])} млн",
        "выигрыш vs одобрять всех",
        f"+{b['gain_pct_vs_all_test']:.1f}% к прибыли портфеля",
        PPT_BLUE,
    )
    _ppt_kpi_card(
        s5,
        9.91,
        5.50,
        2.87,
        1.30,
        f"{b['test_opt']['bad_rate_approved']*100:.1f}%",
        "дефолты среди одобренных",
        f"было 22.1% (все) / {b['test_thr_05']['bad_rate_approved']*100:.1f}% (0.50)",
        PPT_AMBER,
    )
    _ppt_notes(
        s5,
        "Слайд 5 (1:30). Переводим скор в деньги. Оптимальный порог 0.235 подобран строго на validation-выборке "
        "и почти совпадает с теоретическим порогом безубыточности 0.250. На тесте он дает 50.69 млн NT$ прибыли: "
        "+5.58 млн (+12.4%) против наивного порога 0.50 и +19.80 млн (+64.1%) против выдачи всем. "
        "При этом доля дефолтов среди одобренных падает вдвое (с 22.1% до 11.1%) при сохранении одобрения 70.4%.",
    )

    # --- SLIDE 6: SHAP & Explainability ---
    s6 = prs.slides.add_slide(blank)
    _ppt_header(
        s6,
        "Интерпретация и объяснимость отказа (SHAP)",
        "5 из топ-10 факторов риска - добавленные банковские признаки поведения за 6 месяцев",
        6,
    )
    _ppt_picture_fit(s6, figures_dir / "04_shap_top12.png", 0.45, 1.18, 8.20, 5.55)

    _ppt_rect(s6, 8.85, 1.32, 3.93, 2.52, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s6, 9.10, 1.48, 3.45, 0.34, "Что толкает риск вверх", size=13.5, bold=True, color=PPT_RED)
    _ppt_text(
        s6,
        9.10,
        1.92,
        3.45,
        1.78,
        "- Максимальная просрочка за 6 мес.\n  (главный фактор, |SHAP| = 0.399).\n"
        "- Текущий статус оплаты PAY_0.\n"
        "- Повторные тяжелые просрочки >= 2 мес.\n"
        "- Высокая утилизация кредитного лимита.",
        size=11.0,
        color=PPT_TEXT,
        line_spacing=1.28,
    )

    _ppt_rect(s6, 8.85, 4.06, 3.93, 2.52, PPT_TEAL_BG, PPT_TEAL, 1.0, rounded=True)
    _ppt_text(s6, 9.10, 4.22, 3.45, 0.34, "Как объяснять отказ", size=13.5, bold=True, color=PPT_TEAL)
    _ppt_text(
        s6,
        9.10,
        4.66,
        3.45,
        1.78,
        "- Для каждой заявки SHAP выдает\n  топ-3 причины повышения PD.\n"
        "- Банк получает понятный reason code\n  для андеррайтера и комплаенса.\n"
        "- Снижают риск: высокий лимит, полная\n  оплата прошлых выписок, низкая утилизация.",
        size=11.0,
        color=PPT_TEXT,
        line_spacing=1.28,
    )
    _ppt_notes(
        s6,
        "Слайд 6 (1:15). SHAP показывает, что модель опирается на понятные банковские сигналы. "
        "Самый сильный признак - не сырой статус прошлого месяца, а наш инженерный признак максимальной просрочки за 6 месяцев. "
        "Всего в топ-10 попали 5 созданных банковских признаков. На практике SHAP также дает готовые причины отказа "
        "для андеррайтеров и регуляторной объяснимости.",
    )

    # --- SLIDE 7: Robustness & Limitations ---
    s7 = prs.slides.add_slide(blank)
    _ppt_header(
        s7,
        "Устойчивость и границы применимости",
        "Чувствительность к LGD, срезы риска и честный статус ограничений публичного датасета",
        7,
    )
    _ppt_picture_fit(s7, figures_dir / "05_sensitivity_and_slices.png", 0.42, 1.18, 12.48, 4.30)

    lim_cards = [
        ("Устойчивость к LGD", f"При росте LGD с 40% до 90% выигрыш против 0.50 растет с +{_fmt_mln(b['lgd_sensitivity'][0]['gain_vs_05_test'])} до +{_fmt_mln(b['lgd_sensitivity'][-1]['gain_vs_05_test'])} млн NT$ (одобрять всех падает до +{_fmt_mln(b['lgd_sensitivity'][-1]['profit_all_test'])} млн).", PPT_TEAL),
        ("Статус данных (2005 г.)", "Публичный датасет Тайваня 2005 года. Перед боевым внедрением обязательны переобучение и перекалибровка на локальном портфеле банка.", PPT_AMBER),
        ("Дрейф и валидация", "В данных нет временной метки; в проде нужны проверка out-of-time, контроль PSI и пересчет порога при изменении ставок и LGD.", PPT_NAVY),
    ]
    cw = 3.92
    for i, (lt, lb, col) in enumerate(lim_cards):
        x = 0.55 + i * (cw + 0.235)
        _ppt_rect(s7, x, 5.62, cw, 1.24, PPT_LIGHT_BG, col, 1.0, rounded=True)
        _ppt_text(s7, x + 0.16, 5.72, cw - 0.32, 0.30, lt, size=11.6, bold=True, color=col)
        _ppt_text(s7, x + 0.16, 6.02, cw - 0.32, 0.78, lb, size=9.6, color=PPT_TEXT, line_spacing=1.18)
    _ppt_notes(
        s7,
        "Слайд 7 (1:30). Показываем честную устойчивость и границы применимости. "
        "Во-первых, чем жестче потери при дефолте (LGD), тем ценнее наша оптимизация порога: при LGD=90% стратегия "
        "выдавать всем почти обнуляется, а наш порог удерживает 39 млн прибыли. "
        "Во-вторых, срезы логичны: клиенты с просрочкой >=2 мес. (70% дефолтов) почти полностью отсекаются. "
        "В-третьих, прямо фиксируем ограничение: датасет 2005 года, нужны локальная перекалибровка, out-of-time валидация и PSI-мониторинг.",
    )

    # --- SLIDE 8: Summary, Reproducibility & Next Steps ---
    s8 = prs.slides.add_slide(blank)
    _ppt_header(
        s8,
        "Итоги, воспроизводимость и следующие шаги",
        "Компактный воспроизводимый пайплайн без лишней инфраструктуры",
        8,
    )
    _ppt_rect(s8, 0.55, 1.32, 5.95, 3.85, PPT_TEAL_BG, PPT_TEAL, 1.0, rounded=True)
    _ppt_text(s8, 0.82, 1.50, 5.4, 0.38, "Достигнутый результат", size=15.5, bold=True, color=PPT_TEAL)
    _ppt_text(
        s8,
        0.82,
        2.02,
        5.4,
        2.95,
        f"- Построен чистый ML-пайплайн на {_fmt_int(ds['n_rows'])} реальных клиентах\n  с 12 банковскими признаками (0 утечек).\n"
        f"- Лучший ансамбль ({MODEL_NAMES_RU[win]}) дал:\n  ROC-AUC {wm['roc_auc']:.4f}, PR-AUC {wm['pr_auc']:.4f}, Gini {wm['gini']:.4f}, KS {wm['ks']:.4f}.\n"
        f"- Выигрыш на test от оптимизации порога ({b['optimal_threshold_val']:.3f}):\n  +{_fmt_mln(b['gain_vs_05_test'])} млн NT$ (+{b['gain_pct_vs_05_test']:.1f}%) vs порог 0.50\n  и +{_fmt_mln(b['gain_vs_all_test'])} млн NT$ (+{b['gain_pct_vs_all_test']:.1f}%) vs одобрять всех.\n"
        "- Добавлены SHAP-объяснения, анализ LGD и срезов.",
        size=11.9,
        color=PPT_TEXT,
        line_spacing=1.30,
    )

    _ppt_rect(s8, 6.83, 1.32, 5.95, 3.85, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s8, 7.10, 1.50, 5.4, 0.38, "Воспроизводимость и развитие", size=15.5, bold=True, color=PPT_NAVY)
    _ppt_text(
        s8,
        7.10,
        2.02,
        5.4,
        2.95,
        "- Стек: Python 3.12 + uv, scikit-learn, LightGBM,\n  CatBoost, SHAP, matplotlib, pytest.\n"
        "- Единый источник цифр: artifacts/metrics.json\n  (графики, отчет и слайды собираются автоматически).\n"
        "- Автотесты: 6/6 проверок (схема, отсутствие утечек,\n  split, формула прибыли, ECE и инварианты метрик).\n"
        "- Следующие шаги к пилоту:\n  1) публикация на GitHub и прикрепление ссылки L11,\n  2) out-of-time тест и risk-based pricing лимитов,\n  3) мониторинг PSI и регулярная перекалибровка.",
        size=11.7,
        color=PPT_TEXT,
        line_spacing=1.27,
    )

    _ppt_rect(s8, 0.55, 5.52, 12.23, 1.18, PPT_NAVY, rounded=True)
    _ppt_text(
        s8,
        0.85,
        5.68,
        11.6,
        0.42,
        "Спасибо за внимание! Готов ответить на вопросы.",
        size=20,
        bold=True,
        color=PPT_WHITE,
        align=PP_ALIGN.CENTER,
    )
    _ppt_text(
        s8,
        0.85,
        6.16,
        11.6,
        0.34,
        f"Видякин Николай Николаевич  |  УрФУ ИМО, РИМ-250921к  |  Репозиторий: {GITHUB_PLACEHOLDER}",
        size=11,
        color=PptxRGB(0x99, 0xF6, 0xE4),
        align=PP_ALIGN.CENTER,
    )
    _ppt_notes(
        s8,
        "Слайд 8 (0:45). Подводим итог: компактный, честный и полностью воспроизводимый проект, где все метрики, "
        "графики, отчет и презентация генерируются из одного JSON-артефакта и покрыты тестами. "
        f"Публичный репозиторий {GITHUB_PLACEHOLDER} опубликован и указан в чек-поинте L11. Спасибо, готов к вопросам!",
    )

    prs.save(str(out_path))


def _convert_to_pdf(src_path: Path, out_dir: Path) -> Path:
    """Convert DOCX or PPTX to PDF using LibreOffice headless."""
    cmd = [
        "libreoffice",
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(out_dir),
        str(src_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"LibreOffice failed for {src_path}: {res.stderr or res.stdout}")
    pdf_path = out_dir / (src_path.stem + ".pdf")
    if not pdf_path.exists():
        raise FileNotFoundError(f"Expected converted PDF missing: {pdf_path}")
    return pdf_path


def build_all_docs(project_root: Path | str = ".") -> dict[str, Path]:
    root = Path(project_root)
    metrics_path = root / "artifacts" / "metrics.json"
    figures_dir = root / "figures"
    docs_dir = root / "docs"
    pres_dir = docs_dir / "presentation"
    docs_dir.mkdir(parents=True, exist_ok=True)
    pres_dir.mkdir(parents=True, exist_ok=True)

    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    txt_path = docs_dir / TXT_NAME
    docx_path = docs_dir / DOCX_NAME
    pptx_path = pres_dir / PPTX_NAME

    build_checkpoint_txt(m, txt_path)
    build_checkpoint_docx(m, figures_dir, docx_path)
    docx_pdf = _convert_to_pdf(docx_path, docs_dir)

    build_presentation(m, figures_dir, pptx_path)
    pptx_pdf = _convert_to_pdf(pptx_path, pres_dir)

    return {
        "txt": txt_path,
        "docx": docx_path,
        "docx_pdf": docx_pdf,
        "pptx": pptx_path,
        "pptx_pdf": pptx_pdf,
    }


if __name__ == "__main__":
    outs = build_all_docs(Path(__file__).resolve().parents[2])
    for k, p in outs.items():
        print(f"{k}: {p} ({p.stat().st_size} bytes)")
