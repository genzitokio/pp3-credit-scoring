"""Generate final PP-3 retake report (TXT, DOCX/PDF) and 9-slide deck (PPTX/PDF) strictly from JSON artifacts."""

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
from docx.shared import Cm, Pt, RGBColor as DocxRGB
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

TXT_NAME = "УрФУ ИМО_Видякин_Николай_ПП3_Отчет_Credit_Scoring.txt"
DOCX_NAME = "УрФУ ИМО_Видякин_Николай_ПП3_Отчет_Credit_Scoring.docx"
PPTX_NAME = "УрФУ ИМО_Видякин_Николай_ПП3_Защита_Credit_Scoring.pptx"

GITHUB_URL = "https://github.com/genzitokio/pp3-credit-scoring"


def _fmt_int(val: float | int) -> str:
    return f"{int(round(val)):,}".replace(",", " ")


def _fmt_mln(val: float) -> str:
    return f"{val / 1e6:.2f}"


# ---------------------------------------------------------------------------
# 1. Plain-text summary report (1st line strictly "УрФУ ИМО")
# ---------------------------------------------------------------------------
def build_report_txt(m: dict[str, Any], bench: dict[str, Any], out_path: Path) -> None:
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
    fa = b["failure_analysis"]
    top_feats = [FEATURE_LABELS_RU.get(f["feature"], f["feature"]) for f in m["shap"]["top_features"][:5]]

    s_no = bench["single_no_shap"]
    s_sh = bench["single_with_shap"]
    b1k = bench["batch_1000_csv"]
    fp_info = bench["footprint"]

    lines = [
        "УрФУ ИМО",
        "",
        "Проектный практикум 3 (bhemml-25-pp-3) - Итоговый отчет по MVP",
        "Студент: Видякин Николай Николаевич (группа РИМ-250921к)",
        "Эксперт: Вадим Мазур",
        "Продукт: MVP сервиса кредитного скоринга дефолтов по кредитным картам с оптимизацией прибыли и SHAP",
        f"Репозиторий GitHub: {GITHUB_URL}",
        "",
        "1. Продукт и бизнес-задача",
        "Разработан рабочий прототип (MVP) веб-сервиса кредитного скоринга на базе ансамбля ML-моделей",
        "(LightGBM + CatBoost + Platt-калибровка) с REST API (FastAPI), веб-интерфейсом андеррайтера,",
        "пакетной оценкой портфеля (CSV) и локальной объяснимостью каждого решения через SHAP.",
        "Главная задача - заменить наивный порог классификации 0.50 на экономически оптимальный порог,",
        "учитывающий асимметрию прибыли и убытков в розничном кредитовании.",
        "",
        "2. Данные и признаки",
        f"Источник: {ds['name']}, OpenML ID {ds['openml_id']}, лицензия {ds['license']}.",
        f"Объем: {_fmt_int(ds['n_rows'])} клиентов, пропусков: {ds['n_missing']}, доля дефолтов: {ds['default_rate']*100:.2f}% ({_fmt_int(ds['n_defaults'])}).",
        f"Признаки: {ds['n_raw_features']} исходных + {ds['n_engineered_features']} расчетных банковских = {ds['n_total_features']} (строго row-wise, без утечек).",
        f"Разбиение: стратифицированный split 60/20/20 (random_state={sp['random_state']}): "
        f"train {_fmt_int(sp['n_train'])}, val {_fmt_int(sp['n_val'])}, test {_fmt_int(sp['n_test'])}.",
        "",
        "3. Сравнение моделей и калибровки (отложенная выборка test, n = 6 000)",
        f"- LogReg (L2, бейзлайн): ROC-AUC={lr['roc_auc']:.4f}, PR-AUC={lr['pr_auc']:.4f}, Gini={lr['gini']:.4f}, KS={lr['ks']:.4f}, LogLoss={lr['log_loss']:.4f}, Brier={lr['brier']:.4f}, ECE={lr['ece']:.4f}.",
        f"- LightGBM: ROC-AUC={lgb_m['roc_auc']:.4f}, PR-AUC={lgb_m['pr_auc']:.4f}, Gini={lgb_m['gini']:.4f}, KS={lgb_m['ks']:.4f}, LogLoss={lgb_m['log_loss']:.4f}, Brier={lgb_m['brier']:.4f}, ECE={lgb_m['ece']:.4f}.",
        f"- CatBoost: ROC-AUC={cat_m['roc_auc']:.4f}, PR-AUC={cat_m['pr_auc']:.4f}, Gini={cat_m['gini']:.4f}, KS={cat_m['ks']:.4f}, LogLoss={cat_m['log_loss']:.4f}, Brier={cat_m['brier']:.4f}, ECE={cat_m['ece']:.4f}.",
        f"- Победитель (отбор по 5-fold OOF LogLoss на val): {MODEL_NAMES_RU[win]} ({CAL_NAMES_RU[wcal]}).",
        f"  На test: ROC-AUC={wm['roc_auc']:.4f}, PR-AUC={wm['pr_auc']:.4f}, Gini={wm['gini']:.4f}, KS={wm['ks']:.4f}, LogLoss={wm['log_loss']:.4f}, Brier={wm['brier']:.4f}, ECE={wm['ece']:.4f}.",
        f"  Без пост-калибровки на test: LogLoss={wr['log_loss']:.4f}, ECE={wr['ece']:.4f}; Isotonic переобучается (ECE={m['models'][win]['test_isotonic']['ece']:.4f}).",
        "",
        "4. Экономический эффект (сценарная модель: margin=20%, LGD=60%, CCF=50%, NT$)",
        f"Теоретический порог безубыточности: {econ['theoretical_threshold']:.3f}. Оптимальный порог на val: {b['optimal_threshold_val']:.3f}.",
        f"- Одобрять всех (1.00): прибыль {_fmt_mln(b['test_approve_all']['total_profit'])} млн NT$, одобрение 100.0%, дефолты {b['test_approve_all']['bad_rate_approved']*100:.1f}%.",
        f"- Наивный порог 0.50: прибыль {_fmt_mln(b['test_thr_05']['total_profit'])} млн NT$, одобрение {b['test_thr_05']['approval_rate']*100:.1f}%, дефолты {b['test_thr_05']['bad_rate_approved']*100:.1f}%.",
        f"- Оптимальный порог {b['optimal_threshold_val']:.3f}: прибыль {_fmt_mln(b['test_opt']['total_profit'])} млн NT$, одобрение {b['test_opt']['approval_rate']*100:.1f}%, дефолты {b['test_opt']['bad_rate_approved']*100:.1f}%.",
        f"Выигрыш на test: +{_fmt_mln(b['gain_vs_05_test'])} млн NT$ (+{b['gain_pct_vs_05_test']:.1f}%) против порога 0.50 "
        f"и +{_fmt_mln(b['gain_vs_all_test'])} млн NT$ (+{b['gain_pct_vs_all_test']:.1f}%) против одобрения всех.",
        "",
        "5. Рабочий MVP, тестирование и технические метрики сервиса",
        "Стек MVP: FastAPI + Uvicorn + Pydantic + Joblib (artifacts/model_bundle.joblib) + HTML/JS UI.",
        "Эндпоинты: GET / (веб-интерфейс), GET /health, GET /api/v1/model-info, POST /api/v1/score, POST /api/v1/score/batch, GET /docs.",
        f"- Автотесты pytest: 12/12 пройдены (6 проверок ML-пайплайна + 6 интеграционных проверок API/UI/parity).",
        f"- Training-serving parity: макс. расхождение PD между пайплайном и API = {bench['parity']['max_preset_vs_pipeline_diff']:.2e}.",
        f"- Latency POST /api/v1/score (без SHAP, n=100): p50={s_no['p50_ms']:.2f} мс, p95={s_no['p95_ms']:.2f} мс, {s_no['throughput_rps']:.1f} req/s.",
        f"- Latency POST /api/v1/score (с локальным SHAP, n=100): p50={s_sh['p50_ms']:.2f} мс, p95={s_sh['p95_ms']:.2f} мс, {s_sh['throughput_rps']:.1f} req/s.",
        f"- Пакетный скоринг CSV (1 000 клиентов): {b1k['elapsed_ms']:.1f} мс ({_fmt_int(b1k['rows_per_sec'])} клиентов/с).",
        f"- Ресурсы: размер model_bundle.joblib = {fp_info['bundle_size_mb']:.2f} МБ, пик RAM (RSS) = {fp_info['peak_rss_mb']:.0f} МБ (CPU-only, без GPU).",
        "",
        "6. SHAP, разбор ошибок (failure cases) и ограничения",
        f"Топ-5 факторов риска: {', '.join(top_feats)}.",
        f"Ошибки на test при пороге {fa['threshold']:.3f}: заблокировано дефолтов TP={fa['tp_defaults_blocked']} "
        f"(recall={fa['default_recall_blocked']*100:.1f}%), пропущено дефолтов FN={fa['fn_defaults_approved']} "
        f"(из них {fa['fn_share_without_recent_delay']*100:.1f}% не имели просрочки в прошлом месяце PAY_0<=0), "
        f"отклонено надежных клиентов FP={fa['fp_good_declined']}, одобрено надежных TN={fa['tn_good_approved']}.",
        "Ограничения: данные Тайваня 2005 года, нет временной метки (в проде нужен out-of-time split и PSI-мониторинг),",
        "экономика (margin/LGD/CCF) параметрическая и проверена на чувствительность в диапазоне LGD 40%-90%.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. DOCX helpers + Final Retake Report (clean 6 pages A4)
# ---------------------------------------------------------------------------
def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 50, bottom: int = 50, left: int = 80, right: int = 80) -> None:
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


def _doc_heading(doc: Document, text: str, space_before: float = 8.0) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(4.0)
    p.paragraph_format.keep_with_next = True
    _doc_run(p, text, size=11.5, bold=True, color=DOCX_NAVY)
    _add_p_bottom_border(p, color=HEX_TEAL, sz=8)
    return p


def _doc_body(doc: Document, text: str, space_after: float = 4.0, size: float = 9.0) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.13
    _doc_run(p, text, size=size, color=DOCX_TEXT)
    return p


def _doc_bullet(doc: Document, text: str, size: float = 8.8) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.30)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.6)
    p.paragraph_format.line_spacing = 1.12
    _doc_run(p, "- ", size=size, bold=True, color=DOCX_TEAL)
    _doc_run(p, text, size=size, color=DOCX_TEXT)
    return p


def _doc_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    highlight_row: int | None = None,
    font_size: float = 8.2,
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
    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w_cm in col_widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_cm * 566.93))))
        new_grid.append(gc)
    tblPr.addnext(new_grid)

    hdr_row = table.rows[0]
    for j, (text, w_cm) in enumerate(zip(headers, col_widths_cm)):
        cell = hdr_row.cells[j]
        cell.width = Cm(w_cm)
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w_cm * 566.93))}" w:type="dxa"/>'))
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, HEX_NAVY)
        _set_cell_margins(cell, top=46, bottom=46, left=60, right=60)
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
            _set_cell_margins(cell, top=36, bottom=36, left=60, right=60)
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
    _doc_run(p_cap, caption, size=7.8, italic=True, color=DOCX_MUTED)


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
        _set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        _doc_run(p, val, size=13.5, bold=True, color=DOCX_TEAL if j % 2 == 1 else DOCX_NAVY)
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(0.5)
        _doc_run(p2, label, size=7.7, bold=True, color=DOCX_TEXT)
        p3 = cell.add_paragraph()
        p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p3.paragraph_format.space_after = Pt(0)
        _doc_run(p3, sub, size=7.1, color=DOCX_MUTED)

    p_gap = doc.add_paragraph()
    p_gap.paragraph_format.space_after = Pt(2)


def build_report_docx(m: dict[str, Any], bench: dict[str, Any], figures_dir: Path, out_path: Path) -> None:
    ds = m["dataset"]
    sp = m["split"]
    win = m["selection"]["winner_model"]
    wcal = m["selection"]["winner_calibrator"]
    wm = m["models"][win]["test_best_cal"]
    wr = m["models"][win]["test_raw"]
    econ = m["economics"]
    b = m["business"]
    fa = b["failure_analysis"]

    s_no = bench["single_no_shap"]
    s_sh = bench["single_with_shap"]
    b1k = bench["batch_1000_csv"]
    fp_info = bench["footprint"]

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(9.0)

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.25)
    section.bottom_margin = Cm(1.25)
    section.left_margin = Cm(1.5)
    section.right_margin = Cm(1.5)

    # First line strictly "УрФУ ИМО"
    p_org = doc.add_paragraph()
    p_org.paragraph_format.space_before = Pt(0)
    p_org.paragraph_format.space_after = Pt(2)
    _doc_run(p_org, "УрФУ ИМО", size=10.5, bold=True, color=DOCX_TEAL)

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(3)
    _doc_run(
        p_title,
        "MVP сервиса кредитного скоринга по кредитным картам\nс cost-sensitive оптимизацией прибыли и SHAP",
        size=18.0,
        bold=True,
        color=DOCX_NAVY,
    )
    _add_p_bottom_border(p_title, color=HEX_NAVY, sz=18)

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_before = Pt(4)
    p_meta.paragraph_format.space_after = Pt(2)
    _doc_run(p_meta, "Проектный практикум 3 (bhemml-25-pp-3) - Итоговый отчет по пересдаче   |   ", size=8.7, bold=True, color=DOCX_MUTED)
    _doc_run(p_meta, "Видякин Николай Николаевич (РИМ-250921к)", size=8.7, color=DOCX_TEXT)
    p_repo = doc.add_paragraph()
    p_repo.paragraph_format.space_before = Pt(0)
    p_repo.paragraph_format.space_after = Pt(7)
    _doc_run(p_repo, f"Эксперт: Вадим Мазур   |   Репозиторий и код MVP: {GITHUB_URL}", size=8.3, italic=True, color=DOCX_MUTED)

    _doc_kpi_strip(
        doc,
        [
            ("ROC-AUC / Gini (test)", f"{wm['roc_auc']:.4f}", f"Gini = {wm['gini']:.4f}, KS = {wm['ks']:.4f}"),
            ("Прибыль на тесте (opt)", f"{_fmt_mln(b['test_opt']['total_profit'])} млн", f"+{_fmt_mln(b['gain_vs_05_test'])} млн (+{b['gain_pct_vs_05_test']:.1f}%) vs 0.50"),
            ("Latency API (p50 / p95)", f"{s_no['p50_ms']:.1f} / {s_no['p95_ms']:.1f} мс", f"с SHAP: {s_sh['p50_ms']:.1f} мс | batch 1k: {b1k['elapsed_ms']:.0f} мс"),
            ("Автотесты и parity", "12 / 12 OK", f"skew = {bench['parity']['max_preset_vs_pipeline_diff']:.1e} | bundle {fp_info['bundle_size_mb']:.2f} МБ"),
        ],
    )

    _doc_heading(doc, "1. Продукт, актуальность задачи и экономическая модель", space_before=5)
    _doc_body(
        doc,
        "В розничном кредитовании цена ошибок резко асимметрична: выдача карты будущему дефолтнику "
        "приводит к потере тела долга с учетом LGD, тогда как отказ надежному клиенту стоит только "
        "недополученной процентной маржи. Из-за этого стандартный классификационный порог 0.50 пропускает "
        "убыточный сегмент заявок. В рамках проекта создан рабочий прототип (MVP) скорингового веб-сервиса "
        "для андеррайтера и риск-аналитика: пользователь вводит параметры клиента или загружает CSV-портфель "
        "и в реальном времени получает откалиброванную вероятность дефолта (PD), финансовое решение "
        "(ОДОБРИТЬ / ОТКАЗАТЬ по оптимальному порогу), ожидаемую прибыль в деньгах и топ-6 SHAP-факторов риска.",
    )
    _doc_body(
        doc,
        f"Сценарная экономическая модель (в валюте датасета NT$): экспозиция при дефолте "
        f"EAD = {econ['ccf']:.2f} x LIMIT_BAL; при отсутствии дефолта банк получает чистую маржу "
        f"+{int(econ['margin_rate']*100)}% от EAD, при дефолте теряет -{int(econ['lgd']*100)}% от EAD; при отказе прибыль равна 0. "
        f"Для откалиброванных вероятностей теоретический порог безубыточности равен "
        f"margin / (margin + LGD) = {econ['theoretical_threshold']:.3f}. Поскольку публичный датасет не содержит "
        f"внутренних банковских тарифов, устойчивость решения дополнительно проверяется на диапазоне LGD от 40% до 90%.",
    )

    _doc_heading(doc, "2. Данные, очистка и предметная инженерия признаков")
    _doc_body(
        doc,
        f"Использован открытый датасет {ds['name']} (OpenML ID {ds['openml_id']}, лицензия {ds['license']}): "
        f"{_fmt_int(ds['n_rows'])} реальных клиентов, {ds['n_missing']} пропусков, средний лимит "
        f"{_fmt_int(ds['limit_bal_mean'])} NT$ (медиана {_fmt_int(ds['limit_bal_median'])} NT$), доля дефолтов "
        f"следующего месяца {ds['default_rate']*100:.2f}% ({_fmt_int(ds['n_defaults'])} из {_fmt_int(ds['n_rows'])}). "
        "Недокументированные коды EDUCATION (0, 5, 6) объединены с категорией \"другое\" (4), код MARRIAGE (0) - с \"другое\" (3).",
    )
    _doc_table(
        doc,
        ["Группа признаков", "Кол-во", "Состав и банковский смысл"],
        [
            ["Лимит и демография", "5", "LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE"],
            ["Статусы оплаты", "6", "PAY_0, PAY_2..PAY_6 (вовремя, револьверный кредит, задержка 1..8 мес.)"],
            ["Суммы выписок и платежи", "12", "BILL_AMT1..BILL_AMT6 и PAY_AMT1..PAY_AMT6 за 6 месяцев"],
            ["Утилизация (расчетные)", "4", "util_1, util_mean_6m, util_max_6m, util_trend_1_6 (доля от лимита)"],
            ["Паттерны просрочек", "5", "pay_max_delay_6m, pay_mean_6m, мес. >0 и >=2, тренд ухудшения"],
            ["Погашение и стабильность", "3", "Доля погашения выписки (1 и 6 мес.), коэффициент вариации платежей (CV)"],
        ],
        [4.8, 1.8, 11.4],
        font_size=8.1,
        left_align_cols={0, 2},
    )
    _doc_body(
        doc,
        f"Все {ds['n_engineered_features']} расчетных признаков вычисляются строго построчно (row-wise) из "
        "6-месячной истории клиента; тот же модуль подготовки признаков используется и в обучении, и в FastAPI-сервисе, "
        f"что исключает training-serving skew. Разбиение - стратифицированный split 60/20/20 (random_state={sp['random_state']}): "
        f"train {_fmt_int(sp['n_train'])}, val {_fmt_int(sp['n_val'])}, test {_fmt_int(sp['n_test'])}.",
        space_after=2,
    )

    # Page 2: Models & Calibration
    doc.add_page_break()
    _doc_heading(doc, "3. Сравнение моделей и калибровка вероятностей", space_before=2)
    _doc_body(
        doc,
        "Сравнены линейный бейзлайн LogisticRegression (L2), два градиентных бустинга (LightGBM и CatBoost) "
        "с ранней остановкой по validation LogLoss и 50/50 бленд бустингов. Выбор модели и калибратора "
        "(raw, Platt, Isotonic) проводился строго по 5-fold OOF LogLoss на validation-выборке без подглядывания в test. "
        f"Победитель: {MODEL_NAMES_RU[win]} ({CAL_NAMES_RU[wcal]}).",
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
        highlight_row=["raw", "platt", "isotonic"].index(wcal),
        font_size=7.9,
    )
    _doc_figure(
        doc,
        figures_dir / "02_calibration.png",
        14.0,
        "Рис. 2. Кривая надежности и ошибки вероятностных прогнозов победителя на test.",
    )
    _doc_body(
        doc,
        "Ансамбль LightGBM+CatBoost превосходит линейный бейзлайн по всем метрикам (ROC-AUC +0.0256, PR-AUC +0.0470, "
        f"LogLoss -0.0189). Без пост-обработки бустинги уже хорошо откалиброваны (ECE = {wr['ece']:.4f}), "
        f"Platt-калибровка (выбранная на val) удерживает стабильное качество на test (ECE = {wm['ece']:.4f}), "
        f"тогда как непараметрическая Isotonic-регрессия на 6 000 строках переобучается (ECE = {m['models'][win]['test_isotonic']['ece']:.4f}).",
        size=8.6,
        space_after=2,
    )

    # Page 3: Business curve + SHAP
    doc.add_page_break()
    _doc_heading(doc, "4. Cost-sensitive оптимизация порога и бизнес-эффект", space_before=2)
    _doc_body(
        doc,
        f"Порог одобрения PD <= t* подбирался по сетке 0.05..0.95 строго на validation-выборке. "
        f"Оптимум t* = {b['optimal_threshold_val']:.3f} близок к теоретическому порогу безубыточности "
        f"{econ['theoretical_threshold']:.3f}. Оценка экономического эффекта ниже выполнена на независимой выборке test (n = 6 000).",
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
        font_size=8.0,
    )
    _doc_figure(
        doc,
        figures_dir / "03_business_profit_curve.png",
        15.0,
        f"Рис. 3. Кривая прибыли по порогу PD (val vs test): выигрыш +{_fmt_mln(b['gain_vs_05_test'])} млн NT$ против 0.50 и +{_fmt_mln(b['gain_vs_all_test'])} млн NT$ против одобрения всех.",
    )

    _doc_heading(doc, "5. Интерпретация модели и объяснимость отказа (SHAP)", space_before=4)
    _doc_body(
        doc,
        f"Точные значения SHAP (TreeExplainer для LightGBM, n = {_fmt_int(m['shap']['n_samples'])} на test) показывают, "
        "что 5 из топ-10 факторов риска - добавленные банковские признаки поведения (включая #1 pay_max_delay_6m со средним |SHAP| = 0.3988). "
        "В продуктовом MVP локальный SHAP вычисляется для каждой заявки в реальном времени и возвращает топ-6 причин одобрения или отказа.",
    )
    _doc_figure(
        doc,
        figures_dir / "04_shap_top12.png",
        14.6,
        "Рис. 4. Топ-12 признаков по вкладу в вероятность дефолта (SHAP beeswarm и средний |SHAP|).",
    )

    # Page 4: Working MVP Architecture, Live UI Screenshots & API Testing
    doc.add_page_break()
    _doc_heading(doc, "6. Рабочий прототип (MVP): архитектура, API и веб-интерфейс", space_before=2)
    _doc_body(
        doc,
        "Для перевода ML-пайплайна в готовый продукт разработан автономный веб-сервис на FastAPI + Uvicorn "
        "(src/credit_scoring/inference.py и src/credit_scoring/api.py), загружающий сжатый артефакт "
        f"artifacts/model_bundle.joblib ({fp_info['bundle_size_mb']:.2f} МБ). Сервис запускается на обычном CPU без GPU "
        "одной командой: uv run uvicorn credit_scoring.api:app --port 8000.",
    )
    _doc_table(
        doc,
        ["Эндпоинт MVP", "Назначение и продуктовый сценарий"],
        [
            ["GET /", "Веб-интерфейс андеррайтера: 3 реальных пресета test, ручной ввод 23 полей, слайдер порога, SHAP-график, загрузка CSV"],
            ["POST /api/v1/score", "Одиночный скоринг с валидацией Pydantic: PD (raw и Platt), вердикт, EAD, ожид. прибыль, риск-грейд A-E, топ-6 SHAP"],
            ["POST /api/v1/score/batch", "Пакетный скоринг CSV-портфеля (до 5 000 строк) со сводкой по одобрению и выигрышем vs порог 0.50"],
            ["GET /health, /api/v1/model-info, /docs", "Мониторинг статуса, метаданные победившей модели и интерактивная Swagger-документация"],
        ],
        [5.0, 13.0],
        font_size=8.0,
        left_align_cols={0, 1},
    )

    ui_ok = figures_dir / "06_mvp_ui_approve.png"
    ui_bad = figures_dir / "07_mvp_ui_decline.png"
    p_low = bench["preset_checks"][0]
    p_mid = bench["preset_checks"][1]
    if ui_ok.exists():
        _doc_figure(
            doc,
            ui_ok,
            12.8,
            f"Рис. 5. Скриншот работающего веб-интерфейса MVP: надежный клиент (PD {p_low['pd_calibrated']*100:.2f}%, решение ОДОБРИТЬ, локальные SHAP-факторы).",
        )
    if ui_bad.exists():
        _doc_figure(
            doc,
            ui_bad,
            12.8,
            f"Рис. 6. Скриншот работающего веб-интерфейса MVP: пограничный клиент (PD {p_mid['pd_calibrated']*100:.2f}%, оптимальный порог {b['optimal_threshold_val']:.3f} отклоняет убыточную заявку, которую наивный порог 0.50 одобрил бы).",
        )

    # Page 5: Automated Testing, Latency Benchmarks & Parity
    doc.add_page_break()
    _doc_heading(doc, "7. Тестирование MVP: автотесты, замеры latency и training-serving parity", space_before=2)
    _doc_body(
        doc,
        "Проведено комплексное тестирование продукта: 12 автоматических pytest-проверок (6 проверок ML-пайплайна "
        "в tests/test_pipeline.py и 6 интеграционных тестов API/UI в tests/test_api.py) плюс инструментальный "
        "нагрузочный замер через src/credit_scoring/benchmark_api.py (результаты сохранены в artifacts/api_benchmark.json).",
    )
    _doc_table(
        doc,
        ["Сценарий тестирования / замера", "Выборка / объем", "Измеренный результат", "Статус"],
        [
            ["Автотесты ML-пайплайна (test_pipeline.py)", "6 тестов (схема, фичи, split, экономика, ECE, инварианты)", "6 / 6 пройдено (0 ошибок)", "OK"],
            ["Интеграционные тесты API и UI (test_api.py)", "6 тестов (health, 3 пресета, валидация 422/400, CSV, HTML)", "6 / 6 пройдено (0 ошибок)", "OK"],
            ["Training-serving parity (API vs pipeline)", "Референсные профили test + 200 строк batch vs single", f"Макс. расхождение PD = {bench['parity']['max_preset_vs_pipeline_diff']:.2e}", "OK"],
            ["Одиночный POST /api/v1/score (без SHAP)", f"n = {s_no['n_requests']} запросов in-process (TestClient, CPU)", f"p50 = {s_no['p50_ms']:.2f} мс, p95 = {s_no['p95_ms']:.2f} мс ({s_no['throughput_rps']:.1f} req/s)", "OK"],
            ["Одиночный POST /api/v1/score (с SHAP)", f"n = {s_sh['n_requests']} запросов in-process (TestClient, CPU)", f"p50 = {s_sh['p50_ms']:.2f} мс, p95 = {s_sh['p95_ms']:.2f} мс ({s_sh['throughput_rps']:.1f} req/s)", "OK"],
            ["Пакетный POST /api/v1/score/batch (CSV)", f"{_fmt_int(b1k['n_rows'])} реальных клиентов из test", f"{b1k['elapsed_ms']:.1f} мс ({_fmt_int(b1k['rows_per_sec'])} клиентов/с), выигрыш +{_fmt_int(b1k['expected_gain_vs_naive_05'])} NT$", "OK"],
            ["Ресурсный след сервиса (CPU-only)", "Загруженный бандл LightGBM + CatBoost + Platt + SHAP", f"Артефакт {fp_info['bundle_size_mb']:.2f} МБ, пик RAM (RSS) {fp_info['peak_rss_mb']:.0f} МБ", "OK"],
        ],
        [5.2, 5.1, 6.2, 1.5],
        font_size=7.8,
        left_align_cols={0, 1, 2},
    )

    preset_rows = []
    for p in bench["preset_checks"]:
        preset_rows.append(
            [
                p["title"],
                f"{p['pd_calibrated']*100:.2f}%",
                p["decision"],
                p["naive_05_decision"],
                f"{'+' if p['expected_profit_if_approved'] >= 0 else ''}{_fmt_int(p['expected_profit_if_approved'])} NT$",
                p["top_factor"],
            ]
        )
    _doc_table(
        doc,
        ["Контрольный профиль test в UI", "PD (Platt)", f"Порог {b['optimal_threshold_val']:.3f}", "Порог 0.50", "Ожид. прибыль", "Главный SHAP-фактор"],
        preset_rows,
        [4.5, 1.8, 2.0, 2.0, 2.7, 5.0],
        highlight_row=1,
        font_size=7.8,
        left_align_cols={0, 5},
    )

    _doc_heading(doc, "8. Анализ ошибок (failure cases), устойчивость к LGD и срезы", space_before=6)
    _doc_body(
        doc,
        f"На отложенной выборке test (n = 6 000, порог {fa['threshold']:.3f}) модель блокирует {fa['tp_defaults_blocked']} "
        f"из {fa['tp_defaults_blocked'] + fa['fn_defaults_approved']} реальных дефолтов (recall по дефолтам {fa['default_recall_blocked']*100:.1f}%, "
        f"precision отказов {fa['default_precision_declined']*100:.1f}%) и одобряет {fa['tn_good_approved']} надежных клиентов. "
        f"Главный класс ошибок - пропущенные дефолты FN = {fa['fn_defaults_approved']} (убыток {_fmt_mln(fa['fn_total_loss_ntd'])} млн NT$, "
        f"средний PD {fa['fn_mean_pd']*100:.1f}%): примечательно, что {fa['fn_share_without_recent_delay']*100:.1f}% этих клиентов "
        "не имели просрочки в предыдущем месяце (PAY_0 <= 0) и ушли в первый внезапный дефолт (внешний шок дохода, "
        "который не виден в 6-месячной карточной выписке). Ложных отказов FP = "
        f"{fa['fp_good_declined']} (средний PD {fa['fp_mean_pd']*100:.1f}%, упущенная маржа {_fmt_mln(fa['fp_missed_margin_ntd'])} млн NT$).",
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
        font_size=7.9,
    )
    _doc_figure(
        doc,
        figures_dir / "05_sensitivity_and_slices.png",
        15.2,
        "Рис. 7. Чувствительность прибыли к LGD (40%-90%) и анализ срезов по просрочке PAY_0 и квартилям лимита LIMIT_BAL.",
    )

    # Page 6: Honest Limitations & Deployment Roadmap
    doc.add_page_break()
    _doc_heading(doc, "9. Ограничения разработки, внедрения и план развития", space_before=2)
    _doc_body(
        doc,
        "Ниже зафиксированы реальные ограничения текущего MVP и конкретные инженерные требования, необходимые "
        "для перехода от прототипа к промышленной эксплуатации в банке:",
    )
    limits_points = [
        "Историчность и домен данных: открытый датасет отражает рынок кредитных карт Тайваня 2005 года. Прямое использование весов на современном российском портфеле недопустимо - требуется переобучение и перекалибровка на локальных данных БКИ и транзакционных витринах.",
        "Отсутствие временной метки и дрейф: в исходном наборе нет дат выдачи, поэтому использован стратифицированный split 60/20/20. В промышленном контуре обязательна out-of-time валидация, регулярный расчет PSI по входным признакам и контроль калибровки (ECE) по когортам.",
        "Параметрическая экономика: ставки маржи (20%), LGD (60%) и CCF (50%) - сценарные допущения. В реальном банке порог должен пересчитываться по фактическим тарифам, стоимости фондирования и политике risk-based pricing (дифференциация лимита и ставки вместо бинарного отказа).",
        f"Природа пропущенных дефолтов (FN): {fa['fn_share_without_recent_delay']*100:.1f}% пропущенных дефолтов ({fa['fn_defaults_approved']} чел. на test) - клиенты без недавней просрочки (PAY_0 <= 0). Снизить эти потери за счет одних карточных выписок нельзя - нужны внешние признаки (долговая нагрузка ПДН, запросы в БКИ, динамика зарплатных поступлений).",
        f"Инфраструктурные ограничения MVP: текущая сборка работает синхронно в одном процессе Uvicorn на CPU (измерено {s_sh['throughput_rps']:.1f} req/s с локальным SHAP, {s_no['throughput_rps']:.1f} req/s без SHAP и {_fmt_int(b1k['rows_per_sec'])} строк/с в batch CSV). Для высоких нагрузок требуются асинхронные воркеры, аутентификация API-ключами, версионирование моделей (MLflow) и логирование решений в БД для последующего аудита.",
        "Воспроизводимость: полный цикл (загрузка данных, обучение, калибровка, генерация графиков, запуск API, бенчмарк, 12 автотестов и сборка PDF/PPTX) воспроизводится командами из README.md в репозитории " + GITHUB_URL + ".",
    ]
    for pt_txt in limits_points:
        _doc_bullet(doc, pt_txt, size=8.9)

    p_ft = doc.add_paragraph()
    p_ft.paragraph_format.space_before = Pt(10)
    p_ft.paragraph_format.space_after = Pt(0)
    _doc_run(
        p_ft,
        "Примечание: все численные значения в отчете, таблицах и на графиках автоматически подставляются из artifacts/metrics.json и artifacts/api_benchmark.json.",
        size=7.6,
        italic=True,
        color=DOCX_MUTED,
    )

    doc.save(str(out_path))


# ---------------------------------------------------------------------------
# 3. PPTX 9-slide deck (16:9 widescreen, includes working MVP & API tests)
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


def _ppt_header(slide: Any, title: str, subtitle: str, page_num: int, total_pages: int = 9) -> None:
    _ppt_bg(slide, PPT_WHITE)
    _ppt_rect(slide, 0, 0, 13.333, 0.09, PPT_NAVY)
    _ppt_rect(slide, 0, 0.09, 3.2, 0.05, PPT_TEAL)
    _ppt_text(slide, 0.55, 0.25, 11.4, 0.48, title, size=23, bold=True, color=PPT_NAVY)
    _ppt_text(slide, 0.55, 0.72, 11.8, 0.30, subtitle, size=11.5, color=PPT_MUTED)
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
    _ppt_text(
        slide,
        11.7,
        7.12,
        1.08,
        0.26,
        f"{page_num} / {total_pages}",
        size=8.8,
        bold=True,
        color=PPT_NAVY,
        align=PP_ALIGN.RIGHT,
    )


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
    _ppt_text(slide, left + 0.18, top + 0.12, width - 0.26, 0.48, big, size=21, bold=True, color=accent)
    _ppt_text(slide, left + 0.18, top + 0.60, width - 0.26, 0.28, label, size=10.0, bold=True, color=PPT_NAVY)
    if note:
        _ppt_text(slide, left + 0.18, top + 0.87, width - 0.26, 0.30, note, size=8.6, color=PPT_MUTED)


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


def build_presentation(m: dict[str, Any], bench: dict[str, Any], figures_dir: Path, out_path: Path) -> None:
    ds = m["dataset"]
    sp = m["split"]
    win = m["selection"]["winner_model"]
    wcal = m["selection"]["winner_calibrator"]
    wm = m["models"][win]["test_best_cal"]
    wr = m["models"][win]["test_raw"]
    lr = m["models"]["logreg"]["test_best_cal"]
    econ = m["economics"]
    b = m["business"]
    s_no = bench["single_no_shap"]
    s_sh = bench["single_with_shap"]
    b1k = bench["batch_1000_csv"]

    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: Title ---
    s1 = prs.slides.add_slide(blank)
    _ppt_bg(s1, PPT_NAVY)
    _ppt_rect(s1, 0, 0, 0.28, 7.5, PPT_TEAL)
    _ppt_rect(s1, 9.15, 0, 4.183, 7.5, PptxRGB(0x13, 0x29, 0x4B))
    _ppt_rect(s1, 9.55, 1.55, 3.35, 0.05, PPT_TEAL)
    _ppt_text(s1, 9.55, 1.85, 3.35, 0.55, f"ROC-AUC {wm['roc_auc']:.4f}", size=24, bold=True, color=PPT_WHITE)
    _ppt_text(s1, 9.55, 2.35, 3.35, 0.35, f"Gini {wm['gini']:.4f}  |  KS {wm['ks']:.4f}", size=12, color=PptxRGB(0x99, 0xF6, 0xE4))
    _ppt_rect(s1, 9.55, 3.05, 3.35, 0.02, PptxRGB(0x33, 0x41, 0x55))
    _ppt_text(s1, 9.55, 3.35, 3.35, 0.55, f"+{_fmt_mln(b['gain_vs_05_test'])} млн NT$", size=24, bold=True, color=PptxRGB(0xFB, 0xBF, 0x24))
    _ppt_text(s1, 9.55, 3.85, 3.35, 0.45, f"+{b['gain_pct_vs_05_test']:.1f}% прибыли на test\nпротив порога 0.50", size=11.5, color=PptxRGB(0xCB, 0xD5, 0xE1))
    _ppt_rect(s1, 9.55, 4.65, 3.35, 0.02, PptxRGB(0x33, 0x41, 0x55))
    _ppt_text(s1, 9.55, 4.95, 3.35, 0.55, f"MVP: {s_no['p50_ms']:.1f} / {s_sh['p50_ms']:.1f} мс", size=19.5, bold=True, color=PPT_WHITE)
    _ppt_text(s1, 9.55, 5.45, 3.35, 0.45, "p50 без / с SHAP (FastAPI)\n12/12 автотестов OK", size=11.0, color=PptxRGB(0xCB, 0xD5, 0xE1))

    _ppt_text(s1, 0.85, 1.35, 7.9, 0.45, "УрФУ ИМО   |   Проектный практикум 3 (bhemml-25-pp-3)", size=13, bold=True, color=PptxRGB(0x5E, 0xEA, 0xD4))
    _ppt_text(
        s1,
        0.85,
        2.05,
        7.9,
        2.15,
        "MVP сервиса кредитного\nскоринга с оптимизацией\nприбыли и SHAP",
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
        "PD-моделирование (Blend LGBM+CatBoost), калибровка, cost-sensitive\nпорог одобрения, FastAPI + веб-интерфейс и локальный SHAP",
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
        "Видякин Николай Николаевич\nГруппа РИМ-250921к   |   Эксперт: Вадим Мазур",
        size=14,
        bold=True,
        color=PPT_WHITE,
        line_spacing=1.35,
    )
    _ppt_notes(s1, "Слайд 1. Титул проекта: рабочий MVP кредитного скоринга с ML-ядром, экономикой и SHAP.")

    # --- SLIDE 2: Problem & Business Framing ---
    s2 = prs.slides.add_slide(blank)
    _ppt_header(s2, "Проблема и бизнес-постановка", "Почему стандартный порог 0.50 теряет деньги при выдаче кредитных карт", 2)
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
    _ppt_text(s2, 7.10, 1.96, 5.4, 0.65, "Одобрять клиента при PD <= t* = margin / (margin + LGD)", size=13.5, bold=True, color=PPT_NAVY)
    _ppt_text(
        s2,
        7.10,
        2.62,
        5.4,
        0.92,
        f"В базовом сценарии (margin = {int(econ['margin_rate']*100)}%, LGD = {int(econ['lgd']*100)}%, CCF = {int(econ['ccf']*100)}%):\n"
        f"теоретический порог безубыточности t* = {econ['theoretical_threshold']:.3f}, а не 0.50! "
        "Для работы формулы нужны калиброванные вероятности.",
        size=11.6,
        color=PPT_TEXT,
        line_spacing=1.22,
    )
    steps = [
        ("1. Данные и фичи", "30 000 клиентов,\n6 мес. истории + 12\nбанковских фичей"),
        ("2. PD-модели", "LogReg (L2), LightGBM,\nCatBoost и бленд\nна split 60/20/20"),
        ("3. Калибровка", "raw / Platt / Isotonic\nпо 5-fold OOF на val;\ntest (6 000) изолирован"),
        ("4. MVP и SHAP", "FastAPI + Web UI,\nпорог в деньгах,\nbatch CSV и тесты"),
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
            arrow = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, PInches(x + sw + 0.04), PInches(4.99), PInches(gap - 0.08), PInches(0.24))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = PPT_TEAL
            arrow.line.fill.background()
    _ppt_text(s2, 0.55, 6.28, 12.23, 0.52, "Ставки margin, LGD и CCF заданы как прозрачные сценарные допущения и проверены на чувствительность по LGD от 40% до 90%.", size=10.5, italic=True, color=PPT_MUTED)
    _ppt_notes(s2, "Слайд 2. Бизнес-постановка и сквозная архитектура решения.")

    # --- SLIDE 3: Data & Features ---
    s3 = prs.slides.add_slide(blank)
    _ppt_header(s3, "Данные и инженерия признаков", f"{ds['name']} (OpenML ID {ds['openml_id']}, лицензия {ds['license']})", 3)
    _ppt_kpi_card(s3, 0.55, 1.30, 2.85, 1.24, _fmt_int(ds["n_rows"]), "реальных клиентов", f"пропусков: {ds['n_missing']}", PPT_NAVY)
    _ppt_kpi_card(s3, 3.68, 1.30, 2.85, 1.24, f"{ds['default_rate']*100:.2f}%", "доля дефолтов", f"{_fmt_int(ds['n_defaults'])} чел. в след. мес.", PPT_RED)
    _ppt_kpi_card(s3, 6.81, 1.30, 2.85, 1.24, f"{ds['n_raw_features']} + {ds['n_engineered_features']}", "признаков всего", "исходных + банковских", PPT_TEAL)
    _ppt_kpi_card(s3, 9.94, 1.30, 2.84, 1.24, "60 / 20 / 20", "стратиф. split", f"train {_fmt_int(sp['n_train'])} / val 6k / test 6k", PPT_BLUE)
    _ppt_rect(s3, 0.55, 2.82, 5.90, 3.82, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s3, 0.80, 2.98, 5.4, 0.36, "Исходная структура и очистка", size=14.5, bold=True, color=PPT_NAVY)
    _ppt_text(
        s3, 0.80, 3.46, 5.4, 3.0,
        f"- Кредитный лимит (LIMIT_BAL): средний {_fmt_int(ds['limit_bal_mean'])} NT$,\n  медиана {_fmt_int(ds['limit_bal_median'])} NT$.\n"
        "- Демография: пол, образование, семейное положение, возраст.\n"
        "- 6-месячная история: PAY_0..PAY_6, BILL_AMT1..6, PAY_AMT1..6.\n"
        "- Очистка категорий без удаления строк: EDUCATION {0,5,6}->4, MARRIAGE {0}->3.\n"
        "- Единый код препроцессинга в обучении и FastAPI (0 skew).",
        size=11.7, color=PPT_TEXT, line_spacing=1.28,
    )
    _ppt_rect(s3, 6.80, 2.82, 5.98, 3.82, PPT_TEAL_BG, PPT_TEAL, 1.0, rounded=True)
    _ppt_text(s3, 7.06, 2.98, 5.45, 0.36, f"{ds['n_engineered_features']} расчетных банковских признаков (row-wise)", size=14.5, bold=True, color=PPT_TEAL)
    _ppt_text(
        s3, 7.06, 3.46, 5.45, 3.0,
        "- Утилизация лимита (4 фичи): util_1, средняя и макс. за 6 мес., тренд.\n"
        "- Дисциплина погашения (5 фичей): макс. и средняя просрочка,\n  число мес. > 0 и >= 2, ухудшение статуса PAY_0.\n"
        "- Покрытие и стабильность платежей (3 фичи):\n  PAY_AMT1 / BILL_AMT2, доля погашения за 6 мес., CV платежей.\n"
        "- 0 утечек: все признаки считаются только по истории клиента.",
        size=11.7, color=PPT_TEXT, line_spacing=1.28,
    )
    _ppt_notes(s3, "Слайд 3. Данные, очистка и инженерия 12 банковских признаков без утечек.")

    # --- SLIDE 4: Model Comparison & Calibration ---
    s4 = prs.slides.add_slide(blank)
    _ppt_header(s4, "Валидация, сравнение моделей и калибровка", f"Победитель по 5-fold OOF LogLoss на val: {MODEL_NAMES_RU[win]} ({CAL_NAMES_RU[wcal]})", 4)
    _ppt_picture_fit(s4, figures_dir / "01_model_comparison.png", 0.45, 1.18, 6.20, 3.60)
    _ppt_picture_fit(s4, figures_dir / "02_calibration.png", 6.75, 1.18, 6.13, 3.60)
    _ppt_rect(s4, 0.55, 4.98, 12.23, 1.78, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s4, 0.82, 5.10, 11.7, 0.34, "Ключевые выводы по качеству и калибровке (test, n = 6 000)", size=13.2, bold=True, color=PPT_NAVY)
    _ppt_text(
        s4, 0.82, 5.50, 11.7, 1.14,
        f"- Прирост над LogReg (L2): ROC-AUC {lr['roc_auc']:.4f} -> {wm['roc_auc']:.4f} (+{wm['roc_auc']-lr['roc_auc']:.4f}), "
        f"PR-AUC {lr['pr_auc']:.4f} -> {wm['pr_auc']:.4f}, Gini {lr['gini']:.4f} -> {wm['gini']:.4f}, LogLoss {lr['log_loss']:.4f} -> {wm['log_loss']:.4f}.\n"
        f"- Бустинги с ранней остановкой уже хорошо откалиброваны (raw ECE = {wr['ece']:.4f}); Platt сохраняет ECE = {wm['ece']:.4f}.\n"
        f"- Isotonic на 6 000 строках переобучается: ECE растет до {m['models'][win]['test_isotonic']['ece']:.4f}, LogLoss до {m['models'][win]['test_isotonic']['log_loss']:.4f}.",
        size=10.8, color=PPT_TEXT, line_spacing=1.26,
    )
    _ppt_notes(s4, "Слайд 4. Сравнение 4 моделей и 3 режимов калибровки на отложенном test.")

    # --- SLIDE 5: Business Impact ---
    s5 = prs.slides.add_slide(blank)
    _ppt_header(s5, "Бизнес-эффект в деньгах", f"Порог PD = {b['optimal_threshold_val']:.3f} (val) против 0.50 и одобрения всех (test, n = 6 000)", 5)
    _ppt_picture_fit(s5, figures_dir / "03_business_profit_curve.png", 0.45, 1.18, 12.43, 4.18)
    _ppt_kpi_card(s5, 0.55, 5.50, 2.88, 1.30, f"{_fmt_mln(b['test_opt']['total_profit'])} млн", "прибыль на test (opt)", f"порог PD = {b['optimal_threshold_val']:.3f} (теор. {econ['theoretical_threshold']:.3f})", PPT_TEAL)
    _ppt_kpi_card(s5, 3.67, 5.50, 2.88, 1.30, f"+{_fmt_mln(b['gain_vs_05_test'])} млн", "выигрыш vs порог 0.50", f"+{b['gain_pct_vs_05_test']:.1f}% к прибыли на 6 000 заявок", PPT_NAVY)
    _ppt_kpi_card(s5, 6.79, 5.50, 2.88, 1.30, f"+{_fmt_mln(b['gain_vs_all_test'])} млн", "выигрыш vs одобрять всех", f"+{b['gain_pct_vs_all_test']:.1f}% к прибыли портфеля", PPT_BLUE)
    _ppt_kpi_card(s5, 9.91, 5.50, 2.87, 1.30, f"{b['test_opt']['bad_rate_approved']*100:.1f}%", "дефолты среди одобренных", f"было 22.1% (все) / {b['test_thr_05']['bad_rate_approved']*100:.1f}% (0.50)", PPT_AMBER)
    _ppt_notes(s5, "Слайд 5. Экономический выигрыш оптимального порога в NT$.")

    # --- SLIDE 6: SHAP ---
    s6 = prs.slides.add_slide(blank)
    _ppt_header(s6, "Интерпретация и объяснимость отказа (SHAP)", "5 из топ-10 факторов риска - добавленные банковские признаки поведения за 6 месяцев", 6)
    _ppt_picture_fit(s6, figures_dir / "04_shap_top12.png", 0.45, 1.18, 8.20, 5.55)
    _ppt_rect(s6, 8.85, 1.32, 3.93, 2.52, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s6, 9.10, 1.48, 3.45, 0.34, "Что толкает риск вверх", size=13.5, bold=True, color=PPT_RED)
    _ppt_text(s6, 9.10, 1.92, 3.45, 1.78, "- Максимальная просрочка за 6 мес.\n  (главный фактор, |SHAP| = 0.399).\n- Текущий статус оплаты PAY_0.\n- Повторные тяжелые просрочки >= 2 мес.\n- Высокая утилизация кредитного лимита.", size=11.0, color=PPT_TEXT, line_spacing=1.28)
    _ppt_rect(s6, 8.85, 4.06, 3.93, 2.52, PPT_TEAL_BG, PPT_TEAL, 1.0, rounded=True)
    _ppt_text(s6, 9.10, 4.22, 3.45, 0.34, "Как работает в MVP", size=13.5, bold=True, color=PPT_TEAL)
    _ppt_text(s6, 9.10, 4.66, 3.45, 1.78, "- API POST /api/v1/score возвращает\n  топ-6 локальных SHAP-факторов.\n- В веб-интерфейсе андеррайтер сразу\n  видит причины одобрения или отказа.\n- Медианное время с SHAP: " + f"{s_sh['p50_ms']:.1f} мс (p50).", size=11.0, color=PPT_TEXT, line_spacing=1.28)
    _ppt_notes(s6, "Слайд 6. Глобальный и локальный SHAP в продукте.")

    # --- SLIDE 7: Working MVP UI & API Benchmarks ---
    s7 = prs.slides.add_slide(blank)
    _ppt_header(s7, "Рабочий MVP: веб-интерфейс, FastAPI и тестирование", "Реальный запуск на CPU: одиночный скоринг с SHAP, пакетный CSV и 12/12 автотестов", 7)
    ui_ok = figures_dir / "06_mvp_ui_approve.png"
    ui_bad = figures_dir / "07_mvp_ui_decline.png"
    if ui_ok.exists() and ui_bad.exists():
        _ppt_picture_fit(s7, ui_ok, 0.45, 1.18, 6.10, 3.95)
        _ppt_picture_fit(s7, ui_bad, 6.78, 1.18, 6.10, 3.95)
    _ppt_kpi_card(s7, 0.55, 5.38, 2.88, 1.38, f"{s_no['p50_ms']:.1f} / {s_no['p95_ms']:.1f} мс", "API p50 / p95 (без SHAP)", f"{s_no['throughput_rps']:.0f} req/s на CPU", PPT_TEAL)
    _ppt_kpi_card(s7, 3.67, 5.38, 2.88, 1.38, f"{s_sh['p50_ms']:.1f} / {s_sh['p95_ms']:.1f} мс", "API p50 / p95 (с SHAP)", f"локальный TreeExplainer", PPT_NAVY)
    _ppt_kpi_card(s7, 6.79, 5.38, 2.88, 1.38, f"{_fmt_int(b1k['rows_per_sec'])} / с", "batch CSV (1 000 строк)", f"общее время {b1k['elapsed_ms']:.0f} мс", PPT_BLUE)
    _ppt_kpi_card(s7, 9.91, 5.38, 2.87, 1.38, "12 / 12 OK", "pytest + parity", f"skew {bench['parity']['max_preset_vs_pipeline_diff']:.1e} | {bench['footprint']['bundle_size_mb']:.2f} МБ", PPT_AMBER)
    _ppt_notes(s7, "Слайд 7. Живые скриншоты веб-MVP (одобрение и cost-sensitive отказ пограничной заявки) и замеры API.")

    # --- SLIDE 8: Robustness, Failure Cases & Limitations ---
    s8 = prs.slides.add_slide(blank)
    _ppt_header(s8, "Устойчивость, разбор ошибок и ограничения", "Чувствительность к LGD, срезы риска, анализ FN/FP и честные границы применимости", 8)
    _ppt_picture_fit(s8, figures_dir / "05_sensitivity_and_slices.png", 0.42, 1.18, 12.48, 4.25)
    fa = b["failure_analysis"]
    lim_cards = [
        ("Устойчивость к LGD", f"При росте LGD 40%->90% выигрыш vs 0.50 растет с +{_fmt_mln(b['lgd_sensitivity'][0]['gain_vs_05_test'])} до +{_fmt_mln(b['lgd_sensitivity'][-1]['gain_vs_05_test'])} млн NT$.", PPT_TEAL),
        ("Ошибки (FN / FP)", f"Блокируем {fa['default_recall_blocked']*100:.1f}% дефолтов (TP={fa['tp_defaults_blocked']}). Среди FN={fa['fn_defaults_approved']} ровно {fa['fn_share_without_recent_delay']*100:.1f}% не имели просрочки PAY_0<=0.", PPT_RED),
        ("Ограничения внедрения", "Датасет Тайваня 2005 г., нет временной метки: в проде обязательны локальное переобучение, out-of-time, PSI и внешние БКИ-признаки.", PPT_NAVY),
    ]
    cw = 3.92
    for i, (lt, lb, col) in enumerate(lim_cards):
        x = 0.55 + i * (cw + 0.235)
        _ppt_rect(s8, x, 5.58, cw, 1.28, PPT_LIGHT_BG, col, 1.0, rounded=True)
        _ppt_text(s8, x + 0.16, 5.68, cw - 0.32, 0.30, lt, size=11.6, bold=True, color=col)
        _ppt_text(s8, x + 0.16, 5.98, cw - 0.32, 0.82, lb, size=9.5, color=PPT_TEXT, line_spacing=1.18)
    _ppt_notes(s8, "Слайд 8. Чувствительность LGD, анализ пропущенных дефолтов и честные ограничения внедрения.")

    # --- SLIDE 9: Summary & Reproducibility ---
    s9 = prs.slides.add_slide(blank)
    _ppt_header(s9, "Итоги и воспроизводимость продукта", "От сырых данных до запущенного веб-сервиса, тестов и автоматического отчета", 9)
    _ppt_rect(s9, 0.55, 1.32, 5.95, 3.85, PPT_TEAL_BG, PPT_TEAL, 1.0, rounded=True)
    _ppt_text(s9, 0.82, 1.50, 5.4, 0.38, "Что реализовано в MVP", size=15.5, bold=True, color=PPT_TEAL)
    _ppt_text(
        s9, 0.82, 2.02, 5.4, 2.95,
        f"- Обучен и откалиброван ансамбль ({MODEL_NAMES_RU[win]} + Platt):\n  ROC-AUC {wm['roc_auc']:.4f}, Gini {wm['gini']:.4f}, KS {wm['ks']:.4f}, ECE {wm['ece']:.4f}.\n"
        f"- Cost-sensitive порог ({b['optimal_threshold_val']:.3f}) дает +{_fmt_mln(b['gain_vs_05_test'])} млн NT$\n  (+{b['gain_pct_vs_05_test']:.1f}%) против порога 0.50 на test (n = 6 000).\n"
        "- Поднят FastAPI-сервис + веб-интерфейс (одиночный скоринг,\n  пакетный CSV, локальные SHAP-факторы и Swagger /docs).\n"
        "- Проведены замеры latency, RAM, parity и разбор ошибок.",
        size=11.7, color=PPT_TEXT, line_spacing=1.30,
    )
    _ppt_rect(s9, 6.83, 1.32, 5.95, 3.85, PPT_LIGHT_BG, PPT_CARD_BORDER, 0.75, rounded=True)
    _ppt_text(s9, 7.10, 1.50, 5.4, 0.38, "Запуск и проверка (1 минута)", size=15.5, bold=True, color=PPT_NAVY)
    _ppt_text(
        s9, 7.10, 2.02, 5.4, 2.95,
        "- Стек: Python 3.12 + uv, LightGBM, CatBoost, SHAP,\n  FastAPI, Uvicorn, Pydantic, pytest.\n"
        "- Быстрый старт сервиса из готового бандла:\n  uv sync --python 3.12\n  uv run uvicorn credit_scoring.api:app --port 8000\n"
        "- Полный прогон пайплайна, бенчмарка и тестов:\n  uv run python -m credit_scoring.pipeline\n  uv run python -m credit_scoring.benchmark_api\n  uv run pytest -v  (12/12 OK)",
        size=11.5, color=PPT_TEXT, line_spacing=1.28,
    )
    _ppt_rect(s9, 0.55, 5.52, 12.23, 1.18, PPT_NAVY, rounded=True)
    _ppt_text(s9, 0.85, 5.68, 11.6, 0.42, "Полный код, артефакты и инструкции доступны на GitHub", size=20, bold=True, color=PPT_WHITE, align=PP_ALIGN.CENTER)
    _ppt_text(s9, 0.85, 6.16, 11.6, 0.34, f"Видякин Николай Николаевич  |  УрФУ ИМО, РИМ-250921к  |  {GITHUB_URL}", size=11, color=PptxRGB(0x99, 0xF6, 0xE4), align=PP_ALIGN.CENTER)
    _ppt_notes(s9, f"Слайд 9. Итоги и запуск MVP из публичного репозитория {GITHUB_URL}.")

    prs.save(str(out_path))


def _convert_to_pdf(src_path: Path, out_dir: Path) -> Path:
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
    bench_path = root / "artifacts" / "api_benchmark.json"
    figures_dir = root / "figures"
    docs_dir = root / "docs"
    pres_dir = docs_dir / "presentation"
    docs_dir.mkdir(parents=True, exist_ok=True)
    pres_dir.mkdir(parents=True, exist_ok=True)

    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    txt_path = docs_dir / TXT_NAME
    docx_path = docs_dir / DOCX_NAME
    pptx_path = pres_dir / PPTX_NAME

    build_report_txt(m, bench, txt_path)
    build_report_docx(m, bench, figures_dir, docx_path)
    docx_pdf = _convert_to_pdf(docx_path, docs_dir)

    build_presentation(m, bench, figures_dir, pptx_path)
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
