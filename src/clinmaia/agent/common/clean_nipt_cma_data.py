"""
NIPT / CMA 报告数据清洗与预处理脚本
将筛查类、诊断类 Excel 与生殖遗传 PDF 报告对齐，按 patid 整合为结构化字典。

用法（数据探查）:
    python3 clean_nipt_cma_data.py <patid>
"""

import importlib
import json
import os
import re
import sys
from typing import Any

fitz: Any
try:
    fitz = importlib.import_module("fitz")  # PyMuPDF
except ImportError:
    fitz = None

openpyxl: Any
try:
    openpyxl = importlib.import_module("openpyxl")
except ImportError:
    openpyxl = None


def _require_dependency(module: Any, package_name: str) -> Any:
    if module is None:
        raise RuntimeError(f"缺少依赖 {package_name}，请先安装对应可选依赖。")
    return module


# ========== 路径配置 ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "胎儿医学和产前诊断数据")

SCREEN_XLSX = os.path.join(DATA_DIR, "胎儿医学与产前诊断数据-筛查类.xlsx")
DIAG_XLSX = os.path.join(DATA_DIR, "胎儿医学与产前诊断数据-诊断类.xlsx")
SPECIAL_XLSX = os.path.join(DATA_DIR, "胎儿医学与产前诊断数据-特殊治疗.xlsx")
PDF_ROOT = os.path.join(DATA_DIR, "胎儿医学与产前诊断数据-诊断类-生殖遗传PDF报告")


# ========== 1. 筛查数据解析 ==========


def _parse_nipt_risk(result_str: str) -> dict[str, Any]:
    """
    将 NIPT 风险字符串解析为风险信息。
    '1/1.01' → high_risk=True, ratio≈1
    '1/1411622478' → high_risk=False, ratio极小
    '<1/20' (range字段) 作为阈值参考
    """
    if not result_str:
        return {"raw": result_str, "high_risk": None, "denominator": None}
    s = str(result_str).strip()
    # 提取分母
    m = re.search(r"1\s*/\s*([\d.]+)", s)
    if m:
        denom = float(m.group(1))
        # 分母 < 20 视为高风险（风险 > 1/20）
        high_risk = denom < 20
        return {"raw": s, "high_risk": high_risk, "denominator": denom}
    # 文字结果（未检出异常等）
    normal_keywords = ["未检出", "低风险", "未见异常"]
    high_keywords = ["高风险", "高危"]
    if any(k in s for k in high_keywords):
        return {"raw": s, "high_risk": True, "denominator": None}
    if any(k in s for k in normal_keywords):
        return {"raw": s, "high_risk": False, "denominator": None}
    return {"raw": s, "high_risk": None, "denominator": None}


def _parse_mom_value(val) -> float | None:
    """将 Excel 单元格值转为 MoM 浮点数。"""
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def load_screening_data(patid: str) -> dict[str, Any]:
    """
    从筛查类 Excel 加载指定 patid 的数据，返回结构化字典：
    {
      "nipt": {
        "reportname": str,
        "T21": {"raw": str, "high_risk": bool, "denominator": float},
        "T18": ...,
        "T13": ...,
        "sex_chr": str,        # 性染色体非整倍体文字结果
        "microdeletion": str,  # 微缺失/微重复文字结果
        "other_chr": str,      # 其他染色体非整倍体
      },
      "serology": {
        "reportname": str,
        "AFP_MoM": float,
        "hCG_MoM": float,
        "uE3_MoM": float,
        "T21_risk": str,   # 原始风险字符串如 "1/270"
        "T18_risk": str,
      }
    }
    """
    ox = _require_dependency(openpyxl, "openpyxl")
    result: dict[str, Any] = {"nipt": None, "serology": None}

    wb = ox.load_workbook(SCREEN_XLSX, read_only=True, data_only=True)
    ws = wb["Sheet4"]

    nipt_rows = []
    sero_rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row[0]:
            continue
        pid = str(row[0]).strip()
        if pid != str(patid).strip():
            continue
        reportname = str(row[1]).strip() if row[1] else ""
        testname = str(row[3]).strip() if row[3] else ""
        res_val = row[4]
        range_val = row[5]

        if reportname in ("NIPT plus", "高通量基因测序产前筛查"):
            nipt_rows.append((reportname, testname, res_val, range_val))
        elif reportname in ("产前筛查报告单", "产前筛查报告(9-13周)"):
            sero_rows.append((reportname, testname, res_val, range_val))

    wb.close()

    # 整理 NIPT
    if nipt_rows:
        nipt_map: dict[str, Any] = {"reportname": nipt_rows[0][0]}
        for _, tn, rv, _ in nipt_rows:
            rv_str = str(rv) if rv is not None else ""
            if "21三体" in tn:
                nipt_map["T21"] = _parse_nipt_risk(rv_str)
            elif "18三体" in tn:
                nipt_map["T18"] = _parse_nipt_risk(rv_str)
            elif "13三体" in tn:
                nipt_map["T13"] = _parse_nipt_risk(rv_str)
            elif "性染色体" in tn:
                nipt_map["sex_chr"] = rv_str
            elif "微缺失" in tn or "微重复" in tn:
                nipt_map["microdeletion"] = rv_str
            elif "其他染色体" in tn:
                nipt_map["other_chr"] = rv_str
        result["nipt"] = nipt_map

    # 整理血清学
    if sero_rows:
        sero_map: dict[str, Any] = {"reportname": sero_rows[0][0]}
        for _, tn, rv, _ in sero_rows:
            if "甲胎蛋白MoM" in tn or "AFP" in tn.upper() and "MOM" in tn.upper():
                sero_map["AFP_MoM"] = _parse_mom_value(rv)
            elif "甲胎蛋白" in tn and "MoM" not in tn:
                sero_map["AFP_raw"] = rv
            elif "hCG" in tn and "MoM" in tn:
                sero_map["hCG_MoM"] = _parse_mom_value(rv)
            elif "beta-hCG" in tn and "MoM" not in tn:
                sero_map["hCG_raw"] = rv
            elif "雌三醇" in tn and "MOM" in tn.upper():
                sero_map["uE3_MoM"] = _parse_mom_value(rv)
            elif "雌三醇" in tn and "MoM" not in tn:
                sero_map["uE3_raw"] = rv
            elif "21三体风险" in tn:
                sero_map["T21_risk"] = str(rv) if rv is not None else ""
            elif "18三体风险" in tn:
                sero_map["T18_risk"] = str(rv) if rv is not None else ""
        result["serology"] = sero_map

    return result


# ========== 2. PDF 报告解析 ==========


def extract_pdf_text(pdf_path: str) -> str:
    """用 PyMuPDF 提取 PDF 全文。"""
    _require_dependency(fitz, "PyMuPDF")
    doc = fitz.open(pdf_path)
    texts = [page.get_text() for page in doc]
    doc.close()
    return "\n".join(texts)


def _extract_karyotype_conclusion(text: str) -> dict[str, Any]:
    """
    从核型报告文本中提取结论。
    返回 {"karyotype": str, "conclusion": str}
    """
    karyotype = ""
    conclusion = ""

    # 优先匹配表格格式：胎儿染色体核型 <结果>
    m_tbl = re.search(r"胎儿染色体核型\s+([^\n]+)", text)
    if m_tbl:
        conclusion = m_tbl.group(1).strip()

    # 匹配 ISCN 核型描述，如 46,XX / 47,XY,+21 / 46,U
    m_iscn = re.search(r"检测结果[：:]\s*(4[5-9][,，][^\n]{1,30})", text)
    if m_iscn:
        karyotype = m_iscn.group(1).strip()
    else:
        # 通用数字后跟逗号格式
        m_iscn2 = re.search(r"\b(4[5-9],[A-ZXY,+\-\d\[\]]{2,40})\b", text)
        if m_iscn2:
            karyotype = m_iscn2.group(1).strip()

    # 若未从表格提取结论，则从结果说明提取
    if not conclusion:
        m2 = re.search(r"结果说明[：:]\s*([^\n]+)", text)
        if m2:
            conclusion = m2.group(1).strip()
        elif "未见明显异常" in text:
            conclusion = "未见明显异常"
        else:
            m3 = re.search(r"(检测结论|临床意义|结果解读)[：:]\s*([^\n]+(?:\n[^\n]+){0,3})", text)
            if m3:
                conclusion = m3.group(2).strip()

    return {"karyotype": karyotype, "conclusion": conclusion, "raw_text": text}


def _extract_cnv_table(text: str) -> list[dict[str, Any]]:
    """
    从 Array/CMA 报告中提取 CNV 条目。
    尝试匹配表格行：类型 拷贝数 起始 结束 长度 区带 基因 评级
    返回 CNV 列表。
    """
    cnvs = []

    # 提取 arr[GRCh37] 格式的 ISCN 字符串
    iscn_pattern = re.findall(r"arr\[GRCh3[79]\][^\n]+", text)

    # 提取表格中的 CNV 行（重复/缺失 + 数字坐标）
    # 格式：重复/缺失  拷贝数  起始  结束  长度  区带  基因  评级
    table_pattern = re.compile(
        r"(重复|缺失|Gain|Loss|gain|loss)\s+"
        r"(\d)\s+"
        r"(\d+)\s+"
        r"(\d+)\s+"
        r"([\d,]+)\s+"
        r"(\S+)\s+"
        r"([^\n]+?)\s+"
        r"(P|LP|VUS|LB|B|致病|疑似致病|意义未明|良性|疑似良性)?"
    )

    for m in table_pattern.finditer(text):
        cnv_type = m.group(1)
        copy_num = int(m.group(2))
        start = int(m.group(3).replace(",", ""))
        end = int(m.group(4).replace(",", ""))
        length_kbp_str = m.group(5).replace(",", "")
        band = m.group(6)
        genes = m.group(7).strip()
        classification = m.group(8) or ""

        cnvs.append(
            {
                "type": cnv_type,
                "copy_number": copy_num,
                "start": start,
                "end": end,
                "length_kbp": float(length_kbp_str) if length_kbp_str.replace(".", "").isdigit() else None,
                "chromosome_band": band,
                "omim_genes": genes,
                "classification": classification,
                "iscn": next((s for s in iscn_pattern if band.split("p")[0].split("q")[0] in s), ""),
            }
        )

    # 若表格解析失败，提取文字结论
    if not cnvs and any(kw in text for kw in ["未见染色体拷贝数", "未发现有临床意义", "未见明显异常"]):
        return []

    return cnvs


def _extract_array_conclusion(text: str) -> dict[str, Any]:
    """从 Array 报告提取结论段。"""
    # 提取芯片分析结果一行
    m = re.search(r"芯片分析结果[：:]\s*([^\n]+(?:\n[^检]\S[^\n]*){0,2})", text)
    summary = m.group(1).strip() if m else ""

    # CNV 列表
    cnvs = _extract_cnv_table(text)

    # 提取 arr ISCN 记法
    iscn_list = re.findall(r"arr\[GRCh3[79]\][^\n]+", text)

    return {
        "summary": summary,
        "cnvs": cnvs,
        "iscn_notation": iscn_list,
        "raw_text": text,
    }


def _extract_wes_conclusion(text: str) -> dict[str, Any]:
    """从全外显子报告提取检测结论。"""
    # 提取"检测结论"段落，截至"主要检测结果"正文或页尾
    m = re.search(r"检测结论\s*\n(.*?)(?=主要检测结果\s*\n样本编号|$)", text, re.DOTALL)
    conclusion_block = m.group(1).strip()[:1200] if m else ""

    # 按子结论条目解析（每条以"主要/次要/线粒体/Large CNV/意外发现"开头）
    result_items: dict[str, str] = {}
    current_key = None
    for line in conclusion_block.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("主要检测结果") or line.startswith("主要"):
            current_key = "main_result"
            result_items[current_key] = line
        elif line.startswith("次要检测结果") or line.startswith("次要"):
            current_key = "secondary_result"
            result_items[current_key] = line
        elif "线粒体" in line and "检测结果" in line:
            current_key = "mitochondrial_result"
            result_items[current_key] = line
        elif "Large CNV" in line or ("CNV" in line and "检测结果" in line):
            current_key = "cnv_result"
            result_items[current_key] = line
        elif "意外发现" in line:
            current_key = "unexpected_result"
            result_items[current_key] = line
        elif current_key:
            # 追加到当前条目
            result_items[current_key] = result_items.get(current_key, "") + " " + line

    if not result_items.get("main_result"):
        result_items["main_result"] = conclusion_block

    return {
        "main_result": result_items.get("main_result", ""),
        "secondary_result": result_items.get("secondary_result", ""),
        "mitochondrial_result": result_items.get("mitochondrial_result", ""),
        "cnv_result": result_items.get("cnv_result", ""),
        "unexpected_result": result_items.get("unexpected_result", ""),
        "conclusion_block": conclusion_block,
    }


def load_pdf_reports(patid: str) -> dict[str, Any]:
    """
    从生殖遗传 PDF 目录加载指定 patid 的报告，返回：
    {
      "karyotype": {"karyotype": str, "conclusion": str, "raw_text": str} | None,
      "array": {"summary": str, "cnvs": [...], "iscn_notation": [...], "raw_text": str} | None,
      "wes": {"main_result": str, ..., "conclusion_block": str} | None,
    }
    """
    result: dict[str, Any] = {"karyotype": None, "array": None, "wes": None}
    patid_dir = os.path.join(PDF_ROOT, str(patid))
    if not os.path.isdir(patid_dir):
        return result

    for fname in os.listdir(patid_dir):
        if not fname.endswith(".pdf"):
            continue
        fpath = os.path.join(patid_dir, fname)
        text = extract_pdf_text(fpath)

        if "胎儿核型" in fname or "核型" in fname:
            result["karyotype"] = _extract_karyotype_conclusion(text)
        elif "Array" in fname or "芯片" in fname:
            result["array"] = _extract_array_conclusion(text)
        elif "全外显子" in fname or "WES" in fname.upper():
            result["wes"] = _extract_wes_conclusion(text)

    return result


# ========== 3. 诊断类 Excel 辅助信息 ==========


def load_diagnostic_lab_summary(patid: str) -> list[dict[str, Any]]:
    """
    从诊断类 Excel（产前诊断遗传实验室报告 sheet）加载简要结果。
    返回 list of {reportname, testname, result, examtime}。
    """
    ox = _require_dependency(openpyxl, "openpyxl")
    rows = []
    wb = ox.load_workbook(DIAG_XLSX, read_only=True, data_only=True)
    ws = wb["产前诊断遗传实验室报告"]
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row[0]:
            continue
        if str(row[0]).strip() != str(patid).strip():
            continue
        rows.append(
            {
                "reportname": str(row[1]).strip() if row[1] else "",
                "examtime": str(row[2]).strip() if row[2] else "",
                "testname": str(row[3]).strip() if row[3] else "",
                "result": str(row[4]).strip() if row[4] else "",
            }
        )
    wb.close()
    return rows


# ========== 4. 穿刺手术记录 ==========


def load_procedure_record(patid: str) -> str | None:
    """
    从特殊治疗-手术记录 sheet 检索与 patid 匹配的穿刺手术经过。
    通过 ID_ARCHIVES 字段关联（病案号）。
    返回手术经过文本，或 None。
    """
    ox = _require_dependency(openpyxl, "openpyxl")
    wb = ox.load_workbook(SPECIAL_XLSX, read_only=True, data_only=True)

    # 先在特殊治疗患者列表找 ID_VISMED
    ws_list = wb["特殊治疗患者列表"]
    target_vismed = None
    for row in ws_list.iter_rows(min_row=2, values_only=True):
        if row[2] and str(row[2]).strip() == str(patid).strip():
            # 找到匹配的病案号
            surgery_name = str(row[3]).strip() if row[3] else ""
            if any(k in surgery_name for k in ["羊膜穿刺", "脐静脉", "诊断性"]):
                target_vismed = str(row[1]).strip() if row[1] else None
                break
    if not target_vismed:
        # 尝试以 patid 作 ID_ARCHIVES 直接查手术记录
        ws_rec = wb["特殊治疗手术记录"]
        procedure_text = None
        for row in ws_rec.iter_rows(min_row=2, values_only=True):
            if row[1] and str(row[1]).strip() == str(patid).strip() and row[6] and "手术经过" in str(row[6]):
                procedure_text = str(row[7]).strip() if row[7] else ""
                break
        wb.close()
        return procedure_text

    # 从手术记录 sheet 获取手术经过
    ws_rec = wb["特殊治疗手术记录"]
    procedure_text = None
    for row in ws_rec.iter_rows(min_row=2, values_only=True):
        if row[0] and str(row[0]).strip() == target_vismed and row[6] and "手术经过" in str(row[6]):
            procedure_text = str(row[7]).strip() if row[7] else ""
            break

    wb.close()
    return procedure_text


# ========== 5. 整合所有数据 ==========


def collect_patient_data(patid: str) -> dict[str, Any]:
    """
    按 patid 整合所有数据来源，返回工具可直接使用的字典：
    {
      "patid": str,
      "screening": {"nipt": {...}, "serology": {...}},
      "pdf_reports": {"karyotype": {...}, "array": {...}, "wes": {...}},
      "lab_summary": [...],
      "procedure_note": str | None,
    }
    """
    screening = load_screening_data(patid)
    pdf_reports = load_pdf_reports(patid)
    lab_summary = load_diagnostic_lab_summary(patid)
    procedure = load_procedure_record(patid)

    return {
        "patid": patid,
        "screening": screening,
        "pdf_reports": pdf_reports,
        "lab_summary": lab_summary,
        "procedure_note": procedure,
    }


# ========== 6. 本地测试入口 ==========

if __name__ == "__main__":
    test_patid = sys.argv[1] if len(sys.argv) > 1 else "01259592"
    print(f"=== 正在收集 patid={test_patid} 的数据 ===\n")
    data = collect_patient_data(test_patid)
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
