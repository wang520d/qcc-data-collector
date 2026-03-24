from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber


ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
DEFAULT_MAPPING_PATH = os.path.join(os.path.dirname(__file__), "pdf_field_mapping.json")


def _read_text_from_pdf(pdf_path: str) -> str:
    with pdfplumber.open(pdf_path) as pdf:
        parts: List[str] = []
        for page in pdf.pages:
            t = page.extract_text() or ""
            parts.append(t)
        return "\n".join(parts)


def _norm_key(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("：", "").replace(":", "").replace("/", "").replace("（", "").replace("）", "")
    s = re.sub(r"\s+", "", s)
    return s


def _extract_kv_from_pdf_tables(pdf_path: str) -> Dict[str, str]:
    """
    Parse all table rows from PDF and build a rough key->value map.
    Supports rows like:
      [key, value]
      [key1, value1, key2, value2, ...]
    """
    kv: Dict[str, str] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for row in table or []:
                    if not row:
                        continue
                    cells = []
                    for c in row:
                        if c is None:
                            continue
                        cc = str(c).strip()
                        if not cc:
                            continue
                        cells.append(cc)
                    if len(cells) < 2:
                        continue

                    # Pairwise parse: key->value, key->value...
                    i = 0
                    while i + 1 < len(cells):
                        k = cells[i].strip()
                        v = cells[i + 1].strip()
                        if k and v:
                            nk = _norm_key(k)
                            if nk and nk not in kv:
                                kv[nk] = v
                        i += 2

    return kv


def _extract_year_shareholder_rows_from_pdf_tables(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract '股东及出资信息' rows from PDF table section.
    Heuristic:
    - find header row containing key tokens: 股东 / 认缴 / 实缴
    - parse following rows until next section starts
    """
    rows_out: List[Dict[str, Any]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                header_idx = -1
                for ri, row in enumerate(table):
                    cells = [((c or "").replace("\n", " ").strip()) for c in row]
                    line = " ".join([c for c in cells if c])
                    if ("股东" in line) and ("认缴" in line) and ("实缴" in line):
                        header_idx = ri
                        break
                if header_idx == -1:
                    continue

                seq = 1
                for ri in range(header_idx + 1, len(table)):
                    row = table[ri]
                    cells = [((c or "").replace("\n", " ").strip()) for c in row]
                    non_empty = [c for c in cells if c]
                    if not non_empty:
                        continue
                    line = " ".join(non_empty)

                    # Stop when entering next section
                    if ("资产状况信息" in line) or ("社保信息" in line) or ("特种设备信息" in line):
                        break

                    # A valid data row should include at least shareholder name + numbers/dates.
                    if len(non_empty) < 4:
                        continue
                    # Filter out accidental repeated headers
                    if ("股东" in line) and ("认缴" in line) and ("实缴" in line):
                        continue

                    # Typical extracted pattern has empty placeholders:
                    # idx1:股东名称 idx2:认缴额 idx3:认缴日期 idx4:认缴方式 idx6:实缴额 idx7:实缴日期 idx8:实缴方式
                    def pick(index: int) -> str:
                        if 0 <= index < len(cells):
                            return cells[index].strip()
                        return ""

                    # fallback by compressed non-empty list
                    if len(cells) >= 9:
                        name = pick(1)
                        r_amt = pick(2)
                        r_date = pick(3)
                        r_way = pick(4)
                        p_amt = pick(6)
                        p_date = pick(7)
                        p_way = pick(8)
                    else:
                        name = non_empty[0]
                        r_amt = non_empty[1] if len(non_empty) > 1 else ""
                        r_date = non_empty[2] if len(non_empty) > 2 else ""
                        r_way = non_empty[3] if len(non_empty) > 3 else ""
                        p_amt = non_empty[4] if len(non_empty) > 4 else ""
                        p_date = non_empty[5] if len(non_empty) > 5 else ""
                        p_way = non_empty[6] if len(non_empty) > 6 else ""

                    # basic quality gate
                    if not name:
                        continue

                    rows_out.append(
                        {
                            "序号": seq,
                            "股东名称": name,
                            "认缴出资额(万元)": r_amt,
                            "认缴出资日期": r_date,
                            "认缴出资方式": r_way,
                            "实缴出资额(万元)": p_amt,
                            "实缴出资日期": p_date,
                            "实缴出资方式": p_way,
                        }
                    )
                    seq += 1

                if rows_out:
                    return rows_out
    return rows_out


def _extract_social_five_by_row_order(pdf_path: str) -> Dict[str, str]:
    """
    Fallback extractor for five social-insurance counts by table row order.
    We scan table rows and collect candidates from (label cell, value cell),
    then map first five rows to:
      养老, 失业, 医疗, 工伤, 生育
    """
    target_keys = [
        "城镇职工基本养老保险",
        "失业保险",
        "职工基本医疗保险",
        "工伤保险",
        "生育保险",
    ]
    pairs: List[Tuple[str, str]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for row in table:
                    cells = [((c or "").replace("\n", " ").strip()) for c in row]
                    if len(cells) < 4:
                        continue
                    label = cells[1].strip() if len(cells) > 1 else ""
                    value = cells[3].strip() if len(cells) > 3 else ""
                    if not label or not value:
                        continue
                    # label should not be pure numeric
                    if re.fullmatch(r"[0-9.]+", label):
                        continue
                    # value should contain numeric info
                    if not re.search(r"\d", value):
                        continue
                    pairs.append((label, value))

    if len(pairs) < 5:
        return {}

    # Take first 5 candidates as the five insurances block.
    out: Dict[str, str] = {}
    for i, k in enumerate(target_keys):
        out[k] = pairs[i][1]
    return out


def _strip_guess(s: str) -> str:
    # Keep characters; only remove leading/trailing whitespace
    return (s or "").strip().strip("：:").strip("/")


def _extract_values_by_neighbor_labels(text: str, labels: List[str]) -> Dict[str, str]:
    """
    For each label, extract the substring between this label and the next label occurrence.
    This reduces "line is concatenation of multiple fields" noise compared to single-regex capture.
    """
    # Collect all occurrences (label, pos)
    occurrences: List[Tuple[int, str]] = []
    for lab in labels:
        idx = text.find(lab)
        if idx != -1:
            occurrences.append((idx, lab))
    occurrences.sort(key=lambda x: x[0])

    out: Dict[str, str] = {}
    for i, (pos, lab) in enumerate(occurrences):
        next_pos = occurrences[i + 1][0] if i + 1 < len(occurrences) else len(text)
        raw = text[pos + len(lab) : next_pos]

        # Stop at common annual-report page footers/buttons to avoid capturing unrelated text.
        tail_stops = [
            "预览打印",
            "提交并公示",
            "返回修改",
            "提示：",
            "温馨提示",
            "站点地图",
            "业务咨询与技术支持联系方式",
            "扫描右侧二维码",
            "全国企业信用信息公示系统",
        ]
        stop_at = None
        for ts in tail_stops:
            tpos = raw.find(ts)
            if tpos != -1:
                stop_at = tpos if stop_at is None else min(stop_at, tpos)
        if stop_at is not None:
            raw = raw[:stop_at]

        raw = _strip_guess(raw)

        # Field-level cleanup to reduce PDF footer/header contamination.
        if lab == "登记机关":
            # Sometimes value and annual abnormality disclaimer are merged in PDF text.
            if "列入经营异常名录" in raw:
                raw = raw.split("列入经营异常名录", 1)[0].strip()
        if lab == "统一社会信用代码":
            # PDF may embed "注册号" before the actual code.
            if raw.startswith("注册号"):
                raw = raw.replace("注册号", "", 1).strip()
            else:
                m = re.search(r"注册号\\s*[:：]?\\s*(\\S+)", raw)
                if m:
                    raw = m.group(1).strip()

        # Prefer first line to avoid multi-field line-wrapping.
        if "\n" in raw:
            raw = raw.splitlines()[0].strip()
        # Hard cap to keep values sane; prevents huge footer chunks.
        if len(raw) > 120:
            raw = raw[:120].strip()
        out[lab] = raw
    return out


def _extract_values_from_table_kv(
    table_kv: Dict[str, str],
    labels: List[str],
    aliases: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    aliases = aliases or {}
    for lab in labels:
        candidates = [lab] + aliases.get(lab, [])
        val = None
        for cand in candidates:
            nk = _norm_key(cand)
            if nk in table_kv:
                val = table_kv[nk]
                break
            # Fuzzy fallback: cell key may contain parent labels merged together.
            for kk, vv in table_kv.items():
                if nk and (nk in kk or kk in nk):
                    val = vv
                    break
            if val is not None:
                break
        if val is not None and str(val).strip():
            out[lab] = str(val).strip()
    return out


def _clean_field_value(label: str, value: str) -> str:
    v = (value or "").strip()
    if not v:
        return v

    if label in ("地址", "企业通信地址", "注册地址"):
        for marker in ["邮政编码", "邮编"]:
            p = v.find(marker)
            if p != -1:
                v = v[:p].strip()
        return v

    if label in ("电话", "企业联系电话"):
        m = re.search(r"([0-9][0-9\\-]{5,}[0-9])", v)
        return m.group(1) if m else v

    if label in ("邮箱", "电子邮箱"):
        m = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,})", v)
        return m.group(1) if m else v

    if label in ("注册资本", "实缴资本", "认缴出资额(万元)", "实缴出资额(万元)"):
        if re.search(r"\\d+(?:\\.\\d+)?\\s*(?:万|亿)?\\s*元", v):
            return v
        return ""

    if label in (
        "逾期尚未支付合同情况",
        "是否存在《保障中小企业款项支付条例》（国务院令第728号）规定的逾期尚未支付中小企业款项的情形",
    ):
        ms = re.findall(r"(是|否)", v)
        return ms[-1] if ms else v

    return v


def _clean_field_dict(d: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in d.items():
        cv = _clean_field_value(k, v)
        if cv not in ("", "-", "—"):
            out[k] = cv
    return out


def _slice_section_text(full_text: str, start: str, ends: List[str]) -> str:
    s = full_text.find(start)
    if s == -1:
        return ""
    e = len(full_text)
    for cand in ends:
        x = full_text.find(cand, s + len(start))
        if x != -1:
            e = min(e, x)
    return full_text[s:e].strip()


def _extract_scope(text: str, start_marker: str, end_candidates: List[str]) -> Dict[str, Any]:
    section = _slice_section_text(text, start_marker, end_candidates)
    if not section:
        return {"一般项目": [], "许可项目": [], "经营范围全文": "-"}

    # Full text
    full = section

    # Heuristic split
    general = []
    license = []
    m_gen = re.search(r"一般项目[:：](.+?)(许可项目[:：])", section, flags=re.S)
    if m_gen:
        part = m_gen.group(1)
        general = [x.strip() for x in part.replace("；", ";").split(";") if x.strip()]
    m_lic = re.search(r"许可项目[:：](.+)$", section, flags=re.S)
    if m_lic:
        part = m_lic.group(1)
        # Remove trailing disclaimers if we can detect parentheses start
        part = re.split(r"（除依法|（依法|。", part)[0]
        license = [x.strip() for x in part.replace("；", ";").split(";") if x.strip()]

    full_text = _strip_guess(full)
    return {"一般项目": general, "许可项目": license, "经营范围全文": full_text}


def _stringify_for_diff(v: Any) -> str:
    if v is None:
        return ""
    placeholders = {"-", "—", "–"}
    if isinstance(v, str):
        vv = v.strip()
        return "" if vv in placeholders else str(v)
    if isinstance(v, list):
        cleaned: List[Any] = []
        for item in v:
            if item is None:
                continue
            if isinstance(item, str) and item.strip() in placeholders:
                continue
            cleaned.append(item)
        return json.dumps(cleaned, ensure_ascii=False, indent=0, sort_keys=False)
    if isinstance(v, dict):
        # For dict leaf-stringification, keep keys but normalize leaf placeholders.
        norm = {}
        for k, vv in v.items():
            if isinstance(vv, str) and vv.strip() in placeholders:
                continue
            norm[k] = vv
        return json.dumps(norm, ensure_ascii=False, indent=0, sort_keys=False)
    return str(v)


def _normalize_value_by_field(field_path: str, value: Any) -> Any:
    """
    Field-aware normalization before diff.
    """
    if isinstance(value, str):
        # Phone normalization: compare by digits only.
        if field_path.endswith("电话") or field_path.endswith("企业联系电话"):
            digits = re.sub(r"\D+", "", value)
            return digits
    return value


@dataclass
class DiffResult:
    is_same: bool
    html: str
    added: int
    removed: int


def _diff_char_html(a: str, b: str) -> Tuple[str, int, int]:
    """
    Use SequenceMatcher to mark:
    - removed chars from a as <span class="diff-del">
    - added chars from b as <span class="diff-add">
    """
    # If after normalization one side becomes empty, treat as a normal diff;
    # this is still useful for "missing vs present" detection.
    sm = SequenceMatcher(a=a, b=b)
    added = 0
    removed = 0
    out: List[str] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        chunk_a = a[i1:i2]
        chunk_b = b[j1:j2]
        if tag == "equal":
            out.append(chunk_b)
        elif tag == "delete":
            removed += (i2 - i1)
            out.append(f'<span class="diff-del">{_escape(chunk_a)}</span>')
        elif tag == "insert":
            added += (j2 - j1)
            out.append(f'<span class="diff-add">{_escape(chunk_b)}</span>')
        elif tag == "replace":
            removed += (i2 - i1)
            added += (j2 - j1)
            out.append(f'<span class="diff-del">{_escape(chunk_a)}</span>')
            out.append(f'<span class="diff-add">{_escape(chunk_b)}</span>')

    return "".join(out), added, removed


def _escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _diff_char_html_only_base(base: str, target: str) -> Tuple[str, int, int]:
    """
    Render only base side with:
    - equal chars: plain
    - delete/replace chars (base-only): diff-del
    - insert chars (target-only): output nothing
    """
    sm = SequenceMatcher(a=base, b=target)
    removed = 0
    added = 0
    out: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        chunk_base = base[i1:i2]
        chunk_target = target[j1:j2]
        if tag == "equal":
            out.append(chunk_base)
        elif tag in ("delete", "replace"):
            removed += (i2 - i1)
            out.append(f'<span class="diff-del">{_escape(chunk_base)}</span>')
        elif tag == "insert":
            added += (j2 - j1)
            # insert: base has no corresponding chars, so output nothing
            _ = chunk_target
    return "".join(out), added, removed


def _diff_char_html_only_target(base: str, target: str) -> Tuple[str, int, int]:
    """
    Render only target side with:
    - equal chars: plain
    - insert/replace chars (target-only): diff-add
    - delete chars (base-only): output nothing
    """
    sm = SequenceMatcher(a=base, b=target)
    removed = 0
    added = 0
    out: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        chunk_base = base[i1:i2]
        chunk_target = target[j1:j2]
        if tag == "equal":
            out.append(_escape(chunk_target))
        elif tag in ("insert", "replace"):
            added += (j2 - j1)
            out.append(f'<span class="diff-add">{_escape(chunk_target)}</span>')
        elif tag == "delete":
            removed += (i2 - i1)
            _ = chunk_base
    return "".join(out), added, removed


def _build_diff_block(field_path: str, json_val: Any, pdf_val: Any) -> Tuple[str, bool, int, int]:
    json_val = _normalize_value_by_field(field_path, json_val)
    pdf_val = _normalize_value_by_field(field_path, pdf_val)

    pdf_s = _stringify_for_diff(pdf_val)
    json_s = _stringify_for_diff(json_val)
    if pdf_s == json_s:
        block = f"""
          <div class="field">
            <div class="field-title"><span class="ok">✓</span> {_escape(field_path)}</div>
          </div>
        """.strip()
        return block, True, 0, 0

    left_html, added, removed = _diff_char_html_only_base(pdf_s, json_s)
    right_html, added2, removed2 = _diff_char_html_only_target(pdf_s, json_s)
    # sanity: added/removed should match from both sides
    added = max(added, added2)
    removed = max(removed, removed2)

    block = f"""
      <div class="field">
        <div class="field-title">
          <span class="bad">✗</span> {_escape(field_path)}
          <span class="meta">JSON多:{added} PDF多:{removed}</span>
        </div>
        <div class="field-body">
          <div class="side">
            <div class="side-title">PDF(基准)</div>
            <pre class="mono diffpre">{left_html}</pre>
          </div>
          <div class="side">
            <div class="side-title">JSON</div>
            <pre class="mono diffpre">{right_html}</pre>
          </div>
        </div>
      </div>
    """.strip()
    return block, False, added, removed


def _build_compare_row(
    idx: int,
    field_path: str,
    json_val: Any,
    pdf_val: Any,
) -> Tuple[str, bool]:
    """
    Build one comparison row:
    序号 | 名称 | 待公司信息(PDF) | 公示中的信息(JSON) | 是否一致
    """
    json_val = _normalize_value_by_field(field_path, json_val)
    pdf_val = _normalize_value_by_field(field_path, pdf_val)

    pdf_s = _stringify_for_diff(pdf_val)
    json_s = _stringify_for_diff(json_val)
    is_same = (pdf_s == json_s)
    status = "✅" if is_same else "❌"

    display_name = field_path
    # 按需求隐藏年报社保前缀，仅保留字段名
    display_name = re.sub(r"^年报\(\d{4}\)-社保信息\.", "", display_name)
    # 通用规则：点号前路径不显示，仅保留最后字段名
    if "." in display_name:
        display_name = display_name.split(".")[-1]

    # Only highlight char-level diffs for scope fields for better readability.
    use_highlight = ("工商-经营范围." in field_path)
    if use_highlight and not is_same:
        left_html, _, _ = _diff_char_html_only_base(pdf_s, json_s)
        right_html, _, _ = _diff_char_html_only_target(pdf_s, json_s)
    else:
        left_html = _escape(pdf_s)
        right_html = _escape(json_s)

    row = f"""
      <tr>
        <td class="col-idx">{idx}</td>
        <td class="col-name">{_escape(display_name)}</td>
        <td class="col-left">{left_html}</td>
        <td class="col-right">{right_html}</td>
        <td class="col-status">{status}</td>
      </tr>
    """.strip()
    return row, is_same


def _iter_leaf_pairs_pdf_base(field_prefix: str, json_val: Any, pdf_val: Any) -> List[Tuple[str, Any, Any]]:
    """
    Create leaf comparisons using PDF as base:
    - Only emit a field if pdf_val actually contains a non-empty value.
    - This prevents diffing unrelated JSON placeholder fields.
    """
    pairs: List[Tuple[str, Any, Any]] = []

    def is_present(v: Any) -> bool:
        if v is None:
            return False
        if isinstance(v, str):
            vv = v.strip()
            return vv not in ("", "-", "—")
        if isinstance(v, list):
            return len(v) > 0
        if isinstance(v, dict):
            return len(v.keys()) > 0
        return True

    if isinstance(pdf_val, dict) and isinstance(json_val, dict):
        for k, pv in pdf_val.items():
            if not is_present(pv):
                continue
            pairs.append((f"{field_prefix}.{k}", json_val.get(k, "-"), pv))
        return pairs

    # list / primitive: compare the whole value only if present
    if is_present(pdf_val):
        pairs.append((field_prefix, json_val, pdf_val))
    return pairs


def _iter_shareholder_pairs_pdf_base(
    field_prefix: str,
    json_rows: Any,
    pdf_rows: Any,
) -> List[Tuple[str, Any, Any]]:
    """
    Field-level compare for 股东及出资信息:
    - Use PDF rows as baseline.
    - Match JSON row by 股东名称 first, fallback to same index.
    - Emit leaf pairs like:
      年报(...)-股东及出资信息[1].股东名称
      年报(...)-股东及出资信息[1].认缴出资额(万元)
    """
    pairs: List[Tuple[str, Any, Any]] = []
    if not isinstance(pdf_rows, list):
        return pairs

    json_list = json_rows if isinstance(json_rows, list) else []

    def norm(v: Any) -> str:
        return _stringify_for_diff(v).strip()

    for idx, prow in enumerate(pdf_rows, start=1):
        if not isinstance(prow, dict):
            continue

        # Match json row
        matched = None
        p_name = norm(prow.get("股东名称", ""))
        if p_name:
            for jr in json_list:
                if isinstance(jr, dict) and norm(jr.get("股东名称", "")) == p_name:
                    matched = jr
                    break
        if matched is None and idx - 1 < len(json_list) and isinstance(json_list[idx - 1], dict):
            matched = json_list[idx - 1]
        if matched is None:
            matched = {}

        for k, pv in prow.items():
            # 序号不参与展示/比较
            if k == "序号":
                continue
            # PDF基准：仅比较PDF里有值的字段
            if _stringify_for_diff(pv).strip() in ("", "-", "—"):
                continue
            jv = matched.get(k, "-")
            # 按需求：去掉 "年报(2024)-股东及出资信息[1]." 前缀，仅保留字段名
            pairs.append((k, jv, pv))

    return pairs


def extract_pdf_fields(pdf_path: str, mapping_path: str) -> Dict[str, Any]:
    mapping = json.load(open(mapping_path, "r", encoding="utf-8"))
    text = _read_text_from_pdf(pdf_path)
    table_kv = _extract_kv_from_pdf_tables(pdf_path)

    # Basic info + contact + scope from whole text
    basic_keys = mapping["basic_info_keys"]
    contact_keys = mapping["contact_keys"]

    # 1) table-based extraction (preferred)
    basic_aliases = {
        "统一社会信用代码": ["统一社会信用代码/注册号", "统一社会信用代码注册号"],
    }
    basic_vals = _extract_values_from_table_kv(table_kv, basic_keys, aliases=basic_aliases)
    contact_vals = _extract_values_from_table_kv(table_kv, contact_keys)

    # 2) fallback to text extraction for missing keys
    if len(basic_vals) < len(basic_keys):
        fallback = _extract_values_by_neighbor_labels(text, basic_keys)
        for k, v in fallback.items():
            if k not in basic_vals and v not in ("", "-", "—"):
                basic_vals[k] = v
    if len(contact_vals) < len(contact_keys):
        fallback = _extract_values_by_neighbor_labels(text, contact_keys)
        for k, v in fallback.items():
            if k not in contact_vals and v not in ("", "-", "—"):
                contact_vals[k] = v

    basic_vals = _clean_field_dict(basic_vals)
    contact_vals = _clean_field_dict(contact_vals)

    scope_markers = mapping["scope_section_markers"]
    scope = _extract_scope(text, scope_markers["start"], scope_markers["end_candidates"])

    # Prefer explicit table fields for 一般项目 / 许可项目 when present
    scope_table = _extract_values_from_table_kv(
        table_kv,
        ["一般项目", "许可项目"],
    )
    if "一般项目" in scope_table and scope_table["一般项目"]:
        scope["一般项目"] = [x.strip() for x in scope_table["一般项目"].replace("；", ";").split(";") if x.strip()]
    if "许可项目" in scope_table and scope_table["许可项目"]:
        scope["许可项目"] = [x.strip() for x in scope_table["许可项目"].replace("；", ";").split(";") if x.strip()]

    # Year report extraction: use latest year report object keys from JSON later.
    # Here we just provide raw text sections for further parsing.
    year_obj: Dict[str, Any] = {
        "_raw_text": text
    }
    return {
        "基本信息": basic_vals,
        "联系方式": contact_vals,
        "经营范围": scope,
        "year_raw_text": year_obj["_raw_text"],
        "full_text": text,
    }


def extract_year_report_from_pdf(
    pdf_text: str,
    record_year_obj: Dict[str, Any],
    mapping_path: str,
    pdf_path: Optional[str] = None,
    table_kv: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    mapping = json.load(open(mapping_path, "r", encoding="utf-8"))
    keep_social_keys = [
        "城镇职工基本养老保险",
        "失业保险",
        "职工基本医疗保险",
        "工伤保险",
        "生育保险",
    ]

    # 按用户要求：年报保留“股东及出资信息” + 五项社保字段。
    out = {}
    if pdf_path:
        out["股东及出资信息"] = _extract_year_shareholder_rows_from_pdf_tables(pdf_path)
    else:
        out["股东及出资信息"] = []

    social_vals = _extract_values_from_table_kv(table_kv or {}, keep_social_keys)
    # fallback from text slices
    social_section = _slice_section_text(pdf_text, "社保信息", ["企业资产状况信息"])
    if social_section:
        fb_social = _extract_values_by_neighbor_labels(social_section, keep_social_keys)
        for k, v in fb_social.items():
            if k not in social_vals and v not in ("", "-", "—"):
                social_vals[k] = v

    # Fallback by row-order extraction when some of the five insurances are still missing.
    missing_social = [k for k in keep_social_keys if k not in social_vals or social_vals.get(k, "") in ("", "-", "—")]
    if missing_social and pdf_path:
        row_order_vals = _extract_social_five_by_row_order(pdf_path)
        for k in missing_social:
            if k in row_order_vals and row_order_vals[k] not in ("", "-", "—"):
                social_vals[k] = row_order_vals[k]

    out["社保信息"] = _clean_field_dict({k: v for k, v in social_vals.items() if k in keep_social_keys and v not in ("", "-", "—")})
    return out


def find_latest_year_report_key(record: Dict[str, Any]) -> str:
    keys = [k for k in record.keys() if re.match(r"^\\d{4}年度报告$", k)]
    # "latest" in JSON: SOP says year list [0] is latest and we only fetch latest report.
    # We'll use year list [0].年份 if available.
    if "年报列表" in record and record["年报列表"]:
        y = record["年报列表"][0].get("年份")
        if y:
            return f"{y}年度报告"
    return keys[0]


def compare_one_section(pdf_path: str, json_path: str, mapping_path: str) -> str:
    record = json.load(open(json_path, "r", encoding="utf-8"))
    latest_year_key = find_latest_year_report_key(record)
    latest_year = latest_year_key[:4]
    pdf_text = _read_text_from_pdf(pdf_path)
    table_kv = _extract_kv_from_pdf_tables(pdf_path)

    # Extract PDF fields
    pdf_fields = extract_pdf_fields(pdf_path, mapping_path)

    pdf_year_obj = extract_year_report_from_pdf(
        pdf_text=pdf_text,
        record_year_obj=record[latest_year_key],
        mapping_path=mapping_path,
        pdf_path=pdf_path,
        table_kv=table_kv,
    )

    # Ensure structure compare targets
    json_basic = record.get("基本信息", {})
    json_contact = record.get("联系方式", {})
    json_scope = record.get("经营范围", {})
    json_year_obj = record.get(latest_year_key, {})

    # Fields to compare:工商(基本信息/联系方式/经营范围) + 年报(基本信息/社保信息/企业资产状况信息)
    compare_rows: List[str] = []
    row_idx = 1

    def add_pairs(pairs: List[Tuple[str, Any, Any]]):
        nonlocal compare_rows, row_idx
        for fp, jv, pv in pairs:
            row_html, is_same = _build_compare_row(row_idx, fp, jv, pv)
            compare_rows.append(row_html)
            row_idx += 1

    # 工商：基本信息/联系方式/经营范围（拆成叶子字段）
    add_pairs(
        _iter_leaf_pairs_pdf_base("工商-基本信息", json_basic, pdf_fields.get("基本信息", {}))
    )
    add_pairs(
        _iter_leaf_pairs_pdf_base("工商-联系方式", json_contact, pdf_fields.get("联系方式", {}))
    )

    scope_pairs: List[Tuple[str, Any, Any]] = []
    pdf_scope = pdf_fields.get("经营范围", {})
    if isinstance(json_scope, dict) and isinstance(pdf_scope, dict):
        # 仅在 PDF 能提取到内容时比较数组/全文
        if isinstance(pdf_scope.get("一般项目"), list) and len(pdf_scope.get("一般项目", [])) > 0:
            scope_pairs.extend(
                _iter_leaf_pairs_pdf_base(
                    "工商-经营范围.一般项目",
                    json_scope.get("一般项目", []),
                    pdf_scope.get("一般项目", []),
                )
            )
        if isinstance(pdf_scope.get("许可项目"), list) and len(pdf_scope.get("许可项目", [])) > 0:
            scope_pairs.extend(
                _iter_leaf_pairs_pdf_base(
                    "工商-经营范围.许可项目",
                    json_scope.get("许可项目", []),
                    pdf_scope.get("许可项目", []),
                )
            )
        # 经营范围全文不参与比较：已按一般项目/许可项目独立比对，避免重复噪声。
    else:
        # fallback：若 pdf scope 里是 primitive 或不可解析对象，只有 present 才比
        scope_pairs.extend(
            _iter_leaf_pairs_pdf_base("工商-经营范围", json_scope, pdf_scope)
        )
    add_pairs(scope_pairs)

    # 年报：仅保留“股东及出资信息”
    add_pairs(
        _iter_shareholder_pairs_pdf_base(
            f"年报({latest_year})-股东及出资信息",
            json_year_obj.get("股东及出资信息", []),
            pdf_year_obj.get("股东及出资信息", []),
        )
    )
    add_pairs(
        _iter_leaf_pairs_pdf_base(
            f"年报({latest_year})-社保信息",
            json_year_obj.get("社保信息", {}),
            pdf_year_obj.get("社保信息", {}),
        )
    )

    company_name = record.get("企业名称", "")
    title = f"{company_name}待发布信息差异比较"
    table_html = f"""
      <table class="compare-table">
        <thead>
          <tr>
            <th>序号</th>
            <th>名称</th>
            <th>待公司信息</th>
            <th>公示中的信息</th>
            <th>是否一致</th>
          </tr>
        </thead>
        <tbody>
          {''.join(compare_rows)}
        </tbody>
      </table>
    """
    pdf_href = "file:///" + pdf_path.replace("\\", "/")
    json_href = "file:///" + json_path.replace("\\", "/")
    section = f"""
      <section class="company">
        <h2>{_escape(title)}</h2>
        <div class="meta">
          <a href="{_escape(pdf_href)}" target="_blank">PDF</a>
          &nbsp;|&nbsp;
          <a href="{_escape(json_href)}" target="_blank">JSON</a>
          <br/>比对年报: {latest_year}
        </div>
        {table_html}
      </section>
    """.strip()
    return section


def compare_one(pdf_path: str, json_path: str, mapping_path: str, output_html: str) -> None:
    section_html = compare_one_section(pdf_path=pdf_path, json_path=json_path, mapping_path=mapping_path)
    title = f"PDF vs QCC JSON Diff"
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>{_escape(title)}</title>
  <style>
    body {{ font-family: Arial, Helvetica, sans-serif; margin: 16px; }}
    .meta {{ font-size: 12px; color: #666; margin-left: 10px; }}
    .field {{ border: 1px solid #ddd; border-radius: 8px; margin: 12px 0; padding: 10px; }}
    .field-title {{ font-weight: 700; margin-bottom: 8px; display:flex; align-items:center; gap:10px; }}
    .ok {{ color: #0a7; }}
    .bad {{ color: #c00; }}
    .field-body {{ display:flex; gap: 12px; }}
    .side {{ flex: 1; }}
    .side-title {{ font-weight: 700; margin-bottom: 6px; }}
    .mono {{ white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; margin:0; }}
    .diffpre {{ background: #fafafa; padding: 8px; border-radius: 6px; border: 1px solid #eee; }}
    .diff-del {{ background: #ffecec; color: #b00; text-decoration: underline wavy #b00; }}
    .diff-add {{ background: #eaffea; color: #0a7; text-decoration: underline wavy #0a7; }}
    section.company {{ border: 1px solid #eee; border-radius: 10px; padding: 10px 12px; margin: 14px 0; }}
    table.compare-table {{ width: 100%; border-collapse: collapse; table-layout: fixed; margin-top: 10px; }}
    table.compare-table th, table.compare-table td {{ border: 1px solid #ddd; padding: 8px; vertical-align: top; }}
    table.compare-table th {{ background: #f7f7f7; text-align: left; }}
    .col-idx {{ width: 60px; text-align: center; }}
    .col-name {{ width: 260px; word-break: break-word; }}
    .col-left, .col-right {{ white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }}
    .col-status {{ width: 90px; text-align: center; font-size: 16px; }}
  </style>
</head>
<body>
  {section_html}
</body>
</html>"""

    os.makedirs(os.path.dirname(output_html) or ".", exist_ok=True)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[HTML SAVED] {output_html}")


def _safe_filename(name: str) -> str:
    out = name.strip()
    for ch in ['\\', '/', ':', '*', '?', '"', '<', '>', '|']:
        out = out.replace(ch, "_")
    return out or "compare_result"


def _resolve_output_path(output_arg: str, json_path: str) -> str:
    """
    Naming rule:
    - If output_arg empty: use reports/{公司名称}_差异比较.html
    - If output_arg is a directory: use {directory}/{公司名称}_差异比较.html
    - If output_arg endswith .html: use as-is
    """
    rec = json.load(open(json_path, "r", encoding="utf-8"))
    company_name = rec.get("企业名称", "compare_result")
    default_name = f"{_safe_filename(company_name)}_差异比较.html"

    if not output_arg:
        return os.path.join(ROOT_DIR, "cathcpage", "reports", default_name)

    out = output_arg.strip()
    if out.lower().endswith(".html"):
        return out

    # treat as directory
    return os.path.join(out, default_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--mapping", default=DEFAULT_MAPPING_PATH)
    ap.add_argument("--output", default="", help="输出HTML路径或目录；留空则按公司名称自动命名")
    args = ap.parse_args()

    output_path = _resolve_output_path(args.output, args.json)

    compare_one(
        pdf_path=args.pdf,
        json_path=args.json,
        mapping_path=args.mapping,
        output_html=output_path,
    )


if __name__ == "__main__":
    main()

