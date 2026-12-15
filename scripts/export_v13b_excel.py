"""
Combine UIE-data (published benchmarks in media_1796177192034_29d9a40c.xlsx) and verified
SeaSlice-v13b (ClosedLoopOrtho, strict best.pt) results into a styled multi-sheet Excel workbook.
Uses pure Python stdlib OOXML generation (no openpyxl/xlsxwriter dependency required).
"""
import json
import os
import shutil
import zipfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

ROOT = r"C:\Users\Zhingcheng Zhang\Desktop\SeaSlice"
XLSX_SRC = r"C:\Users\Zhingcheng Zhang\.gemini\antigravity\brain\1900d368-4a20-4fb5-b750-278de88f81e1\.user_uploaded\media_1796177192034_29d9a40c.xlsx"
OUT_PATHS = [
    r"C:\Users\Zhingcheng Zhang\Desktop\UIE-NoIdea\UIE-data_with_SeaSlice_v13b.xlsx",
    os.path.join(ROOT, "outputs", "UIE-data_with_SeaSlice_v13b.xlsx"),
]


def _col_letter(idx: int) -> str:
    s = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        s = chr(65 + rem) + s
    return s


def _num_or_none(s):
    if s is None:
        return None
    s = str(s).strip()
    if not s or s.endswith("v"):
        return None
    if s.endswith("M") and len(s) > 1:
        try:
            return float(s[:-1]) * 1e6
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def read_uie_data():
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(XLSX_SRC) as z:
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("s:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))

        def read_rows(sname):
            root = ET.fromstring(z.read(sname))
            rows = []
            for r in root.findall(".//s:row", ns):
                vals = []
                for c in r.findall("s:c", ns):
                    t = c.attrib.get("t")
                    v = c.find("s:v", ns)
                    if v is None:
                        vals.append("")
                    elif t == "s":
                        vals.append(ss[int(v.text)])
                    else:
                        vals.append(v.text)
                rows.append(vals)
            return rows

        s1 = read_rows("xl/worksheets/sheet1.xml")
        s2 = read_rows("xl/worksheets/sheet2.xml")
        s4 = read_rows("xl/worksheets/sheet4.xml")
        s5 = read_rows("xl/worksheets/sheet5.xml")
        s6 = read_rows("xl/worksheets/sheet6.xml")

    paired_rows = {}
    for r in s1[2:12]:
        name = r[0].strip()
        paired_rows[name] = [_num_or_none(r[i]) if i < len(r) else None for i in range(1, 20)]

    unpaired_rows = {}
    for r in s2[2:12]:
        name = r[0].strip()
        unpaired_rows[name] = [_num_or_none(r[i]) if i < len(r) else None for i in range(1, 11)]

    eff_rows = {}
    for r in s4[1:11]:
        name = r[0].strip()
        eff_rows[name] = [
            _num_or_none(r[1]),
            _num_or_none(r[2]) / 1e9 if _num_or_none(r[2]) is not None else None,
            _num_or_none(r[3]),
        ]

    det_rows = [(r[0].strip(), [_num_or_none(x) for x in r[1:5]]) for r in s5[1:12]]
    kp_rows = [(r[0].strip(), _num_or_none(r[1])) for r in s6[1:12]]
    return paired_rows, unpaired_rows, eff_rows, det_rows, kp_rows


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_v12():
    """Loads SeaSlice-v13b (FastClosedLoopOrtho) results (name kept for template compatibility)."""
    d = os.path.join(ROOT, "outputs", "versions", "v13b_fast_closedloop_ortho")
    ev_uieb = _load_json(os.path.join(d, "eval_uieb.json"))
    ev_uieb_tta = _load_json(os.path.join(d, "eval_uieb_tta.json"))
    ev_lsui = _load_json(os.path.join(d, "eval_lsui.json"))
    ev_ufo = _load_json(os.path.join(d, "eval_ufo.json"))
    ev_es = _load_json(os.path.join(d, "eval_euvp_s.json"))
    ev_ed = _load_json(os.path.join(d, "eval_euvp_d.json"))
    sc_wwe = _load_json(os.path.join(d, "scorecard_vs_wwe.json"))
    ds_res = _load_json(os.path.join(d, "downstream", "downstream_results.json"))
    sb = _load_json(os.path.join(ROOT, "outputs", "speed_benchmark.json"))
    ca = _load_json(os.path.join(ROOT, "outputs", "controllability_audit.json"))

    sr = next(r for r in sb if r["name"] == "v13-FastClosedLoopOrtho")
    cr = next(r for r in ca["results"] if r["label"] == "v13b_fast_closedloop_ortho")

    p_uieb = ev_uieb["paired"]["uieb"]
    p_lsui = ev_lsui["paired"]["lsui"]
    p_ufo = ev_ufo["paired"]["ufo"]
    p_es = ev_es["paired"]["euvp_s"]
    p_ed = ev_ed["paired"]["euvp_d"]
    u_ch60 = ev_uieb["unpaired"]["ch60"]
    u_u45 = ev_uieb["unpaired"]["u45"]

    paired_v12 = [
        p_uieb["ssim"], p_uieb["psnr"], p_uieb["mse"],
        p_lsui["ssim"], p_lsui["psnr"], p_lsui["mse"],
        p_ufo["ssim"], p_ufo["psnr"], p_ufo["mse"],
        p_es["ssim"], p_es["psnr"], p_es["mse"], p_es["uiqm"], p_es["uciqe"],
        p_ed["ssim"], p_ed["psnr"], p_ed["mse"], p_ed["uiqm"], p_ed["uciqe"],
    ]
    unpaired_v12 = [
        u_ch60["uciqe"], u_ch60["niqe"], None, u_ch60["entropy"], u_ch60["uiqm"],
        u_u45["uciqe"], u_u45["niqe"], None, u_u45["entropy"], u_u45["uiqm"],
    ]
    eff_v12 = [
        int(sr["params"]),
        round(float(sr["macs_256_G"]) * 2.0, 4),
        round(float(sr["resolutions"]["fp32"]["256x256"]["ms"]) / 1000.0, 6),
    ]
    return {
        "paired": paired_v12,
        "unpaired": unpaired_v12,
        "eff": eff_v12,
        "scorecard": sc_wwe,
        "speed": sr,
        "ctrl": cr,
        "ev_uieb": ev_uieb,
        "ev_uieb_tta": ev_uieb_tta,
        "downstream": ds_res,
    }


# Style indices in styles.xml:
# 0: Default
# 1: Title banner (bold 12pt dark navy, light blue fill)
# 2: Group header (bold 10pt white on navy #1F4E78, centered)
# 3: Col header (bold 10pt black on #D9E1F2, centered, thin border)
# 4: Model name default (left, thin border)
# 5: Model name Ours (bold, #E2EFDA fill, left, thin border)
# 6: Model name MambaCue ref (italic gray #595959, #F2F2F2 fill)
# 7..10: Numeric 4dp (normal, bold_red #1, bold_blue #2, Ours fill #E2EFDA)
# 11..14: Numeric 2dp (normal, bold_red #1, bold_blue #2, Ours fill #E2EFDA)
# 15..18: Integer #,##0 (normal, bold_red #1, bold_blue #2, Ours fill #E2EFDA)
# 19..22: Numeric 3dp (normal, bold_red #1, bold_blue #2, Ours fill #E2EFDA)
# 23: Ours 4dp bold_red (#1 + Ours fill)
# 24: Ours 4dp bold_blue (#2 + Ours fill)
# 25: Ours 2dp bold_red
# 26: Ours 2dp bold_blue
# 27: Ours Int bold_red
# 28: Ours Int bold_blue
# 29: Text center / Win green (#E2EFDA bold dark green #274E13)
# 30: Text center / Loss soft red (#FCE4D6 dark red #9C0006)
# 31: Text center normal / dash
# 32: Note / footnote italic small
# 33: MambaCue ref numeric 4dp
# 34: MambaCue ref numeric 2dp
# 35: MambaCue ref int

def build_styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="3">
    <numFmt numFmtId="164" formatCode="0.0000"/>
    <numFmt numFmtId="165" formatCode="0.00"/>
    <numFmt numFmtId="166" formatCode="0.000"/>
  </numFmts>
  <fonts count="10">
    <font><sz val="10"/><name val="Calibri"/></font>
    <font><b/><sz val="12"/><color rgb="FF1F4E78"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FF000000"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FFC00000"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FF0070C0"/><name val="Calibri"/></font>
    <font><i/><sz val="10"/><color rgb="FF595959"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FF274E13"/><name val="Calibri"/></font>
    <font><sz val="10"/><color rgb="FF9C0006"/><name val="Calibri"/></font>
    <font><i/><sz val="9"/><color rgb="FF595959"/><name val="Calibri"/></font>
  </fonts>
  <fills count="7">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFE2EFDA"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFF2F2F2"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFFCE4D6"/></patternFill></fill>
  </fills>
  <borders count="2">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFD9D9D9"/></left>
      <right style="thin"><color rgb="FFD9D9D9"/></right>
      <top style="thin"><color rgb="FFD9D9D9"/></top>
      <bottom style="thin"><color rgb="FFD9D9D9"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="36">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>
    <xf numFmtId="0" fontId="2" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="0" fontId="3" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>
    <xf numFmtId="0" fontId="3" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>
    <xf numFmtId="0" fontId="6" fillId="5" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>

    <xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="164" fontId="4" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="164" fontId="5" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="164" fontId="3" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>

    <xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="165" fontId="4" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="165" fontId="5" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="165" fontId="3" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>

    <xf numFmtId="3" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="3" fontId="4" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="3" fontId="5" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="3" fontId="3" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>

    <xf numFmtId="166" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="166" fontId="4" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="166" fontId="5" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="166" fontId="3" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>

    <xf numFmtId="164" fontId="4" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="164" fontId="5" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="165" fontId="4" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="165" fontId="5" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="3" fontId="4" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="3" fontId="5" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>

    <xf numFmtId="0" fontId="7" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="0" fontId="8" fillId="6" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="0" fontId="9" fillId="0" borderId="0" xfId="0" applyFont="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>

    <xf numFmtId="164" fontId="6" fillId="5" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="165" fontId="6" fillId="5" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="3" fontId="6" fillId="5" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
  </cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


class SheetBuilder:
    def __init__(self, name: str, freeze_row: int = 0, freeze_col: int = 0):
        self.name = name
        self.freeze_row = freeze_row
        self.freeze_col = freeze_col
        self.cells = {}  # (r, c) -> (val, style_idx)
        self.merges = []  # (r1, c1, r2, c2)
        self.col_widths = {}

    def set(self, r: int, c: int, val, style: int = 0):
        self.cells[(r, c)] = (val, style)
        s = str(val) if val is not None else ""
        if isinstance(val, float):
            s = f"{val:.4f}"
        elif isinstance(val, int):
            s = f"{val:,}"
        # Skip merged wide titles when computing column widths
        self.col_widths[c] = max(self.col_widths.get(c, 8), min(42, len(s) + 3))

    def set_merged(self, r1: int, c1: int, r2: int, c2: int, val, style: int):
        self.cells[(r1, c1)] = (val, style)
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                if (r, c) != (r1, c1):
                    self.cells[(r, c)] = ("", style)
        self.merges.append((r1, c1, r2, c2))

    def to_xml(self, strings_map: dict, strings_list: list, ref_counter: list, is_first: bool = False) -> str:
        def intern(txt: str) -> int:
            ref_counter[0] += 1
            if txt not in strings_map:
                strings_map[txt] = len(strings_list)
                strings_list.append(txt)
            return strings_map[txt]

        max_r = max((r for r, _ in self.cells), default=1)
        lines = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        ]
        tab_attr = ' tabSelected="1"' if is_first else ""
        if self.freeze_row > 0 or self.freeze_col > 0:
            tl = f"{_col_letter(self.freeze_col + 1)}{self.freeze_row + 1}"
            lines.append(
                f'<sheetViews><sheetView{tab_attr} workbookViewId="0"><pane xSplit="{self.freeze_col}" ySplit="{self.freeze_row}" '
                f'topLeftCell="{tl}" activePane="bottomRight" state="frozen"/></sheetView></sheetViews>'
            )
        elif is_first:
            lines.append('<sheetViews><sheetView tabSelected="1" workbookViewId="0"/></sheetViews>')
        if self.col_widths:
            lines.append("<cols>")
            for c in sorted(self.col_widths):
                w = max(9.5, float(self.col_widths[c]))
                lines.append(f'<col min="{c}" max="{c}" width="{w:.1f}" customWidth="1"/>')
            lines.append("</cols>")
        lines.append("<sheetData>")
        for r in range(1, max_r + 1):
            row_cols = sorted(c for rr, c in self.cells if rr == r)
            if not row_cols:
                continue
            ht = ' ht="22" customHeight="1"' if r <= 3 else ' ht="18" customHeight="1"'
            lines.append(f'<row r="{r}"{ht}>')
            for c in row_cols:
                val, st = self.cells[(r, c)]
                ref = f"{_col_letter(c)}{r}"
                if val is None or val == "":
                    lines.append(f'<c r="{ref}" s="{st}"/>')
                elif isinstance(val, (int, float)) and not isinstance(val, bool):
                    lines.append(f'<c r="{ref}" s="{st}"><v>{val}</v></c>')
                else:
                    sid = intern(str(val))
                    lines.append(f'<c r="{ref}" t="s" s="{st}"><v>{sid}</v></c>')
            lines.append("</row>")
        lines.append("</sheetData>")
        if self.merges:
            lines.append(f'<mergeCells count="{len(self.merges)}">')
            for r1, c1, r2, c2 in self.merges:
                lines.append(f'<mergeCell ref="{_col_letter(c1)}{r1}:{_col_letter(c2)}{r2}"/>')
            lines.append("</mergeCells>")
        lines.append("</worksheet>")
        return "".join(lines)


def _rank_top2(values, higher: bool, outlier_cap: float = None):
    """Return (top1_indices_set, top2_indices_set) over list of floats/None."""
    valid = []
    for idx, v in enumerate(values):
        if v is None:
            continue
        if outlier_cap is not None and v > outlier_cap:
            continue
        valid.append((idx, v))
    if not valid:
        return set(), set()
    uniq = sorted({v for _, v in valid}, reverse=higher)
    b1 = uniq[0]
    b2 = uniq[1] if len(uniq) > 1 else None
    s1 = {i for i, v in valid if abs(v - b1) < 1e-12}
    s2 = {i for i, v in valid if b2 is not None and abs(v - b2) < 1e-12}
    return s1, s2


def _fmt_style(fmt_kind: str, is_ours: bool, is_ref: bool, is_b1: bool, is_b2: bool) -> int:
    if is_ref:
        return {"4dp": 33, "2dp": 34, "int": 35, "3dp": 33}[fmt_kind]
    if is_ours:
        if is_b1 and fmt_kind in ("4dp", "2dp", "int"):
            return {"4dp": 23, "2dp": 25, "int": 27}[fmt_kind]
        if is_b2 and fmt_kind in ("4dp", "2dp", "int"):
            return {"4dp": 24, "2dp": 26, "int": 28}[fmt_kind]
        return {"4dp": 10, "2dp": 14, "int": 18, "3dp": 22}[fmt_kind]
    if is_b1:
        return {"4dp": 8, "2dp": 12, "int": 16, "3dp": 20}[fmt_kind]
    if is_b2:
        return {"4dp": 9, "2dp": 13, "int": 17, "3dp": 21}[fmt_kind]
    return {"4dp": 7, "2dp": 11, "int": 15, "3dp": 19}[fmt_kind]


def main():
    paired_base, unpaired_base, eff_base, det_rows, kp_rows = read_uie_data()
    v12 = load_v12()

    published_order = [
        "WWE-UIE(WACV-2026)",
        "Phaseformer(WACV-2025)",
        "AquaClarity(TCE-2026)",
        "CCL-Net(TMM-2025)",
        "CDF-UIE（TGRS-2025)",
        "FDCE-Net(TCVST-2025)",
        "SS-UIE(AAAI-2025)",
        "SFG-Net （ICASSP-2024)",
        "WaterNet(TIP-2020)",
    ]
    # Normalize slight Unicode paren spacing when reading keys
    def find_key(d, target):
        if target in d:
            return target
        t_norm = target.replace("（", "(").replace(" ", "")
        for k in d:
            if k.replace("（", "(").replace(" ", "") == t_norm:
                return k
        raise KeyError(target)

    comp_models = []
    for pname in published_order:
        comp_models.append((pname, "pub"))
    comp_models.append(("SeaSlice-v13b (Ours)", "ours"))
    mamba_key = find_key(paired_base, "MambaCue（Ours）")

    # ------------------------------------------------------------------
    # Sheet 1: Paired_Benchmarks
    # ------------------------------------------------------------------
    s1 = SheetBuilder("Paired_Benchmarks", freeze_row=3, freeze_col=1)
    s1.set_merged(1, 1, 1, 20, "Paired Underwater Benchmarks (Strict Single-Dataset Training): UIE-data Published Models vs SeaSlice-v13b (Ours)", 1)
    s1.set_merged(2, 1, 3, 1, "Model", 2)
    groups = [
        (2, 4, "UIEB (n=89)"),
        (5, 7, "LSUI (n=428)"),
        (8, 10, "UFO-120 (n=120)"),
        (11, 15, "EUVP-s (n=219)"),
        (16, 20, "EUVP-d (n=555)"),
    ]
    for c1, c2, gname in groups:
        s1.set_merged(2, c1, 2, c2, gname, 2)
    p_cols = [
        ("SSIM↑", True, "4dp", None), ("PSNR↑", True, "4dp", None), ("MSE↓", False, "2dp", None),
        ("SSIM↑", True, "4dp", None), ("PSNR↑", True, "4dp", None), ("MSE↓", False, "2dp", None),
        ("SSIM↑", True, "4dp", None), ("PSNR↑", True, "4dp", None), ("MSE↓", False, "2dp", None),
        ("SSIM↑", True, "4dp", None), ("PSNR↑", True, "4dp", None), ("MSE↓", False, "2dp", None), ("UIQM↑", True, "4dp", None), ("UCIQE↑", True, "4dp", 1.0),
        ("SSIM↑", True, "4dp", None), ("PSNR↑", True, "4dp", None), ("MSE↓", False, "2dp", None), ("UIQM↑", True, "4dp", None), ("UCIQE↑", True, "4dp", 1.0),
    ]
    for idx, (cname, _, _, _) in enumerate(p_cols, start=2):
        s1.set(3, idx, cname, 3)

    p_matrix = []
    for mname, kind in comp_models:
        vals = v12["paired"] if kind == "ours" else paired_base[find_key(paired_base, mname)]
        p_matrix.append((mname.replace("（", "(").replace(" ", " "), kind, vals))

    p_ranks = []
    for ci, (_, higher, _, cap) in enumerate(p_cols):
        col_vals = [row[2][ci] for row in p_matrix]
        p_ranks.append(_rank_top2(col_vals, higher, outlier_cap=cap))

    for ri, (mname, kind, vals) in enumerate(p_matrix, start=4):
        is_ours = kind == "ours"
        s1.set(ri, 1, mname, 5 if is_ours else 4)
        for ci, v in enumerate(vals):
            b1, b2 = p_ranks[ci]
            row_idx = ri - 4
            fmt = p_cols[ci][2]
            if v is None:
                s1.set(ri, ci + 2, "—", 31)
            else:
                st = _fmt_style(fmt, is_ours, False, row_idx in b1, row_idx in b2)
                s1.set(ri, ci + 2, round(v, 4) if fmt == "4dp" else round(v, 2), st)

    # Reference MambaCue row
    ref_r = 4 + len(p_matrix) + 1
    s1.set(ref_r, 1, "MambaCue (Unpublished manuscript ref)", 6)
    m_pvals = paired_base[mamba_key]
    for ci, v in enumerate(m_pvals):
        fmt = p_cols[ci][2]
        st = _fmt_style(fmt, False, True, False, False)
        s1.set(ref_r, ci + 2, "—" if v is None else (round(v, 4) if fmt == "4dp" else round(v, 2)), st)
    s1.set_merged(ref_r + 2, 1, ref_r + 2, 20, "Notes: Red bold = #1 and Blue bold = #2 strictly among the 9 published baselines + SeaSlice-v13b (Ours). FDCE-Net UCIQE (27.62 / 27.97) retained verbatim from UIE-data and excluded from >1.0 UCIQE ranking.", 32)
    s1.col_widths[1] = 36

    # ------------------------------------------------------------------
    # Sheet 2: Unpaired_C60_U45
    # ------------------------------------------------------------------
    s2 = SheetBuilder("Unpaired_C60_U45", freeze_row=3, freeze_col=1)
    s2.set_merged(1, 1, 1, 11, "Unpaired Underwater Benchmarks (CH60/C60 & U45): UIE-data Published Models vs SeaSlice-v13b (Ours)", 1)
    s2.set_merged(2, 1, 3, 1, "Model", 2)
    s2.set_merged(2, 2, 2, 6, "CH60 / C60 (n=60)", 2)
    s2.set_merged(2, 7, 2, 11, "U45 (n=45)", 2)
    u_cols = [
        ("UCIQE↑", True, "4dp"), ("NIQE↓", False, "4dp"), ("Uranker↑", True, "4dp"), ("Entropy↑", True, "4dp"), ("UIQM↑", True, "4dp"),
        ("UCIQE↑", True, "4dp"), ("NIQE↓", False, "4dp"), ("Uranker↑", True, "4dp"), ("Entropy↑", True, "4dp"), ("UIQM↑", True, "4dp"),
    ]
    for idx, (cname, _, _) in enumerate(u_cols, start=2):
        s2.set(3, idx, cname, 3)

    u_matrix = []
    for mname, kind in comp_models:
        vals = v12["unpaired"] if kind == "ours" else unpaired_base[find_key(unpaired_base, mname)]
        u_matrix.append((mname.replace("（", "("), kind, vals))
    u_ranks = [_rank_top2([row[2][ci] for row in u_matrix], u_cols[ci][1]) for ci in range(len(u_cols))]

    for ri, (mname, kind, vals) in enumerate(u_matrix, start=4):
        is_ours = kind == "ours"
        s2.set(ri, 1, mname, 5 if is_ours else 4)
        for ci, v in enumerate(vals):
            b1, b2 = u_ranks[ci]
            row_idx = ri - 4
            if v is None:
                s2.set(ri, ci + 2, "—", 31)
            else:
                st = _fmt_style("4dp", is_ours, False, row_idx in b1, row_idx in b2)
                s2.set(ri, ci + 2, round(v, 4), st)

    ref_r2 = 4 + len(u_matrix) + 1
    s2.set(ref_r2, 1, "MambaCue (Unpublished manuscript ref)", 6)
    for ci, v in enumerate(unpaired_base[find_key(unpaired_base, "MambaCue（Ours）")]):
        s2.set(ref_r2, ci + 2, "—" if v is None else round(v, 4), _fmt_style("4dp", False, True, False, False))
    s2.set_merged(ref_r2 + 2, 1, ref_r2 + 2, 11, "Notes: SeaSlice-v13b unpaired metrics evaluated from strict uieb/best.pt (no-TTA). Uranker was not measured in SeaSlice-v13b and is left blank ('—').", 32)
    s2.col_widths[1] = 36

    # ------------------------------------------------------------------
    # Sheet 3: Efficiency
    # ------------------------------------------------------------------
    s3 = SheetBuilder("Efficiency", freeze_row=2, freeze_col=1)
    s3.set_merged(1, 1, 1, 7, "Model Complexity & Inference Latency @ 256x256 fp32 (Sheet 4 Canonical + SeaSlice-v13b)", 1)
    e_headers = ["Model", "Params↓", "Params (K)↓", "FLOPs (G)↓", "Runtime (s/img)↓", "Runtime (ms/img)↓", "Notes / High-Res Memory"]
    for idx, h in enumerate(e_headers, start=1):
        s3.set(2, idx, h, 3)

    e_matrix = []
    notes_map = {
        "SeaSlice-v13b (Ours)": "1080p fp16: 351.7 ms (1408 MB); standalone 4K fp16 5549.6 MB / fp32 7163 MB (no OOM); ORL=4e-6, PTR_sub=1.0000",
        "WWE-UIE(WACV-2026)": "Primary published lightweight baseline from UIE-data Sheet 4",
    }
    for mname, kind in comp_models:
        vals = v12["eff"] if kind == "ours" else eff_base[find_key(eff_base, mname)]
        # [params, flops_g, sec]
        expanded = [int(round(vals[0])), round(vals[0] / 1e3, 2), round(vals[1], 4), round(vals[2], 6), round(vals[2] * 1000.0, 2)]
        e_matrix.append((mname.replace("（", "("), kind, expanded))

    e_specs = [(False, "int"), (False, "2dp"), (False, "4dp"), (False, "4dp"), (False, "2dp")]
    e_ranks = [_rank_top2([row[2][ci] for row in e_matrix], e_specs[ci][0]) for ci in range(5)]

    for ri, (mname, kind, vals) in enumerate(e_matrix, start=3):
        is_ours = kind == "ours"
        s3.set(ri, 1, mname, 5 if is_ours else 4)
        for ci, v in enumerate(vals):
            b1, b2 = e_ranks[ci]
            row_idx = ri - 3
            fmt = e_specs[ci][1]
            st = _fmt_style(fmt, is_ours, False, row_idx in b1, row_idx in b2)
            s3.set(ri, ci + 2, v, st)
        s3.set(ri, 7, notes_map.get(mname, ""), 5 if is_ours else 4)

    ref_r3 = 3 + len(e_matrix) + 1
    m_eff = eff_base[find_key(eff_base, "MambaCue（Ours）")]
    s3.set(ref_r3, 1, "MambaCue (Unpublished manuscript ref)", 6)
    s3.set(ref_r3, 2, int(round(m_eff[0])), 35)
    s3.set(ref_r3, 3, round(m_eff[0] / 1e3, 2), 34)
    s3.set(ref_r3, 4, round(m_eff[1], 4), 33)
    s3.set(ref_r3, 5, round(m_eff[2], 6), 33)
    s3.set(ref_r3, 6, round(m_eff[2] * 1000.0, 2), 34)
    s3.set(ref_r3, 7, "Measured Sheet 4 values (unrounded)", 6)
    s3.col_widths[1] = 36
    s3.col_widths[7] = 68

    # ------------------------------------------------------------------
    # Sheet 4: v13b_Summary_Scorecard
    # ------------------------------------------------------------------
    s4 = SheetBuilder("v13b_Summary_Scorecard", freeze_row=2, freeze_col=1)
    s4.set_merged(1, 1, 1, 9, "SeaSlice-v13b (ClosedLoopOrtho) Scorecard vs Published Baselines & WWE-UIE (WACV-2026)", 1)

    # Table A: Win rates vs all 9 published baselines
    s4.set_merged(2, 1, 2, 6, "Table A: SeaSlice-v13b (296.7K Params) Win Rate vs Each Published Baseline", 2)
    a_headers = ["Published Baseline", "Total Wins / Metrics", "Win Rate", "ex-UIQM Wins / Metrics", "ex-UIQM Win Rate", "Baseline Params / v13b Params"]
    for idx, h in enumerate(a_headers, start=1):
        s4.set(3, idx, h, 3)

    vs_pub = v12["scorecard"]["vs_all_published"]
    r_cur = 4
    for pname in published_order:
        norm_key = find_key(vs_pub, pname)
        rec = vs_pub[norm_key]
        p_params = eff_base[find_key(eff_base, pname)][0]
        ratio = round(p_params / v12["eff"][0], 2)
        is_wwe = norm_key.startswith("WWE-UIE")
        s4.set(r_cur, 1, norm_key, 5 if is_wwe else 4)
        s4.set(r_cur, 2, f"{rec['wins']} / {rec['total']}", 29 if rec["win_rate"] >= 0.7 else 31)
        s4.set(r_cur, 3, f"{rec['win_rate']*100:.1f}%", 29 if rec["win_rate"] >= 0.7 else 31)
        s4.set(r_cur, 4, f"{rec['wins_ex_uiqm']} / {rec['total_ex_uiqm']}", 29 if rec["win_rate_ex_uiqm"] >= 0.7 else 31)
        s4.set(r_cur, 5, f"{rec['win_rate_ex_uiqm']*100:.1f}%", 29 if rec["win_rate_ex_uiqm"] >= 0.7 else 31)
        s4.set(r_cur, 6, f"{ratio:.2f}x", 31)
        r_cur += 1

    # Table B: 30-metric breakdown vs WWE-UIE + rank among 10 published-comparable models
    r_cur += 1
    s4.set_merged(r_cur, 1, r_cur, 9, "Table B: Detailed 30-Metric Comparison — SeaSlice-v13b vs WWE-UIE (WACV-2026) & Rank (/10 Published+v13b)", 2)
    r_cur += 1
    b_headers = ["Dataset", "Metric", "Better", "SeaSlice-v13b (Ours)", "WWE-UIE (WACV-2026)", "Delta (v13b - WWE)", "Result vs WWE", "v13b Rank (/10)", "Best Among 9 Published"]
    for idx, h in enumerate(b_headers, start=1):
        s4.set(r_cur, idx, h, 3)
    r_cur += 1

    # Build lookup map from (ds, metric) -> list of (model_name, val)
    key_col_map = {
        ("UIEB", "SSIM"): ("p", 0, True), ("UIEB", "PSNR"): ("p", 1, True), ("UIEB", "MSE"): ("p", 2, False),
        ("LSUI", "SSIM"): ("p", 3, True), ("LSUI", "PSNR"): ("p", 4, True), ("LSUI", "MSE"): ("p", 5, False),
        ("UFO", "SSIM"): ("p", 6, True), ("UFO", "PSNR"): ("p", 7, True), ("UFO", "MSE"): ("p", 8, False),
        ("EUVP_S", "SSIM"): ("p", 9, True), ("EUVP_S", "PSNR"): ("p", 10, True), ("EUVP_S", "MSE"): ("p", 11, False),
        ("EUVP_S", "UIQM"): ("p", 12, True), ("EUVP_S", "UCIQE"): ("p", 13, True),
        ("EUVP_D", "SSIM"): ("p", 14, True), ("EUVP_D", "PSNR"): ("p", 15, True), ("EUVP_D", "MSE"): ("p", 16, False),
        ("EUVP_D", "UIQM"): ("p", 17, True), ("EUVP_D", "UCIQE"): ("p", 18, True),
        ("CH60", "UCIQE"): ("u", 0, True), ("CH60", "NIQE"): ("u", 1, False), ("CH60", "Entropy"): ("u", 3, True), ("CH60", "UIQM"): ("u", 4, True),
        ("U45", "UCIQE"): ("u", 5, True), ("U45", "NIQE"): ("u", 6, False), ("U45", "Entropy"): ("u", 8, True), ("U45", "UIQM"): ("u", 9, True),
        ("EFF", "Params"): ("e", 0, False), ("EFF", "FLOPs(G=2xMACs)"): ("e", 1, False), ("EFF", "Runtime(s/img@256fp32)"): ("e", 2, False),
    }

    for ds, metric, val, ref, higher, status in v12["scorecard"]["checks"]:
        kind, cidx, _ = key_col_map[(ds, metric)]
        cap = 1.0 if metric == "UCIQE" else None
        pub_vals = []
        for pname in published_order:
            src = paired_base if kind == "p" else (unpaired_base if kind == "u" else eff_base)
            pv = src[find_key(src, pname)][cidx]
            if pv is not None and not (cap is not None and pv > cap):
                pub_vals.append((pname.replace("（", "("), pv))
        better_count = sum(1 for _, pv in pub_vals if ((pv > val) if higher else (pv < val)))
        rank = 1 + better_count
        best_pub_name, best_pub_val = (max if higher else min)(pub_vals, key=lambda x: x[1])

        s4.set(r_cur, 1, ds, 4)
        s4.set(r_cur, 2, metric, 4)
        s4.set(r_cur, 3, "Higher ↑" if higher else "Lower ↓", 31)
        fmt = "int" if metric == "Params" else ("2dp" if metric == "MSE" else "4dp")
        s4.set(r_cur, 4, round(val, 4) if isinstance(val, float) else val, _fmt_style(fmt, True, False, rank == 1, rank == 2))
        s4.set(r_cur, 5, round(ref, 4) if isinstance(ref, float) else ref, _fmt_style(fmt, False, False, False, False))
        delta = val - ref
        s4.set(r_cur, 6, round(delta, 4) if isinstance(delta, float) else int(round(delta)), _fmt_style(fmt, False, False, False, False))
        s4.set(r_cur, 7, status, 29 if status == "WIN" else 30)
        s4.set(r_cur, 8, f"#{rank} / {len(pub_vals)+1}", 29 if rank <= 2 else 31)
        b_str = f"{best_pub_name}: {best_pub_val:,}" if metric == "Params" else f"{best_pub_name}: {best_pub_val:.4f}"
        s4.set(r_cur, 9, b_str, 4)
        r_cur += 1

    # Table C: Mechanistic Controllability & Unseen TTA Gains
    r_cur += 1
    s4.set_merged(r_cur, 1, r_cur, 9, "Table C: SeaSlice-v13b Unique Mechanistic Capabilities (Zero Optical Hijacking, Unseen TTA & 4K Footprint)", 2)
    r_cur += 1
    c_items = [
        ("Optical Residual Leakage (ORL ↓)", f"{v12['ctrl']['orl_mean']:.6f}", "vs v12 0.014851 / v10 0.9233 / v4b 0.8458 (>3700x lower than v12)"),
        ("Physics Transmission Ratio (PTR_sub → 1.0)", f"{v12['ctrl']['ptr_sub_mean']:.6f}", "Exact Stage-1 subspace controllability [0.9995, 1.0005]"),
        ("Raw Physics Transmission Ratio (PTR_raw → 1.0)", f"{v12['ctrl']['ptr_raw_mean']:.6f}", "Near-unit end-to-end 9-scalar optical steerability"),
        ("Zero-Shot Cross-Domain Stage-1 TTA Gains (from uieb/best.pt)", "4 / 4 unseen paired sets improved",
         f"LSUI +{v12['ev_uieb_tta']['paired']['lsui']['psnr'] - v12['ev_uieb']['paired']['lsui']['psnr']:.4f} dB, "
         f"UFO +{v12['ev_uieb_tta']['paired']['ufo']['psnr'] - v12['ev_uieb']['paired']['ufo']['psnr']:.4f} dB, "
         f"EUVP-s +{v12['ev_uieb_tta']['paired']['euvp_s']['psnr'] - v12['ev_uieb']['paired']['euvp_s']['psnr']:.4f} dB, "
         f"EUVP-d +{v12['ev_uieb_tta']['paired']['euvp_d']['psnr'] - v12['ev_uieb']['paired']['euvp_d']['psnr']:.4f} dB"),
        ("4K UHD (3840x2160) Inference (standalone)", "fp16 5549.6 MB / fp32 7163 MB", "Runs 4K natively on 8GB laptop GPU without OOM"),
    ]
    for k, val_s, note_s in c_items:
        s4.set_merged(r_cur, 1, r_cur, 3, k, 4)
        s4.set_merged(r_cur, 4, r_cur, 5, val_s, 29)
        s4.set_merged(r_cur, 6, r_cur, 9, note_s, 4)
        r_cur += 1

    # ------------------------------------------------------------------
    # Sheet 5: Downstream_UIE_Ref (Sheets 5 & 6 verbatim from UIE-data)
    # ------------------------------------------------------------------
    s5 = SheetBuilder("Downstream_Tasks", freeze_row=3, freeze_col=1)
    dsr = v12["downstream"]
    s5.set_merged(1, 1, 1, 7, "Downstream Tasks: UIE-data Reference (Sheets 5 & 6) + SeaSlice-v13b Local Validation (uieb/best.pt, fp32, no-TTA)", 1)
    s5.set_merged(2, 1, 2, 5, "Object Detection — UIE-data Reference (Sheet 5)", 2)
    s5.set_merged(2, 6, 2, 7, "SIFT Keypoints — UIE-data Reference (Sheet 6)", 2)
    for idx, h in enumerate(["Model", "Precision↑", "Recall↑", "mAP50↑", "mAP50:95↑", "Model", "Keypoints↑"], start=1):
        s5.set(3, idx, h, 3)
    for ri in range(max(len(det_rows), len(kp_rows))):
        rr = ri + 4
        if ri < len(det_rows):
            dm, dvals = det_rows[ri]
            s5.set(rr, 1, dm, 6 if "MambaCue" in dm else 4)
            for ci, dv in enumerate(dvals):
                s5.set(rr, ci + 2, round(dv, 4) if dv is not None else "—", 33 if "MambaCue" in dm else 7)
        if ri < len(kp_rows):
            km, kv = kp_rows[ri]
            s5.set(rr, 6, km, 6 if "MambaCue" in km else 4)
            s5.set(rr, 7, round(kv, 2) if kv is not None else "—", 34 if "MambaCue" in km else 11)

    r_cur = 4 + max(len(det_rows), len(kp_rows)) + 1
    det = dsr["duo_detection"]
    s5.set_merged(r_cur, 1, r_cur, 9, "Table D1: Local DUO Detection (random 320 train / 80 test, seed 42, YOLOv5s yolov5su.pt, 300 ep, bs 16, 640x640) — NOT directly comparable to Sheet 5 protocol", 2)
    r_cur += 1
    for idx, h in enumerate(["Input", "Precision↑", "Recall↑", "mAP50↑", "mAP50:95↑", "holothurian AP50", "echinus AP50", "scallop AP50", "starfish AP50"], start=1):
        s5.set(r_cur, idx, h, 3)
    r_cur += 1
    for label, key, name_style, num_style in [("Original (Local 320/80)", "original", 4, 7), ("SeaSlice-v13b (Ours, UIEB best.pt)", "v13b_uieb", 5, 10)]:
        rr = det[key]
        s5.set(r_cur, 1, label, name_style)
        for ci, k in enumerate(["precision", "recall", "map50", "map50_95"], start=2):
            s5.set(r_cur, ci, rr[k], num_style)
        for ci, cname in enumerate(["holothurian", "echinus", "scallop", "starfish"], start=6):
            s5.set(r_cur, ci, rr["per_class"][cname]["ap50"], num_style)
        r_cur += 1
    dl = det["delta_v13b_minus_orig"]
    s5.set(r_cur, 1, "Delta (v13b - Original)", 4)
    for ci, k in enumerate(["precision", "recall", "map50", "map50_95"], start=2):
        s5.set(r_cur, ci, dl[k], 7)
    r_cur += 2

    s5.set_merged(r_cur, 1, r_cur, 9, "Table D2: Canny (5x5 Gaussian, 50/150) & SIFT (grayscale) — Native & 256x256, Original vs SeaSlice-v13b", 2)
    r_cur += 1
    for idx, h in enumerate(["Dataset", "N", "Canny px Orig", "Canny px v13b", "Canny Gain %", "SIFT Orig", "SIFT v13b", "SIFT Gain %"], start=1):
        s5.set(r_cur, idx, h, 3)
    r_cur += 1
    for mode_key, mode_label in [("native", "Native"), ("256x256", "256x256")]:
        blk = dsr["canny_sift"][mode_key]
        for dname, dv in blk["datasets"].items():
            s5.set(r_cur, 1, f"{dname} ({mode_label})", 4)
            s5.set(r_cur, 2, dv["n"], 15)
            s5.set(r_cur, 3, dv["canny"]["original_edge_pixels"], 11)
            s5.set(r_cur, 4, dv["canny"]["v13b_edge_pixels"], 14)
            s5.set(r_cur, 5, dv["canny"]["edge_pixels_gain_pct"], 11)
            s5.set(r_cur, 6, dv["sift"]["original_keypoints"], 11)
            s5.set(r_cur, 7, dv["sift"]["v13b_keypoints"], 14)
            s5.set(r_cur, 8, dv["sift"]["gain_pct"], 11)
            r_cur += 1
        pooled = blk["summary"]["pooled_all_images"]
        s5.set(r_cur, 1, f"Pooled ({mode_label})", 5)
        s5.set(r_cur, 2, pooled["n"], 15)
        s5.set(r_cur, 3, pooled["canny_edge_pixels_orig"], 11)
        s5.set(r_cur, 4, pooled["canny_edge_pixels_v13b"], 14)
        s5.set(r_cur, 5, pooled["canny_edge_pixels_gain_pct"], 11)
        s5.set(r_cur, 6, pooled["sift_kps_orig"], 11)
        s5.set(r_cur, 7, pooled["sift_kps_v13b"], 14)
        s5.set(r_cur, 8, pooled["sift_gain_pct"], 11)
        r_cur += 1
    r_cur += 1
    s5.set_merged(r_cur, 1, r_cur, 9, "Note: Sheet-6 published keypoints use an unknown dataset/resolution protocol; compare SeaSlice-v13b only against the locally measured Original row.", 32)
    s5.col_widths[1] = 34
    s5.col_widths[6] = 28

    sheets = [s1, s2, s3, s4, s5]
    strings_map = {}
    strings_list = []
    ref_counter = [0]
    sheet_xmls = [sh.to_xml(strings_map, strings_list, ref_counter, is_first=(idx == 0)) for idx, sh in enumerate(sheets)]

    def _si_xml(s: str) -> str:
        pres = ' xml:space="preserve"' if s != s.strip() else ""
        return f"<si><t{pres}>{escape(s)}</t></si>"

    shared_strings_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{ref_counter[0]}" uniqueCount="{len(strings_list)}">'
        + "".join(_si_xml(s) for s in strings_list)
        + "</sst>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        + "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + "</Types>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        + "".join(f'<sheet name="{escape(sh.name)}" sheetId="{i}" r:id="rId{i}"/>' for i, sh in enumerate(sheets, start=1))
        + "</sheets></workbook>"
    )

    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        + f'<Relationship Id="rId{len(sheets)+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        + "</Relationships>"
    )

    primary = OUT_PATHS[0]
    os.makedirs(os.path.dirname(primary), exist_ok=True)
    with zipfile.ZipFile(primary, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        z.writestr("_rels/.rels", root_rels_xml.encode("utf-8"))
        z.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        z.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml.encode("utf-8"))
        z.writestr("xl/styles.xml", build_styles_xml().encode("utf-8"))
        z.writestr("xl/sharedStrings.xml", shared_strings_xml.encode("utf-8"))
        for i, sxml in enumerate(sheet_xmls, start=1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", sxml.encode("utf-8"))

    for extra in OUT_PATHS[1:]:
        os.makedirs(os.path.dirname(extra), exist_ok=True)
        shutil.copy2(primary, extra)
    print(f"Exported styled Excel workbook to: {OUT_PATHS}")


if __name__ == "__main__":
    main()
