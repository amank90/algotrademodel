"""Convert API_TESTING.md -> API_TESTING.docx and Word-compatible API_TESTING.doc."""
from __future__ import annotations

import html
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

root = Path(__file__).resolve().parent
md_path = root / "API_TESTING.md"
docx_path = root / "API_TESTING.docx"
doc_path = root / "API_TESTING.doc"


def _set_run_code(run) -> None:
    run.font.name = "Consolas"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)


def build_docx(text: str) -> Document:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    lines = text.splitlines()
    i = 0
    in_code = False
    code_lang = ""
    code_buf: list[str] = []

    def flush_code() -> None:
        nonlocal code_buf, in_code, code_lang
        if not code_buf:
            in_code = False
            code_lang = ""
            return
        block = "\n".join(code_buf)
        # Keep large JSON readable but avoid exploding run count
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(8)
        run = p.add_run(block)
        _set_run_code(run)
        # light highlight for code
        try:
            run.font.highlight_color = WD_COLOR_INDEX.GRAY_25
        except Exception:
            pass
        code_buf = []
        in_code = False
        code_lang = ""

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            if not in_code:
                in_code = True
                code_lang = line[3:].strip()
                code_buf = []
            else:
                flush_code()
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=0)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("#### "):
            doc.add_heading(line[5:].strip(), level=3)
        elif line.startswith("|") and "|" in line[1:]:
            # collect markdown table
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                raw = lines[i].strip()
                if re.match(r"^\|\s*-+", raw):
                    i += 1
                    continue
                cells = [c.strip() for c in raw.strip("|").split("|")]
                rows.append(cells)
                i += 1
            if rows:
                cols = max(len(r) for r in rows)
                table = doc.add_table(rows=len(rows), cols=cols)
                table.style = "Table Grid"
                for r_idx, row in enumerate(rows):
                    for c_idx in range(cols):
                        cell_text = row[c_idx] if c_idx < len(row) else ""
                        cell_text = re.sub(r"`([^`]+)`", r"\1", cell_text)
                        table.rows[r_idx].cells[c_idx].text = cell_text
                doc.add_paragraph("")
            continue
        elif line.startswith("- "):
            p = doc.add_paragraph(re.sub(r"`([^`]+)`", r"\1", line[2:].strip()), style="List Bullet")
        else:
            # plain / bold-ish
            txt = line.strip()
            txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", txt)
            txt = re.sub(r"`([^`]+)`", r"\1", txt)
            doc.add_paragraph(txt)
        i += 1

    if code_buf:
        flush_code()
    return doc


def build_word_html_doc(text: str) -> str:
    """Word-openable .doc via HTML (legacy .doc extension)."""
    parts: list[str] = [
        "<html xmlns:o='urn:schemas-microsoft-com:office:office' "
        "xmlns:w='urn:schemas-microsoft-com:office:word' "
        "xmlns='http://www.w3.org/TR/REC-html40'>",
        "<head><meta charset='utf-8'>",
        "<!--[if gte mso 9]><xml><w:WordDocument>"
        "<w:View>Print</w:View></w:WordDocument></xml><![endif]-->",
        "<style>"
        "body{font-family:Calibri,Arial,sans-serif;font-size:11pt;}"
        "h1{font-size:18pt;}h2{font-size:14pt;}h3{font-size:12pt;}"
        "pre{font-family:Consolas,monospace;font-size:8pt;background:#f3f3f3;"
        "padding:8px;white-space:pre-wrap;word-wrap:break-word;}"
        "table{border-collapse:collapse;width:100%;margin:8px 0;}"
        "th,td{border:1px solid #999;padding:4px 6px;vertical-align:top;}"
        "code{font-family:Consolas,monospace;}"
        "</style></head><body>",
    ]

    lines = text.splitlines()
    i = 0
    in_code = False
    code_buf: list[str] = []
    in_table = False
    table_rows: list[list[str]] = []

    def flush_table() -> None:
        nonlocal in_table, table_rows
        if not table_rows:
            in_table = False
            return
        parts.append("<table>")
        for r_idx, row in enumerate(table_rows):
            parts.append("<tr>")
            tag = "th" if r_idx == 0 else "td"
            for cell in row:
                cell_txt = re.sub(r"`([^`]+)`", r"\1", cell)
                cell_txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", cell_txt)
                parts.append(f"<{tag}>{html.escape(cell_txt)}</{tag}>")
            parts.append("</tr>")
        parts.append("</table>")
        table_rows = []
        in_table = False

    def flush_code() -> None:
        nonlocal code_buf, in_code
        if code_buf:
            parts.append("<pre>" + html.escape("\n".join(code_buf)) + "</pre>")
        code_buf = []
        in_code = False

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            if in_table:
                flush_table()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                flush_code()
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if line.startswith("|") and "|" in line[1:]:
            if not in_table:
                in_table = True
                table_rows = []
            raw = line.strip()
            if re.match(r"^\|\s*-+", raw):
                i += 1
                continue
            cells = [c.strip() for c in raw.strip("|").split("|")]
            # store raw; escape on flush
            table_rows.append(cells)
            i += 1
            continue
        elif in_table:
            flush_table()

        if not line.strip():
            parts.append("<p>&nbsp;</p>")
            i += 1
            continue

        def inline(s: str) -> str:
            s = html.escape(s)
            s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
            s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
            return s

        if line.startswith("# "):
            parts.append(f"<h1>{inline(line[2:].strip())}</h1>")
        elif line.startswith("## "):
            parts.append(f"<h2>{inline(line[3:].strip())}</h2>")
        elif line.startswith("### "):
            parts.append(f"<h3>{inline(line[4:].strip())}</h3>")
        elif line.startswith("#### "):
            parts.append(f"<h4>{inline(line[5:].strip())}</h4>")
        elif line.startswith("- "):
            parts.append(f"<li>{inline(line[2:].strip())}</li>")
        else:
            parts.append(f"<p>{inline(line.strip())}</p>")
        i += 1

    if in_code:
        flush_code()
    if in_table:
        flush_table()
    parts.append("</body></html>")
    return "\n".join(parts)


def main() -> None:
    text = md_path.read_text(encoding="utf-8")
    doc = build_docx(text)
    doc.save(docx_path)
    # Word-compatible .doc (HTML)
    doc_path.write_text(build_word_html_doc(text), encoding="utf-8")
    print("wrote", docx_path, docx_path.stat().st_size, "bytes")
    print("wrote", doc_path, doc_path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
