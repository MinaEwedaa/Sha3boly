import re
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List
import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from .cache import sha256_text

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


@dataclass
class DocParagraph:
    p_idx: int
    section: str
    is_ref: bool
    words: int
    text: str
    sha256: str


def _has_unsafe_elements(p) -> bool:
    for tag in (W + "drawing", W + "pict", MC + "AlternateContent", W + "fldChar", W + "instrText"):
        if p.find(".//" + tag) is not None:
            return True
    return False


def _is_heading_line(p, line: str) -> bool:
    pstyle = p.find(f"{W}pPr/{W}pStyle")
    sv = pstyle.attrib.get(W + "val", "") if pstyle is not None else ""
    if ("Heading" in sv or "Title" in sv or "TOC" in sv) and len(line.split()) <= 18:
        return True
    if len(line.split()) <= 10 and re.match(
        r"^(\d+(\.\d+)*\.?\s+|Chapter\s+\d+|Abstract|Introduction|References|Conclusion)",
        line,
        re.I,
    ):
        return True
    return False


def extract_paragraphs(docx_path: str, min_words: int = 12) -> List[DocParagraph]:
    """Extract prose paragraphs from a .docx, skipping headings, TOC, fields, images, and References."""
    doc = docx.Document(docx_path)
    all_p = list(doc.element.body.iter(qn("w:p")))

    last_refs_idx = None
    for idx, p in enumerate(all_p):
        line = "".join(t.text for t in p.iter(W + "t") if t.text).strip()
        if line.lower() == "references":
            last_refs_idx = idx

    records: List[DocParagraph] = []
    cur_h = "Front Matter"
    for idx, p in enumerate(all_p):
        line = "".join(t.text for t in p.iter(W + "t") if t.text).strip()
        if not line:
            continue
        if _is_heading_line(p, line):
            cur_h = line
            continue
        if _has_unsafe_elements(p):
            continue
        w = len(line.split())
        if w < min_words:
            continue
        is_ref = last_refs_idx is not None and idx > last_refs_idx
        records.append(
            DocParagraph(
                p_idx=idx,
                section=cur_h,
                is_ref=is_ref,
                words=w,
                text=line,
                sha256=sha256_text(line),
            )
        )
    return records


def _replace_paragraph_text(p_elem, new_text: str) -> bool:
    if _has_unsafe_elements(p_elem):
        return False

    template_rPr = None
    for r in p_elem.findall(W + "r"):
        if r.find(W + "t") is not None:
            rPr = r.find(W + "rPr")
            if rPr is not None:
                template_rPr = deepcopy(rPr)
            break

    for child in list(p_elem):
        if child.tag in (W + "r", W + "hyperlink"):
            p_elem.remove(child)

    new_r = OxmlElement("w:r")
    if template_rPr is not None:
        new_r.append(template_rPr)
    new_t = OxmlElement("w:t")
    new_t.set(qn("xml:space"), "preserve")
    new_t.text = new_text
    new_r.append(new_t)
    p_elem.append(new_r)
    return True


def apply_replacements(src_path: str, dst_path: str, replacements: Dict[int, str]) -> int:
    """Apply {p_idx: new_text} replacements to src_path and save to dst_path."""
    doc = docx.Document(src_path)
    all_p = list(doc.element.body.iter(qn("w:p")))
    applied = 0
    for idx, new_text in replacements.items():
        if 0 <= idx < len(all_p):
            if _replace_paragraph_text(all_p[idx], new_text):
                applied += 1
    doc.save(dst_path)
    return applied
