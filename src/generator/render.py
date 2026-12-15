"""Templates, pagination, HTML/PDF rendering and PDF text-layer verification.

Template id = <type code>_<variant>. Each id maps to a visual theme (a Jinja2
file with its own structure/decoration), a font family and layout parameters
(PROFILES). The page text and offsets come from the segments, not from the PDF:
HTML is rendered FROM the segments, then the PDF text layer is checked against
the ground truth.
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import math
import os
import re
import subprocess
from pathlib import Path

import jinja2
import pymupdf
import weasyprint
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont
from markupsafe import Markup

from .content import TYPE_CODE
from .segments import block as mkblock, block_text, T

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

FONTS = {
    "serif": {"family": "AzSerif", "name": "Noto Serif", "cw": 0.56,
              "faces": [("/usr/share/fonts/google-noto-vf/NotoSerif[wght].ttf", "100 900")]},
    "sans": {"family": "AzSans", "name": "Noto Sans", "cw": 0.55,
             "faces": [("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf", "100 900")]},
    "smono": {"family": "AzSansMono", "name": "Noto Sans Mono", "cw": 0.60,
              "faces": [("/usr/share/fonts/google-noto-vf/NotoSansMono[wght].ttf", "100 900")]},
}
FONT_LOCK = json.loads((Path(__file__).resolve().parent / "font_hashes.json").read_text())


class FontIntegrityError(RuntimeError):
    pass


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_RESOLVED: dict = {}


def font_file(key: str, i: int = 0) -> str:
    """Resolve a font file: env AZRAG_FONT_<KEY>_<i> (explicit path), else fc-match, else the Fedora default path.
    The file's sha256 must equal the pinned hash in font_hashes.json, otherwise rendering fails."""
    k = (key, i)
    if k in _RESOLVED:
        return _RESOLVED[k]
    f = FONTS[key]
    cands = []
    env = os.environ.get(f"AZRAG_FONT_{key.upper()}_{i}")
    if env:
        cands.append(env)
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}", f"{f['name']}:style=Regular"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        if out:
            cands.append(out)
    except (OSError, subprocess.SubprocessError):
        pass
    cands.append(f["faces"][i][0])
    want = FONT_LOCK[f"{key}:{i}"]
    for c in cands:
        if Path(c).exists() and _sha(c) == want:
            _RESOLVED[k] = c
            return c
    raise FontIntegrityError(f"no font file for {f['name']} with sha256 {want[:12]}... (tried {cands}); "
                             "set AZRAG_FONT_%s_%d to a matching file" % (key.upper(), i))


REQUIRED_GLYPHS = "əığşçöüƏİĞŞÇÖÜ₼"

# default per-kind style: scale (em), margin-top mm, margin-bottom mm, bold
KINDS = {
    "letterhead": (1.25, 0, 0.6, True), "letterhead_sub": (0.85, 0, 5, False), "title": (1.6, 4, 2.5, True),
    "subtitle": (1.1, 0, 2, False), "dateline": (1.0, 1, 5, False), "para": (1.0, 0, 3, False),
    "heading": (1.05, 3.5, 1.8, True), "subheading": (1.0, 2, 1.2, True), "clause": (1.0, 0, 1.8, False),
    "kv": (1.0, 0, 1.4, False), "row": (0.95, 0, 1.1, False), "to": (1.0, 0, 0.4, False),
    "sign": (1.0, 5, 1.2, False), "note": (0.85, 3, 0, False), "running_head": (0.85, 0, 5, False),
    "footer": (0.85, 0, 0, False),
}
# extra vertical mm per block kind caused by theme paddings/borders (estimator only)
THEME_PAD = {
    "classic": {"title": 5, "letterhead": 2, "heading": 1.2},
    "modern": {"title": 0.5},
    "typewriter": {"title": 7, "letterhead": 2, "letterhead_sub": 2, "heading": 1.2},
    "form": {"title": 4.5, "heading": 3, "kv": 0.9, "row": 0.5},
}


def _p(theme, font, pt, lh, margins, align, accent, kv_w, footer, caps=False, fb=11):
    return dict(theme=theme, font=font, font_pt=pt, lh=lh, mt=margins[0], mr=margins[1], mb=margins[2], ml=margins[3],
                align=align, accent=accent, kv_w=kv_w, footer=footer, caps=caps, fb=fb)


PROFILES = {
    # employment contract
    "emp_1": _p("classic", "serif", 10.5, 1.42, (20, 20, 22, 22), "justify", "#1f3a5f", 62, "Səhifə {n} / {N}"),
    "emp_2": _p("modern", "sans", 10, 1.45, (20, 18, 22, 24), "left", "#0f6b6b", 62, "{n}"),
    "emp_3": _p("typewriter", "smono", 9.8, 1.35, (18, 18, 20, 20), "left", "#000000", 58, "- {n} -", caps=True),
    "emp_4": _p("form", "smono", 9.5, 1.4, (18, 16, 20, 18), "left", "#7a1f2b", 64, "Səhifə {n}"),
    # loan extract
    "loan_1": _p("modern", "serif", 10.5, 1.4, (20, 18, 22, 24), "left", "#7a1f2b", 56, "Səhifə {n} / {N}"),
    "loan_2": _p("classic", "sans", 10, 1.42, (18, 20, 22, 22), "left", "#1f3a5f", 52, "{n} / {N}"),
    "loan_3": _p("form", "sans", 9.5, 1.4, (18, 16, 20, 18), "left", "#2b5d34", 56, "Səhifə {n}"),
    "loan_4": _p("typewriter", "smono", 9.5, 1.35, (18, 18, 20, 20), "left", "#000000", 56, "- {n} -", caps=True),
    # application
    "app_1": _p("classic", "serif", 12, 1.5, (24, 22, 24, 26), "justify", "#444444", 52, "{n}"),
    "app_2": _p("typewriter", "smono", 10.8, 1.45, (22, 20, 22, 24), "left", "#000000", 52, "- {n} -", caps=True),
    "app_3": _p("modern", "sans", 11, 1.5, (22, 20, 24, 26), "left", "#2b5d34", 52, "Səhifə {n} / {N}"),
    "app_4": _p("form", "serif", 11, 1.45, (20, 18, 22, 20), "left", "#1f3a5f", 52, "Səhifə {n}"),
    # certificate
    "cert_1": _p("form", "serif", 12, 1.5, (22, 18, 22, 20), "justify", "#7a1f2b", 52, "{n}"),
    "cert_2": _p("classic", "sans", 11.5, 1.5, (22, 22, 24, 24), "justify", "#0f6b6b", 52, "Səhifə {n} / {N}"),
    "cert_3": _p("modern", "serif", 11, 1.5, (22, 18, 24, 26), "left", "#1f3a5f", 52, "{n}"),
    "cert_4": _p("typewriter", "smono", 10.4, 1.45, (22, 20, 22, 22), "left", "#000000", 52, "- {n} -", caps=True),
    # power of attorney
    "poa_1": _p("classic", "serif", 11.5, 1.5, (24, 22, 24, 24), "justify", "#444444", 52, "{n}"),
    "poa_2": _p("typewriter", "smono", 10, 1.4, (20, 18, 22, 20), "left", "#000000", 52, "- {n} -", caps=True),
    "poa_3": _p("modern", "sans", 10.5, 1.5, (22, 20, 24, 26), "left", "#7a1f2b", 52, "Səhifə {n} / {N}"),
    "poa_4": _p("form", "smono", 9.6, 1.4, (20, 16, 22, 18), "left", "#2b5d34", 52, "Səhifə {n}"),
}
TYPE_BY_CODE = {v: k for k, v in TYPE_CODE.items()}


def template_ids(doc_type: str) -> list[str]:
    code = TYPE_CODE[doc_type]
    return sorted(t for t in PROFILES if t.startswith(code + "_"))


def full_profile(tid: str) -> dict:
    p = dict(PROFILES[tid])
    f = FONTS[p["font"]]
    p["family"] = f["family"]
    p["cw"] = f["cw"]
    pad = THEME_PAD[p["theme"]]
    p["kinds"] = {k: {"scale": s, "mt": mt, "mb": mb, "bold": b} for k, (s, mt, mb, b) in KINDS.items()}
    p["pad"] = pad
    return p


# ------------------------------------------------------------------ fonts
def _raster(family_css: str, ch: str) -> bytes:
    html = (f"<html><head><style>{family_css}@page{{size:40mm 30mm;margin:0}}"
            f"p{{margin:2mm;font-size:48pt;font-family:'X'}}</style></head><body><p>{ch}</p></body></html>")
    pdf = weasyprint.HTML(string=html).write_pdf()
    d = pymupdf.open(stream=pdf, filetype="pdf")
    return d[0].get_pixmap(dpi=60).samples


def render_distinct(key: str) -> bool:
    """Rasterize 'Ə' and 'O' (and 'ə' vs 'e') through the real pipeline; they must differ."""
    f = FONTS[key]
    css = f"@font-face{{font-family:'X';src:url('{Path(font_file(key, 0)).as_uri()}');font-weight:{f['faces'][0][1]}}}"
    return _raster(css, "Ə") != _raster(css, "O") and _raster(css, "ə") != _raster(css, "e")


def font_report() -> dict:
    rep = {}
    for key, f in FONTS.items():
        for i in range(len(f["faces"])):
            path = font_file(key, i)  # raises unless the sha256 matches the pinned hash
            tt = TTFont(path, fontNumber=0)
            cm = tt.getBestCmap()
            miss = [ch for ch in REQUIRED_GLYPHS if ord(ch) not in cm]
            gs = tt.getGlyphSet()

            def outline(ch):
                # decomposing pen: composite glyphs (e.g. Inconsolata's schwa = a copy of O) are flattened first
                pen = DecomposingRecordingPen(gs)
                gs[cm[ord(ch)]].draw(pen)
                return json.dumps(pen.value)
            distinct = (not miss) and outline("Ə") != outline("O") and outline("ə") != outline("e") and render_distinct(key)
            rep[f"{f['name']}:{Path(path).name}"] = {"missing": miss, "schwa_distinct_from_o_e": distinct,
                                                     "sha256": _sha(path)}
    return rep


def _font_faces():
    out = []
    for key, f in FONTS.items():
        for i, (_, weight) in enumerate(f["faces"]):
            out.append({"family": f["family"], "url": Path(font_file(key, i)).as_uri().replace("%5B", "[").replace("%5D", "]"),
                        "weight": weight})
    return out


# ------------------------------------------------------------------ pagination
def _usable_width(p, kind):
    w = 210 - p["ml"] - p["mr"]
    if kind == "kv":
        return w - p["kv_w"]
    if kind == "clause":
        return w - (9 if p["theme"] == "classic" else 6 if p["theme"] == "typewriter" else 7)
    if kind == "to":
        return w * 0.5
    if kind == "title":
        return w - 8
    return w


def est_core(b: dict, p: dict) -> float:
    """Estimated content height of a block in mm, without outer margins."""
    kind = b["kind"]
    scale = KINDS[kind][0]
    fs = p["font_pt"] * scale * 0.3528
    chars = len(block_text(b))
    if kind == "kv":
        lab = sum(len(s["text"]) for s in b["segs"] if s.get("cls") == "k")
        chars = max(1, chars - lab)
    cpl = max(1.0, _usable_width(p, kind) / (fs * p["cw"]))
    lines = max(1, math.ceil(chars / cpl * 1.06))
    return (lines * fs * p["lh"] + p["pad"].get(kind, 0)) * 1.02


def est_height(b: dict, p: dict) -> float:
    """Block height including its own margins (used for stand-alone estimates)."""
    _, mt, mb, _b = KINDS[b["kind"]]
    return est_core(b, p) + mt + mb


def paginate(units: list[list[dict]], head_fn, p: dict):
    """Greedy page packing with vertical-margin collapse. Units stay on one page when they fit."""
    cap = 296 - p["mt"] - p["mb"] - 3
    pages: list[list[dict]] = [[]]
    state = {"used": 0.0, "last_mb": 0.0}

    def cost(blks, used, last_mb, first_on_page):
        for b in blks:
            _, mt, mb, _b = KINDS[b["kind"]]
            gap = mt if first_on_page else max(last_mb, mt)
            used += gap + est_core(b, p)
            last_mb, first_on_page = mb, False
        return used, last_mb

    def place(unit):
        used, last_mb = state["used"], state["last_mb"]
        first = not pages[-1]
        new_used, new_mb = cost(unit, used, last_mb, first)
        if new_used + new_mb > cap and pages[-1]:
            pages.append([])
            used, last_mb, first = 0.0, 0.0, True
            if len(pages) > 1:
                hb = head_fn(len(pages), None)
                used, last_mb = cost([hb], used, last_mb, first)
                pages[-1].append(hb)
                first = False
            new_used, new_mb = cost(unit, used, last_mb, first)
        pages[-1].extend(unit)
        state["used"], state["last_mb"] = new_used, new_mb

    for unit in units:
        total, _ = cost(unit, 0.0, 0.0, True)
        if total > cap:  # a single unit larger than a page: allow breaking between its blocks
            for b in unit:
                place([b])
        else:
            place(unit)
    n = len(pages)
    return [blks + [mkblock("footer", T(p["footer"].format(n=i, N=n)))] for i, blks in enumerate(pages, 1)]


# ------------------------------------------------------------------ html
def _seg_html(s: dict) -> str:
    if "label" in s:
        inner = "".join(_seg_html(c) for c in s["children"]) if s.get("children") is not None else _html.escape(s["text"], quote=False)
        return f'<span class="e e-{s["label"].lower()}">{inner}</span>'
    t = _html.escape(s["text"], quote=False)
    if s.get("cls"):
        return f'<span class="{s["cls"]}">{t}</span>'
    return t


def block_html(b: dict) -> str:
    return "".join(_seg_html(s) for s in b["segs"])


_ENV = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)), autoescape=False,
                          trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=False)


def render_html(doc_id: str, doc_type: str, tid: str, pages: list[list[dict]]) -> str:
    p = full_profile(tid)
    tpl = _ENV.get_template(f"theme_{p['theme']}.html.j2")
    pages_ctx = [[{"kind": b["kind"], "html": Markup(block_html(b))} for b in blks] for blks in pages]
    return tpl.render(doc_id=doc_id, doc_type=doc_type, p=p, fonts=_font_faces(), pages=pages_ctx)


def write_pdf(html: str, path: Path) -> int:
    doc = weasyprint.HTML(string=html, base_url=str(TEMPLATE_DIR)).render()
    doc.write_pdf(str(path))
    return len(doc.pages)


# ------------------------------------------------------------------ verification
def ws_norm(s: str) -> str:
    return " ".join(s.replace("\xa0", " ").split())


def ws_strip(s: str) -> str:
    return "".join(s.split())


def verify_pdf(pdf_path: Path, doc: dict) -> dict:
    """Compare the PDF text layer with the ground truth of `doc`: page count, every entity present, entities in
    reading order (top-level entities found one after another in the page text) and whitespace-stripped page text equality."""
    res = {"page_count_ok": True, "entities": 0, "entity_mismatches": [], "order_violations": 0, "pages_exact_text": 0,
           "pages": 0}
    d = pymupdf.open(str(pdf_path))
    if len(d) != len(doc["pages"]):
        res["page_count_ok"] = False
        return res
    for pg, gt in zip(d, doc["pages"]):
        raw = pg.get_text()
        txt = ws_norm(raw)
        res["pages"] += 1
        pos = 0
        for e in gt["entities"]:
            res["entities"] += 1
            t = ws_norm(e["text"])
            if t not in txt:
                res["entity_mismatches"].append({"doc_id": doc["doc_id"], "page": gt["page_no"], "text": e["text"],
                                                 "label": e["label"]})
            if e["parent"] is None and t in txt:
                j = txt.find(t, pos)
                if j < 0:
                    res["order_violations"] += 1
                else:
                    pos = j + len(t)
        if ws_strip(raw) == ws_strip(gt["text"]):
            res["pages_exact_text"] += 1
    return res


def page_text_hashes(doc: dict) -> list:
    return [hashlib.sha256(p["text"].encode("utf-8")).hexdigest() for p in doc["pages"]]


# ------------------------------------------------------------------ template hashes
def template_hashes() -> dict:
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(TEMPLATE_DIR.glob("*.j2"))}
    per_tid = {}
    for tid in sorted(PROFILES):
        p = PROFILES[tid]
        dt = TYPE_BY_CODE[tid.split("_")[0]]
        h = hashlib.sha256()
        for name in (f"theme_{p['theme']}.html.j2", "base.html.j2", f"type_{dt}.css.j2"):
            h.update(files[name].encode())
        h.update(json.dumps(p, sort_keys=True, ensure_ascii=False).encode())
        per_tid[tid] = h.hexdigest()
    by_type = {}
    for dt, code in TYPE_CODE.items():
        h = hashlib.sha256()
        for tid in template_ids(dt):
            h.update((tid + per_tid[tid]).encode())
        by_type[dt] = h.hexdigest()
    allh = hashlib.sha256(json.dumps([files, per_tid, KINDS, THEME_PAD], sort_keys=True).encode()).hexdigest()
    return {"files": files, "per_template": per_tid, "per_doc_type": by_type, "all": allh}
