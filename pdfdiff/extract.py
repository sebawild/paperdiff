"""Get words *with bounding boxes*, in raster pixel coordinates.

Two backends:
  pdf  -- the embedded text layer (PyMuPDF, falling back to pdfplumber).
          Exact, and what `pdftotext` would give you, but with geometry.
  ocr  -- tesseract via pytesseract on the rasterised page.  Needed for scanned
          or text-layer-less PDFs, and useful as a cross-check: OCR boxes come
          from the same pixels as the rectangles, so the mapping is trivially
          consistent.

`auto` uses the text layer when the page actually has one and OCR otherwise, on
a per-page basis (some publisher PDFs mix vector text and scanned inserts).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .render import Page, HAVE_PYMUPDF

if HAVE_PYMUPDF:
    try:
        import pymupdf
    except ImportError:  # pragma: no cover
        import fitz as pymupdf


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    page: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


_LIG = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\ufb05": "st", "\ufb06": "st",
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u00a0": " ", "\u2009": " ", "\u2002": " ", "\u2003": " ", "\u200a": " ",
}


def normalise_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return "".join(_LIG.get(ch, ch) for ch in s)


# --------------------------------------------------------------------------

def words_pdf(path: str, pages: List[Page]) -> List[List[Word]]:
    """Word boxes from the embedded text layer, mapped to raster pixels."""
    if HAVE_PYMUPDF:
        return _words_pymupdf(path, pages)
    return _words_pdfplumber(path, pages)


def _words_pymupdf(path: str, pages: List[Page]) -> List[List[Word]]:
    doc = pymupdf.open(path)
    out: List[List[Word]] = []
    for pg in pages:
        page = doc[pg.number]
        mat = pymupdf.Matrix(pg.scale, pg.scale)
        ws = []
        for x0, y0, x1, y1, txt, *_ in page.get_text("words"):
            r = pymupdf.Rect(x0, y0, x1, y1) * mat
            t = normalise_text(txt).strip()
            if t:
                ws.append(Word(t, r.x0, r.y0, r.x1, r.y1, pg.number))
        out.append(ws)
    doc.close()
    return out


def _words_pdfplumber(path: str, pages: List[Page]) -> List[List[Word]]:  # pragma: no cover
    import pdfplumber

    out: List[List[Word]] = []
    with pdfplumber.open(path) as pdf:
        for pg in pages:
            s = pg.scale
            ws = []
            for w in pdf.pages[pg.number].extract_words(use_text_flow=False):
                t = normalise_text(w["text"]).strip()
                if t:
                    ws.append(Word(t, w["x0"] * s, w["top"] * s,
                                   w["x1"] * s, w["bottom"] * s, pg.number))
            out.append(ws)
    return out


def words_ocr(pages: List[Page], lang: str = "eng", min_conf: float = 30.0
              ) -> List[List[Word]]:
    """Word boxes from tesseract, already in raster pixels."""
    import pytesseract
    from PIL import Image

    out: List[List[Word]] = []
    for pg in pages:
        data = pytesseract.image_to_data(
            Image.fromarray(pg.image), lang=lang,
            output_type=pytesseract.Output.DICT)
        ws = []
        for i in range(len(data["text"])):
            t = normalise_text(data["text"][i]).strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if not t or conf < min_conf:
                continue
            x, y, w, h = (data["left"][i], data["top"][i],
                          data["width"][i], data["height"][i])
            ws.append(Word(t, x, y, x + w, y + h, pg.number))
        out.append(ws)
    return out


def get_words(path: str, pages: List[Page], backend: str = "auto",
              ocr_lang: str = "eng") -> (List[List[Word]], str):
    """Returns (words per page, backend actually used)."""
    if backend == "ocr":
        return words_ocr(pages, ocr_lang), "ocr"
    try:
        pdf_words = words_pdf(path, pages)
    except Exception:
        pdf_words = [[] for _ in pages]
    if backend == "pdf":
        return pdf_words, "pdf"

    # auto: OCR only the pages whose text layer is (near) empty
    total = sum(len(w) for w in pdf_words)
    if total == 0:
        return words_ocr(pages, ocr_lang), "ocr"
    thin = [i for i, w in enumerate(pdf_words) if len(w) < 5]
    if thin:
        try:
            ocr = words_ocr([pages[i] for i in thin], ocr_lang)
            for i, ws in zip(thin, ocr):
                pdf_words[i] = ws
            return pdf_words, "pdf+ocr"
        except Exception:
            pass
    return pdf_words, "pdf"
