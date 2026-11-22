"""The document model shared by both diff modes.

A Document is a flat list of Blocks in reading order.  A Block owns
  * a page number and a rectangle in raster pixels (-> "where is it in the PDF")
  * the words whose centres fall inside that rectangle, in reading order
  * a character range [char_start, char_end) of the document text.

That last part is the "map ranges of the exported text to the rectangles" step:
because the document text is *built from* the per-block word lists rather than
read separately from pdftotext, the mapping is exact by construction, and every
character offset can be resolved back to a rectangle in O(log n).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .extract import Word, get_words
from .render import Page, rasterise
from .segment import Rect, SegmentParams, segment_page, pitch_of_page


@dataclass
class Block:
    index: int
    page: int
    rect: Rect
    words: List[Word] = field(default_factory=list)
    text: str = ""
    char_start: int = 0
    char_end: int = 0
    # character offset (relative to char_start) where each word begins
    word_offsets: List[int] = field(default_factory=list)
    #: all pieces of this block; more than one when a paragraph was cut by a
    #: page or column break and glued back together.  `rect`/`page` are the
    #: first piece, which is where the reader should look first.
    rects: List[Rect] = field(default_factory=list)
    pages: List[int] = field(default_factory=list)

    @property
    def n_words(self) -> int:
        return len(self.words)

    @property
    def split(self) -> bool:
        return len(self.rects) > 1


@dataclass
class Token:
    raw: str
    key: str
    block: int
    start: int  # absolute char offset in Document.text
    end: int


@dataclass
class Document:
    path: str
    pages: List[Page]
    blocks: List[Block]
    text: str
    tokens: List[Token]
    text_backend: str = ""
    dpi: float = 150.0

    def block_at_offset(self, offset: int) -> Optional[Block]:
        lo, hi = 0, len(self.blocks) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            b = self.blocks[mid]
            if offset < b.char_start:
                hi = mid - 1
            elif offset >= b.char_end:
                lo = mid + 1
            else:
                return b
        return None

    def crop(self, block: Block, pad: int = 0) -> np.ndarray:
        """The rectangle as pixels; pieces of a split paragraph are stacked."""
        pieces = []
        for pageno, r in zip(block.pages or [block.page],
                             block.rects or [block.rect]):
            img = self.pages[pageno].image
            rr = r.pad(pad, img.shape)
            pieces.append(img[rr.y0:rr.y1, rr.x0:rr.x1])
        pieces = [p for p in pieces if p.size]
        if not pieces:
            return np.zeros((0, 0), dtype=np.uint8)
        if len(pieces) == 1:
            return pieces[0]
        w = max(p.shape[1] for p in pieces)
        padded = [np.pad(p, ((0, 0), (0, w - p.shape[1])), constant_values=255)
                  for p in pieces]
        return np.concatenate(padded, axis=0)


# --------------------------------------------------------------------------
# word -> block assignment
# --------------------------------------------------------------------------

def _assign(words: Sequence[Word], rects: Sequence[Rect]) -> List[List[Word]]:
    """Assign each word to the rectangle containing its centre, else the nearest."""
    buckets: List[List[Word]] = [[] for _ in rects]
    if not rects:
        return buckets
    arr = np.array([r.as_tuple() for r in rects], dtype=float)
    for w in words:
        cx, cy = w.cx, w.cy
        inside = np.flatnonzero((arr[:, 0] <= cx) & (cx < arr[:, 2]) &
                                (arr[:, 1] <= cy) & (cy < arr[:, 3]))
        if inside.size == 1:
            j = int(inside[0])
        elif inside.size > 1:  # nested rects: take the smallest
            areas = (arr[inside, 2] - arr[inside, 0]) * (arr[inside, 3] - arr[inside, 1])
            j = int(inside[np.argmin(areas)])
        else:
            dx = np.maximum(np.maximum(arr[:, 0] - cx, cx - arr[:, 2]), 0)
            dy = np.maximum(np.maximum(arr[:, 1] - cy, cy - arr[:, 3]), 0)
            d = dx * dx + dy * dy
            j = int(np.argmin(d))
            # a word far from every rectangle is a running head we dropped
            if d[j] > (4 * max(1, arr[j, 3] - arr[j, 1])) ** 2:
                continue
        buckets[j].append(w)
    return buckets


def _reading_order(words: Sequence[Word], line_tol: float) -> List[Word]:
    """Sort words of one block into lines, then left to right.

    The tolerance is derived from the *words' own* height rather than the page
    line pitch: a display, a footnote or a tightly leaded block can sit well
    below the page average, and a too generous tolerance merges two lines into
    one and interleaves their words by x -- which silently scrambles the text
    and every diff computed from it.
    """
    if not words:
        return []
    hs = sorted(w.y1 - w.y0 for w in words)
    tol = max(1.0, 0.55 * hs[len(hs) // 2])
    tol = min(tol, line_tol) if line_tol > 0 else tol
    ws = sorted(words, key=lambda w: (w.cy, w.x0))
    lines: List[List[Word]] = [[ws[0]]]
    ref = ws[0].cy
    for w in ws[1:]:
        if w.cy - ref > tol:
            lines.append([w])
            ref = w.cy
        else:
            lines[-1].append(w)
    out: List[Word] = []
    for ln in lines:
        out.extend(sorted(ln, key=lambda w: w.x0))
    return out


def _drop_furniture(rects, buckets):
    """Remove running heads / page numbers *together with their words*.

    They must be dropped after word assignment, not before: otherwise the page
    number is re-assigned to the nearest real paragraph and turns up in the
    diff as a spurious edit on every single page.
    """
    keep = [(r, w) for r, w in zip(rects, buckets) if r.kind != "furniture"]
    return [r for r, _ in keep], [w for _, w in keep]


def _merge_graphics(rects, buckets, pitch: float):
    """Fuse neighbouring textless rectangles into one figure block.

    The XY cut happily shreds a TikZ picture into a dozen fragments; as a diff
    unit that is useless noise, and the fragments differ between versions for
    purely typographic reasons.
    """
    out_r, out_w = [], []
    for r, w in zip(rects, buckets):
        if (not w and out_r and not out_w[-1]
                and _near(out_r[-1], r, 2.0 * pitch)):
            p = out_r[-1]
            out_r[-1] = Rect(min(p.x0, r.x0), min(p.y0, r.y0),
                             max(p.x1, r.x1), max(p.y1, r.y1), "graphic")
            continue
        out_r.append(r.with_kind("graphic") if not w else r)
        out_w.append(w)
    return out_r, out_w


def _near(a: Rect, b: Rect, tol: float) -> bool:
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0)
    return dx <= tol and dy <= tol


def _merge_split_words(words: List[Word], pitch: float) -> List[Word]:
    """Glue back words the extractor split at a kerning pair.

    Publisher PDFs love emitting `Liverpo` `ol` because of a tiny positioning
    operator between the glyphs.  Measured on an LNCS paper: real inter-word
    space is >= 0.15*pitch, these artefacts are < 0.03*pitch.
    """
    if not words:
        return []
    tol = 0.08 * pitch
    out = [words[0]]
    for w in words[1:]:
        p = out[-1]
        same_line = abs(w.cy - p.cy) < 0.4 * max(1.0, p.y1 - p.y0)
        if same_line and 0 <= w.x0 - p.x1 < tol:
            out[-1] = Word(p.text + w.text, p.x0, min(p.y0, w.y0),
                           w.x1, max(p.y1, w.y1), p.page)
        else:
            out.append(w)
    return out


_HYPH_END = re.compile(r"[A-Za-z]-$")


def _dehyphenate(words: List[Word]) -> List[Word]:
    """Join `compres-` + `sion` across a line break into one word.

    Line-breaking hyphens depend on the column width, so they *must* go before
    two differently typeset versions of the same text can be compared.
    """
    out: List[Word] = []
    i = 0
    while i < len(words):
        w = words[i]
        if (i + 1 < len(words) and _HYPH_END.search(w.text)
                and words[i + 1].cy - w.cy > 0.4 * max(1.0, w.y1 - w.y0)
                and words[i + 1].text[:1].islower()):
            nxt = words[i + 1]
            merged = Word(w.text[:-1] + nxt.text, w.x0, w.y0, w.x1, w.y1, w.page)
            out.append(merged)
            i += 2
        else:
            out.append(w)
            i += 1
    return out


# --------------------------------------------------------------------------
# tokenisation
# --------------------------------------------------------------------------

_NONALNUM = re.compile(r"[^0-9a-z]+")


def token_key(raw: str, mode: str) -> str:
    if mode == "none":
        return raw
    low = raw.lower()
    if mode == "basic":
        return low
    if mode == "aggressive":
        # collapse maths / punctuation noise: any token without letters or
        # digits becomes a single wildcard so that differently extracted
        # formulae do not swamp the diff
        k = _NONALNUM.sub("", low)
        return k if k else "\u00b7"
    raise ValueError(f"unknown normalisation {mode!r}")


# --------------------------------------------------------------------------
# builder
# --------------------------------------------------------------------------

_DIGITS = re.compile(r"[0-9]+")


def _furniture_mask(page_blocks, pages, seg: SegmentParams, pitches):
    """Which candidate rectangles are running heads / page numbers.

    Geometry alone is not enough: the band a running head sits in varies with
    the class file, and widening it starts eating section headings.  So we take
    the geometric candidates and then ask the question that actually defines a
    running head -- does the same line come back on page after page?  A page
    number (digits only) is furniture on its own.
    """
    sig_pages = {}
    cands = []
    for pi, blocks in enumerate(page_blocks):
        h, w = pages[pi].image.shape
        pitch = pitches[pi]
        for bi, (rect, ws) in enumerate(blocks):
            band = 0.12 * h
            horizontal = ((rect.y1 < band or rect.y0 > h - band)
                          and rect.h <= 1.9 * pitch and rect.w <= 0.8 * w)
            # sideways text in the outer margin: the arXiv stamp, and the
            # occasional journal spine line.  Same repetition test applies.
            vertical = ((rect.x1 < 0.09 * w or rect.x0 > 0.91 * w)
                        and rect.h > 1.5 * rect.w and rect.w < 0.06 * w)
            if not (horizontal or vertical):
                continue
            txt = " ".join(x.text for x in ws).strip()
            sig = _DIGITS.sub("#", txt)
            cands.append((pi, bi, txt, sig, vertical))
            sig_pages.setdefault(sig, set()).add(pi)
    drop = set()
    for pi, bi, txt, sig, vertical in cands:
        # the arXiv stamp sits on page 1 only, so the repetition test never
        # fires for it; sideways text in the outer margin is never body text.
        if vertical or not txt or txt.replace(" ", "").isdigit() \
                or len(sig_pages[sig]) >= 3:
            drop.add((pi, bi))
    return drop


def build_document(path: str, dpi: float = 150.0, seg: SegmentParams = SegmentParams(),
                   text_backend: str = "auto", render_backend: str = "auto",
                   normalise: str = "basic", max_pages: Optional[int] = None,
                   dehyphenate: bool = True, merge_continuations: bool = True,
                   progress=None) -> Document:
    raster = rasterise(path, dpi=dpi, backend=render_backend, max_pages=max_pages)
    if progress:
        progress(f"{path}: rasterised {len(raster)} pages ({raster.backend})")

    words_per_page, used = get_words(path, raster.pages, backend=text_backend)
    if progress:
        progress(f"{path}: text layer via {used} "
                 f"({sum(len(w) for w in words_per_page)} words)")

    # -- per page: rectangles with their words -----------------------------
    page_blocks, pitches = [], []
    for pg in raster.pages:
        rects = segment_page(pg.image, seg)
        pitch = pitch_of_page(pg.image, seg)
        pitches.append(pitch)
        buckets = _assign(words_per_page[pg.number], rects)
        ws = [_merge_split_words(_reading_order(w, line_tol=0.5 * pitch), pitch)
              for w in buckets]
        rects, ws = _merge_graphics(rects, ws, pitch)
        page_blocks.append(list(zip(rects, ws)))

    # -- running heads: drop them, or keep them tagged so the viewer can ---
    drop = _furniture_mask(page_blocks, raster.pages, seg, pitches)
    if seg.drop_running_heads:
        page_blocks = [[b for bi, b in enumerate(blocks) if (pi, bi) not in drop]
                       for pi, blocks in enumerate(page_blocks)]
    else:
        page_blocks = [[(r.with_kind("furniture") if (pi, bi) in drop else r, w)
                        for bi, (r, w) in enumerate(blocks)]
                       for pi, blocks in enumerate(page_blocks)]

    # -- flatten, then glue paragraphs cut by a page or column break -------
    flat = [(pg.number, rect, ws)
            for pg, blocks in zip(raster.pages, page_blocks)
            for rect, ws in blocks]

    groups: List[List[tuple]] = []
    for item in flat:
        page, rect, ws = item
        if (merge_continuations and groups and ws and groups[-1][-1][2]
                and groups[-1][-1][1].continues and not rect.starts_para
                and rect.kind == "text" and groups[-1][-1][1].kind == "text"
                and (page != groups[-1][-1][0]
                     or rect.x0 > groups[-1][-1][1].x1)):
            groups[-1].append(item)
        else:
            groups.append([item])

    # -- assemble ----------------------------------------------------------
    blocks: List[Block] = []
    parts: List[str] = []
    offset = 0
    for g in groups:
        ws = [w for _, _, wl in g for w in wl]
        if dehyphenate:
            ws = _dehyphenate(ws)
        rects = [r for _, r, _ in g]
        pagenos = [p for p, _, _ in g]
        if not ws:
            blk = Block(len(blocks), pagenos[0], rects[0], [], "", offset, offset,
                        rects=rects, pages=pagenos)
            blocks.append(blk)
            parts.append("")
            offset += 2
            continue
        text_parts, word_offsets, o = [], [], 0
        for w in ws:
            word_offsets.append(o)
            text_parts.append(w.text)
            o += len(w.text) + 1
        btext = " ".join(text_parts)
        blocks.append(Block(len(blocks), pagenos[0], rects[0], ws, btext,
                            offset, offset + len(btext), word_offsets,
                            rects=rects, pages=pagenos))
        parts.append(btext)
        offset += len(btext) + 2
    text = "\n\n".join(parts)

    tokens: List[Token] = []
    for b in blocks:
        for w, o in zip(b.words, b.word_offsets):
            tokens.append(Token(w.text, token_key(w.text, normalise), b.index,
                                b.char_start + o, b.char_start + o + len(w.text)))

    if progress:
        progress(f"{path}: {len(blocks)} rectangles, {len(tokens)} tokens")
    return Document(path=path, pages=raster.pages, blocks=blocks, text=text,
                    tokens=tokens, text_backend=used, dpi=dpi)
