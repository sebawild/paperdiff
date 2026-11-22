"""Cut a rasterised page into rectangles that (mostly) contain one paragraph.

Stage 1 -- recursive XY cut
    Standard projection-profile recursion: find whitespace gaps in the column
    profile (splits columns / side-by-side figures) and in the row profile
    (splits headings, displays, figures, captions, footnotes).  This is the
    "vertical and horizontal cuts where the average colour changes" idea, with
    thresholds expressed in units of the estimated line pitch so that it is
    resolution- and fontsize-independent.

Stage 2 -- paragraph splitting inside a leaf
    Crucial for LaTeX: consecutive paragraphs of an `article` are *not*
    separated by extra vertical space (\\parskip = 0).  Measured on a real LNCS
    paper at 150 dpi, the gap between lines of one paragraph and between two
    paragraphs is the same 5 px.  What does mark a paragraph boundary:
      (a) the first line is indented by \\parindent (~15 pt = 31 px at 150 dpi);
      (b) in justified text the *previous* line is the only short one;
      (c) a genuinely larger vertical gap (section headings, displays).
    We split when any of the three fires.  Centred display maths trips (a)+(b)
    and therefore lands in its own rectangle, which is what we want.

Everything is in raster pixel coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int
    #: "text" for content, "furniture" for running heads / page numbers, which
    #: differ between any two versions and must not pollute the diff.
    kind: str = "text"
    #: True if the first line is indented, i.e. a paragraph *starts* here.
    starts_para: bool = True
    #: True if the last line runs to the right margin, i.e. the paragraph is
    #: cut off by a page or column break and continues in the next rectangle.
    continues: bool = False

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def pad(self, p: int, shape: Tuple[int, int]) -> "Rect":
        h, w = shape
        return Rect(max(0, self.x0 - p), max(0, self.y0 - p),
                    min(w, self.x1 + p), min(h, self.y1 + p), self.kind,
                    self.starts_para, self.continues)

    def with_kind(self, kind: str) -> "Rect":
        return Rect(self.x0, self.y0, self.x1, self.y1, kind,
                    self.starts_para, self.continues)

    def as_tuple(self):
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class SegmentParams:
    ink_threshold: int = 190       # grey value below which a pixel counts as ink
    row_noise: float = 0.004       # min ink fraction of width for a "text row"
    col_noise: float = 0.004       # min ink fraction of height for a "text col"
    min_line_h: int = 4            # px, drop thinner runs (rules, noise)
    col_gap: float = 1.2           # column split if gap >= this * pitch
    row_gap: float = 0.95          # region split if gap >= this * pitch
    para_gap: float = 0.55         # paragraph split if gap >= this * pitch
    indent: float = 0.45           # paragraph split if line starts this * pitch right of block left
    short_line: float = 0.12       # previous line ends this fraction of measure early
    pad: int = 3                   # px padding added around each rectangle
    max_depth: int = 6
    drop_running_heads: bool = True
    head_band: float = 0.075       # fraction of page height treated as header/footer band


# --------------------------------------------------------------------------
# low level profile helpers
# --------------------------------------------------------------------------

def ink_mask(gray: np.ndarray, threshold: int = 190) -> np.ndarray:
    return gray < threshold


def _runs(mask: np.ndarray, min_len: int = 1) -> List[Tuple[int, int]]:
    """Maximal runs of True in a 1-d bool array, as half-open [s, e) pairs."""
    if mask.size == 0:
        return []
    idx = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False]))))
    runs = [(int(idx[i]), int(idx[i + 1])) for i in range(0, len(idx), 2)]
    return [r for r in runs if r[1] - r[0] >= min_len]


def _split_on_gaps(mask: np.ndarray, min_gap: int) -> List[Tuple[int, int]]:
    """Segments of `mask` separated by False-runs of length >= min_gap."""
    on = _runs(mask)
    if not on:
        return []
    segs = [list(on[0])]
    for s, e in on[1:]:
        if s - segs[-1][1] >= min_gap:
            segs.append([s, e])
        else:
            segs[-1][1] = e
    return [(a, b) for a, b in segs]


def estimate_pitch(ink: np.ndarray, p: SegmentParams) -> float:
    """Median baseline-to-baseline distance, in pixels."""
    rows = ink.sum(1)
    thr = max(1, int(p.row_noise * ink.shape[1]))
    runs = _runs(rows >= thr, p.min_line_h)
    if len(runs) < 3:
        return max(10.0, ink.shape[0] / 45.0)
    starts = np.array([r[0] for r in runs], dtype=float)
    d = np.diff(starts)
    d = d[(d > 2) & (d < np.percentile(d, 90) * 2.5)]
    if d.size == 0:
        return max(10.0, ink.shape[0] / 45.0)
    return float(np.median(d))


def _tight(ink: np.ndarray, box: Rect) -> Optional[Rect]:
    sub = ink[box.y0:box.y1, box.x0:box.x1]
    if not sub.any():
        return None
    rs = np.flatnonzero(sub.any(1))
    cs = np.flatnonzero(sub.any(0))
    return Rect(box.x0 + int(cs[0]), box.y0 + int(rs[0]),
                box.x0 + int(cs[-1]) + 1, box.y0 + int(rs[-1]) + 1,
                box.kind, box.starts_para, box.continues)


# --------------------------------------------------------------------------
# stage 1: recursive XY cut
# --------------------------------------------------------------------------

def _xy_cut(ink: np.ndarray, box: Rect, pitch: float, p: SegmentParams,
            depth: int = 0, split_cols: bool = True) -> List[Rect]:
    box2 = _tight(ink, box)
    if box2 is None:
        return []
    box = box2
    if depth >= p.max_depth:
        return [box]

    sub = ink[box.y0:box.y1, box.x0:box.x1]

    if split_cols:
        colthr = max(1, int(p.col_noise * sub.shape[0]))
        cols = sub.sum(0) >= colthr
        segs = _split_on_gaps(cols, max(3, int(p.col_gap * pitch)))
        if len(segs) > 1:
            out = []
            for s, e in segs:  # left to right = reading order
                out += _xy_cut(ink, Rect(box.x0 + s, box.y0, box.x0 + e, box.y1),
                               pitch, p, depth + 1, split_cols=False)
            return out

    rowthr = max(1, int(p.row_noise * sub.shape[1]))
    rows = sub.sum(1) >= rowthr
    segs = _split_on_gaps(rows, max(3, int(p.row_gap * pitch)))
    if len(segs) > 1:
        out = []
        for s, e in segs:  # top to bottom = reading order
            out += _xy_cut(ink, Rect(box.x0, box.y0 + s, box.x1, box.y0 + e),
                           pitch, p, depth + 1, split_cols=True)
        return out
    return [box]


# --------------------------------------------------------------------------
# stage 2: paragraph split inside a leaf region
# --------------------------------------------------------------------------

def _lines_of(ink: np.ndarray, box: Rect, p: SegmentParams) -> List[Rect]:
    sub = ink[box.y0:box.y1, box.x0:box.x1]
    thr = max(1, int(p.row_noise * sub.shape[1]))
    out = []
    for s, e in _runs(sub.sum(1) >= thr, p.min_line_h):
        band = sub[s:e]
        cs = np.flatnonzero(band.any(0))
        if cs.size == 0:
            continue
        out.append(Rect(box.x0 + int(cs[0]), box.y0 + s,
                        box.x0 + int(cs[-1]) + 1, box.y0 + e))
    return out


def _split_paragraphs(ink: np.ndarray, box: Rect, pitch: float,
                      p: SegmentParams) -> List[Rect]:
    lines = _lines_of(ink, box, p)
    if len(lines) <= 1:
        return [box]

    left = float(np.median([l.x0 for l in lines]))
    right = float(np.median([l.x1 for l in lines]))
    measure = max(1.0, right - left)

    groups: List[List[Rect]] = [[lines[0]]]
    for i in range(1, len(lines)):
        cur, prev = lines[i], lines[i - 1]
        gap = cur.y0 - prev.y1
        indented = cur.x0 - left > p.indent * pitch
        prev_short = right - prev.x1 > p.short_line * measure
        big_gap = gap > p.para_gap * pitch
        if big_gap or indented or prev_short:
            groups.append([cur])
        else:
            groups[-1].append(cur)

    out = []
    for g in groups:
        indented = g[0].x0 - left > p.indent * pitch
        last_full = right - g[-1].x1 <= p.short_line * measure
        out.append(Rect(min(l.x0 for l in g), min(l.y0 for l in g),
                        max(l.x1 for l in g), max(l.y1 for l in g),
                        "text", indented or len(groups) == 1, last_full))
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def segment_page(gray: np.ndarray, p: SegmentParams = SegmentParams()) -> List[Rect]:
    """Rectangles of one page, in reading order."""
    ink = ink_mask(gray, p.ink_threshold)
    if not ink.any():
        return []
    h, w = ink.shape
    pitch = estimate_pitch(ink, p)

    rects: List[Rect] = []
    for region in _xy_cut(ink, Rect(0, 0, w, h), pitch, p):
        for r in _split_paragraphs(ink, region, pitch, p):
            t = _tight(ink, r)
            if t is not None and t.h >= p.min_line_h and t.area > 0:
                # classify *before* padding: the pad would push a head out of
                # the margin band
                if p.drop_running_heads and _is_running_head(t, h, w, pitch, p):
                    t = t.with_kind("furniture")
                rects.append(t.pad(p.pad, ink.shape))
    return rects


def _is_running_head(r: Rect, page_h: int, page_w: int, pitch: float,
                     p: SegmentParams) -> bool:
    """A single short line inside the top/bottom margin band.

    These carry the page number and the running title; they differ between any
    two versions of a paper and would otherwise dominate the diff.
    """
    band = p.head_band * page_h
    in_band = r.y1 < band or r.y0 > page_h - band
    single_line = r.h < 1.9 * pitch
    short = r.w < 0.75 * page_w
    return in_band and single_line and short


def pitch_of_page(gray: np.ndarray, p: SegmentParams = SegmentParams()) -> float:
    return estimate_pitch(ink_mask(gray, p.ink_threshold), p)
