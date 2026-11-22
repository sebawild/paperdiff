"""Command line entry point:  python -m pdfdiff old.pdf new.pdf --mode text"""

from __future__ import annotations

import argparse
import os
import sys
import time
import webbrowser
from typing import List

import numpy as np

from .align import EQUAL, MOVED, Pair, align, detect_moves
from .document import build_document
from .report import ReportOptions, build_html
from .segment import SegmentParams
from .textdiff import diff_text, summary
from .visual import similarity_matrix


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pdfdiff",
        description="Locate what changed between two versions of a paper, "
                    "given only the two PDFs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("-m", "--mode", choices=["text", "visual"], default="text",
                    help="text: word diff of the extracted text (layout independent). "
                         "visual: pixel comparison of paragraph rectangles "
                         "(same-layout revisions only)")
    ap.add_argument("-u", "--ui", choices=["html", "tk", "none"], default="html")
    ap.add_argument("-o", "--out", default=None, help="output HTML path")
    ap.add_argument("--no-open", action="store_true",
                    help="do not launch a browser for the HTML report")

    g = ap.add_argument_group("extraction")
    g.add_argument("--dpi", type=float, default=130.0)
    g.add_argument("--text-backend", choices=["auto", "pdf", "ocr"], default="auto")
    g.add_argument("--render-backend", choices=["auto", "pymupdf", "pdftoppm"],
                   default="auto")
    g.add_argument("--normalise", choices=["none", "basic", "aggressive"],
                   default="basic",
                   help="token folding for matching; 'aggressive' collapses "
                        "punctuation and maths noise into a wildcard")
    g.add_argument("--keep-running-heads", action="store_true")
    g.add_argument("--no-dehyphenate", action="store_true")
    g.add_argument("--max-pages", type=int, default=None)

    g = ap.add_argument_group("segmentation")
    g.add_argument("--col-gap", type=float, default=1.2,
                   help="column split when the whitespace gap exceeds this many line pitches")
    g.add_argument("--row-gap", type=float, default=0.95)
    g.add_argument("--para-gap", type=float, default=0.55)
    g.add_argument("--indent", type=float, default=0.45,
                   help="paragraph split when a line starts this many line pitches "
                        "right of the block's left edge (\\parindent)")

    g = ap.add_argument_group("matching")
    g.add_argument("--match-threshold", type=float, default=None,
                   help="pair up rectangles above this similarity "
                        "(default 0.75 visual / 0.30 text)")
    g.add_argument("--equal-threshold", type=float, default=None,
                   help="call them unchanged above this similarity "
                        "(default 0.90 visual / 1.0 text)")
    g.add_argument("--no-moves", action="store_true",
                   help="do not try to recognise moved paragraphs")

    g = ap.add_argument_group("report")
    g.add_argument("--crops", choices=["all", "changed", "none"], default="all",
                   help="which rows carry a picture of the rectangle")
    g.add_argument("-w", "--width", type=int, default=520,
                   help="on-screen width in px of a full-text-width rectangle; "
                        "everything scales from this, and the viewer has a "
                        "0.5x-4x zoom slider on top of it")
    g.add_argument("--zoom", type=float, default=1.0,
                   help="initial position of the viewer's zoom slider")
    g.add_argument("--crop-width", type=int, default=1100,
                   help="cap on the embedded raster width; raise it if the "
                        "crops blur when you zoom in, lower it to shrink the file")
    g.add_argument("--oversample", type=float, default=1.8,
                   help="embed crops at this multiple of their display width")
    g.add_argument("--no-sidebar", action="store_true",
                   help="omit the page thumbnails (smaller file)")
    g.add_argument("--thumb-width", type=int, default=116)
    g.add_argument("--jpeg-quality", type=int, default=64)
    g.add_argument("--automerge", action="store_true",
                   help="run the viewer's auto-merge pass as soon as it opens")
    g.add_argument("--ignore-case", action="store_true")
    g.add_argument("--ignore-punctuation", action="store_true")
    g.add_argument("--ignore-symbols", action="store_true",
                   help="fold tokens with no letters or digits into one wildcard")
    g.add_argument("--no-ignore-word-splits", action="store_true",
                   help="stop treating `instance-optimal` vs `instance optimal` as equal")
    g.add_argument("--filter-regex", default="",
                   help="regex stripped from each token before comparing "
                        "(the text itself is unchanged), e.g. '\\[[0-9, ]+\\]' "
                        "to ignore numeric citations")
    g.add_argument("-q", "--quiet", action="store_true")
    return ap


def run(argv: List[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))
    t0 = time.time()

    seg = SegmentParams(col_gap=args.col_gap, row_gap=args.row_gap,
                        para_gap=args.para_gap, indent=args.indent,
                        drop_running_heads=not args.keep_running_heads)
    common = dict(dpi=args.dpi, seg=seg, text_backend=args.text_backend,
                  render_backend=args.render_backend, normalise=args.normalise,
                  max_pages=args.max_pages, dehyphenate=not args.no_dehyphenate,
                  progress=log)
    A = build_document(args.old, **common)
    B = build_document(args.new, **common)

    td = None
    if args.mode == "visual":
        mt = 0.75 if args.match_threshold is None else args.match_threshold
        et = 0.90 if args.equal_threshold is None else args.equal_threshold
        sim = similarity_matrix(A, B)
        pairs = align(sim, mt, et)
        if not args.no_moves:
            pairs = detect_moves(pairs, sim, threshold=max(et, 0.90))
        stats = {"blocks_a": len(A.blocks), "blocks_b": len(B.blocks),
                 "words_a": len(A.tokens), "words_b": len(B.tokens),
                 "changed_fraction": 0.0}
    else:
        mt = 0.30 if args.match_threshold is None else args.match_threshold
        et = 0.999 if args.equal_threshold is None else args.equal_threshold
        td = diff_text(A, B, match_threshold=mt, equal_threshold=et,
                       find_moves=not args.no_moves)
        pairs = td.pairs
        stats = summary(A, B, td)

    n_changed = sum(1 for p in pairs if p.status != EQUAL)
    log(f"{n_changed} changed rectangle(s) of {len(pairs)}; "
        f"{time.time() - t0:.1f}s")

    if args.ui == "tk":
        from .ui_tk import launch
        launch(A, B, pairs, td, args.mode)
        return 0

    if args.ui == "none" and not args.out:
        _print_text_summary(A, B, pairs, stats)
        return 0

    out = args.out or _default_out(args.old, args.new, args.mode)
    opt = ReportOptions(mode=args.mode, page_width=args.width, zoom=args.zoom,
                        max_crop_width=args.crop_width, oversample=args.oversample,
                        jpeg_quality=args.jpeg_quality,
                        crops="all" if args.mode == "visual" else args.crops,
                        sidebar=not args.no_sidebar, thumb_width=args.thumb_width,
                        ignore_case=args.ignore_case,
                        ignore_punctuation=args.ignore_punctuation,
                        ignore_symbols=args.ignore_symbols,
                        ignore_word_splits=not args.no_ignore_word_splits,
                        filter_regex=args.filter_regex, automerge=args.automerge)
    html = build_html(A, B, pairs, td, stats, opt)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    log(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    if args.ui == "html" and not args.no_open:
        webbrowser.open("file://" + os.path.abspath(out))
    return 0


def _default_out(a: str, b: str, mode: str) -> str:
    sa = os.path.splitext(os.path.basename(a))[0]
    sb = os.path.splitext(os.path.basename(b))[0]
    return f"pdfdiff-{sa}-vs-{sb}-{mode}.html"


def _print_text_summary(A, B, pairs, stats) -> None:
    for p in pairs:
        if p.status == EQUAL:
            continue
        la = A.blocks[p.left] if p.left is not None else None
        lb = B.blocks[p.right] if p.right is not None else None
        where = []
        if la is not None:
            where.append(f"A p.{la.page + 1}")
        if lb is not None:
            where.append(f"B p.{lb.page + 1}")
        txt = (la.text if la is not None else lb.text)[:90].replace("\n", " ")
        print(f"{p.status:8s} {'/'.join(where):14s} {txt}")
    print(f"\n{stats}")


if __name__ == "__main__":
    raise SystemExit(run())
