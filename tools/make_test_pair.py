#!/usr/bin/env python3
"""Build a *re-typeset* variant of a PDF with a known set of edits.

Useful when you want a hard test case (layout completely different, content
almost the same) without hunting for a real preprint/publisher pair, and
because the edits are scripted you have ground truth for what the tool should
report.

    python tools/make_test_pair.py in.pdf out.pdf [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf

from pdfdiff.document import build_document
from pdfdiff.segment import SegmentParams

EDITS = {
    "insert_paragraph": (
        "We remark that the construction above can be carried out in linear "
        "time in the size of the input, which is asymptotically optimal; a "
        "matching lower bound follows from a simple adversary argument that we "
        "omit for reasons of space."
    ),
    "replacements": [
        ("instance-optimal", "instance optimal"),
        ("preferential attachment", "preferential-attachment"),
        ("wavelet tree", "wavelet-tree structure"),
        ("O(lg n) time", "O(log n) time"),
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dpi", type=float, default=110.0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    doc = build_document(args.src, dpi=args.dpi, seg=SegmentParams(),
                         normalise="basic", progress=print)
    paras = [b.text for b in doc.blocks if b.n_words >= 4]

    truth = {"deleted": [], "inserted": [], "edited": [], "moved": []}

    # 1. drop two paragraphs
    for _ in range(2):
        i = rng.randrange(5, len(paras) - 5)
        truth["deleted"].append(paras.pop(i)[:80])

    # 2. insert one new paragraph
    i = rng.randrange(5, len(paras) - 5)
    paras.insert(i, EDITS["insert_paragraph"])
    truth["inserted"].append(EDITS["insert_paragraph"][:80])

    # 3. small in-paragraph edits
    for old, new in EDITS["replacements"]:
        for k, p in enumerate(paras):
            if old in p:
                paras[k] = p.replace(old, new)
                truth["edited"].append({"block": k, "old": old, "new": new})
                break

    # 4. swap two distant paragraphs (tests move detection)
    i = rng.randrange(5, len(paras) // 2)
    j = rng.randrange(len(paras) // 2 + 5, len(paras) - 3)
    paras[i], paras[j] = paras[j], paras[i]
    truth["moved"] += [paras[i][:60], paras[j][:60]]

    # typeset with a different page size, font and measure than the original
    out = pymupdf.open()
    W, H = pymupdf.paper_size("a4")
    margin = 64
    page = out.new_page(width=W, height=H)
    y = margin
    box_w = W - 2 * margin
    for p in paras:
        html = ("<p style='font-family:sans-serif;font-size:11px;"
                "text-align:justify;text-indent:14px;margin:0'>"
                + escape(p) + "</p>")
        while True:
            rect = pymupdf.Rect(margin, y, margin + box_w, H - margin)
            if rect.height < 24:
                page = out.new_page(width=W, height=H)
                y = margin
                continue
            spare, _ = page.insert_htmlbox(rect, html)
            if spare < 0:  # did not fit
                page = out.new_page(width=W, height=H)
                y = margin
                continue
            y = H - margin - spare + 6
            break
    out.save(args.dst, garbage=3, deflate=True)
    Path(args.dst).with_suffix(".truth.json").write_text(json.dumps(truth, indent=2))
    print(f"wrote {args.dst} ({out.page_count} pages) and ground truth")
    return 0


def escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


if __name__ == "__main__":
    raise SystemExit(main())
