"""Mode 2: word-level diff of the extracted text.

Layout-independent by construction: we diff the *token stream*, never lines, so
reflow, different column widths, different hyphenation and different page
breaks are invisible.  What comes out is

  * `word_ops`   -- difflib opcodes over the two token streams (the actual diff)
  * `block_sim`  -- how many tokens each rectangle of A shares with each
                    rectangle of B, normalised; this is what lets us align the
                    two texts *paragraph by paragraph* for a meld-like view and
                    to answer "which rectangle in the other PDF corresponds to
                    the text I just selected?"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .align import (CHANGED, DELETED, EQUAL, INSERTED, MOVED, Pair, align,
                    detect_moves)
from .document import Document, Token


@dataclass
class Span:
    """A character range of Document.text with a diff status."""
    start: int
    end: int
    status: str  # equal | insert | delete | replace


@dataclass
class TextDiff:
    ops: List[Tuple[str, int, int, int, int]]
    block_sim: np.ndarray
    pairs: List[Pair]
    left_spans: List[Span]
    right_spans: List[Span]
    n_equal: int = 0
    n_changed: int = 0


def _matcher(a: Document, b: Document) -> SequenceMatcher:
    ka = [t.key for t in a.tokens]
    kb = [t.key for t in b.tokens]
    return SequenceMatcher(a=ka, b=kb, autojunk=False)


def block_similarity(a: Document, b: Document,
                     sm: Optional[SequenceMatcher] = None) -> Tuple[np.ndarray, list]:
    """Token-overlap similarity between the rectangles of the two documents."""
    sm = sm or _matcher(a, b)
    ops = sm.get_opcodes()
    n, m = len(a.blocks), len(b.blocks)
    counts = np.zeros((n, m), dtype=np.float32)
    for tag, i1, i2, j1, j2 in ops:
        if tag != "equal":
            continue
        for k in range(i2 - i1):
            counts[a.tokens[i1 + k].block, b.tokens[j1 + k].block] += 1.0
    la = np.array([max(1, b_.n_words) for b_ in a.blocks], dtype=np.float32)
    lb = np.array([max(1, b_.n_words) for b_ in b.blocks], dtype=np.float32)
    denom = np.maximum(la[:, None], lb[None, :])
    return counts / denom, ops


def bag_similarity(a: Document, b: Document) -> np.ndarray:
    """Order-free token-multiset similarity, used only for move detection."""
    from collections import Counter

    ca = [Counter(t.key for t in a.tokens if t.block == i) for i in range(len(a.blocks))]
    # bucket tokens per block once instead of scanning per block
    ca = [Counter() for _ in a.blocks]
    for t in a.tokens:
        ca[t.block][t.key] += 1
    cb = [Counter() for _ in b.blocks]
    for t in b.tokens:
        cb[t.block][t.key] += 1
    n, m = len(ca), len(cb)
    out = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        if not ca[i]:
            continue
        si = sum(ca[i].values())
        for j in range(m):
            if not cb[j]:
                continue
            inter = sum((ca[i] & cb[j]).values())
            out[i, j] = 2.0 * inter / (si + sum(cb[j].values()))
    return out


def _spans_from_ops(doc: Document, ops, side: str) -> List[Span]:
    """Turn token opcodes into character spans over the document text."""
    spans: List[Span] = []
    toks = doc.tokens
    for tag, i1, i2, j1, j2 in ops:
        lo, hi = (i1, i2) if side == "a" else (j1, j2)
        if lo == hi:
            continue
        status = {"equal": "equal", "replace": "replace",
                  "delete": "delete", "insert": "insert"}[tag]
        if side == "a" and tag == "insert":
            continue
        if side == "b" and tag == "delete":
            continue
        # one span per contiguous run inside the same block
        cur_block = toks[lo].block
        start = toks[lo].start
        end = toks[lo].end
        for k in range(lo + 1, hi):
            t = toks[k]
            if t.block != cur_block:
                spans.append(Span(start, end, status))
                cur_block, start = t.block, t.start
            end = t.end
        spans.append(Span(start, end, status))
    return spans


def diff_text(a: Document, b: Document, match_threshold: float = 0.30,
              equal_threshold: float = 0.999, find_moves: bool = True) -> TextDiff:
    sm = _matcher(a, b)
    sim, ops = block_similarity(a, b, sm)
    pairs = align(sim, match_threshold=match_threshold,
                  equal_threshold=equal_threshold)
    if find_moves:
        pairs = detect_moves(pairs, bag_similarity(a, b), threshold=0.80)
    left = _spans_from_ops(a, ops, "a")
    right = _spans_from_ops(b, ops, "b")
    n_eq = sum(1 for p in pairs if p.status == EQUAL)
    return TextDiff(ops=ops, block_sim=sim, pairs=pairs,
                    left_spans=left, right_spans=right,
                    n_equal=n_eq, n_changed=len(pairs) - n_eq)


def inline_ops(a: Document, b: Document, ia: int, ib: int):
    """Word-level opcodes for a single aligned rectangle pair."""
    ta = [t for t in a.tokens if t.block == ia]
    tb = [t for t in b.tokens if t.block == ib]
    sm = SequenceMatcher(a=[t.key for t in ta], b=[t.key for t in tb], autojunk=False)
    return ta, tb, sm.get_opcodes()


def token_index_by_block(doc: Document) -> Dict[int, List[Token]]:
    out: Dict[int, List[Token]] = {}
    for t in doc.tokens:
        out.setdefault(t.block, []).append(t)
    return out


def summary(a: Document, b: Document, td: TextDiff) -> dict:
    ins = dele = rep = eq = 0
    for tag, i1, i2, j1, j2 in td.ops:
        if tag == "equal":
            eq += i2 - i1
        elif tag == "insert":
            ins += j2 - j1
        elif tag == "delete":
            dele += i2 - i1
        else:
            rep += max(i2 - i1, j2 - j1)
    total = max(1, len(a.tokens))
    return {
        "words_a": len(a.tokens), "words_b": len(b.tokens),
        "equal": eq, "inserted": ins, "deleted": dele, "replaced": rep,
        "changed_fraction": (ins + dele + rep) / total,
        "blocks_a": len(a.blocks), "blocks_b": len(b.blocks),
    }
