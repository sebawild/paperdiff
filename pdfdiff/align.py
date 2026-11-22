"""Monotone alignment of two sequences under a *fuzzy* equality.

`difflib` needs hashable, exactly-equal elements; rectangles are never exactly
equal, so we do the obvious thing instead: a Needleman-Wunsch style DP that
maximises the total of (similarity - threshold) over a monotone matching.
Pairs below the threshold contribute negatively and are therefore never matched
unless they are cheap filler, which gives a diff-like alignment where "similar
enough" plays the role of "equal line".

Cost is O(n*m) time and memory; for a 20 page paper that is ~250x250.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

EQUAL = "equal"
CHANGED = "changed"
DELETED = "deleted"
INSERTED = "inserted"
MOVED = "moved"


@dataclass
class Pair:
    left: Optional[int]
    right: Optional[int]
    status: str
    score: float = 0.0
    #: for MOVED pairs: which side this row *sits on*.  A move produces two
    #: rows -- one where the text used to be, one where it now is -- and each
    #: renders only its own side, with a pointer to the partner.
    moved_side: Optional[str] = None
    partner: Optional[int] = None


def align(sim: np.ndarray, match_threshold: float = 0.55,
          equal_threshold: float = 0.92) -> List[Pair]:
    """Align rows against columns of a similarity matrix in [0, 1]."""
    n, m = sim.shape
    if n == 0 and m == 0:
        return []
    if n == 0:
        return [Pair(None, j, INSERTED) for j in range(m)]
    if m == 0:
        return [Pair(i, None, DELETED) for i in range(n)]

    gain = sim - match_threshold
    dp = np.zeros((n + 1, m + 1), dtype=np.float32)
    # 0 = diagonal (match), 1 = up (delete), 2 = left (insert)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    bt[0, 1:] = 2
    bt[1:, 0] = 1
    for i in range(1, n + 1):
        gi = gain[i - 1]
        prev, cur = dp[i - 1], dp[i]
        bti = bt[i]
        for j in range(1, m + 1):
            d = prev[j - 1] + gi[j - 1]
            u = prev[j]
            l = cur[j - 1]
            if d >= u and d >= l:
                cur[j] = d
                bti[j] = 0
            elif u >= l:
                cur[j] = u
                bti[j] = 1
            else:
                cur[j] = l
                bti[j] = 2

    out: List[Pair] = []
    i, j = n, m
    while i > 0 or j > 0:
        b = bt[i, j]
        if b == 0:
            s = float(sim[i - 1, j - 1])
            out.append(Pair(i - 1, j - 1, EQUAL if s >= equal_threshold else CHANGED, s))
            i, j = i - 1, j - 1
        elif b == 1:
            out.append(Pair(i - 1, None, DELETED))
            i -= 1
        else:
            out.append(Pair(None, j - 1, INSERTED))
            j -= 1
    out.reverse()
    return out


def detect_moves(pairs: List[Pair], sim: np.ndarray,
                 threshold: float = 0.75) -> List[Pair]:
    """Re-pair unmatched blocks that are similar but out of order.

    Paper revisions move paragraphs around; a plain diff reports those twice, as
    a deletion and an unrelated insertion.  We greedily rematch leftovers above
    a (deliberately high) similarity and tag them `moved`, keeping them in place
    but recording the partner so the viewer can link them.
    """
    dels = [p for p in pairs if p.status == DELETED]
    inss = [p for p in pairs if p.status == INSERTED]
    if not dels or not inss:
        return pairs
    cand = []
    for p in dels:
        for q in inss:
            s = float(sim[p.left, q.right])
            if s >= threshold:
                cand.append((s, p, q))
    cand.sort(key=lambda t: -t[0])
    used_l, used_r = set(), set()
    for s, p, q in cand:
        if p.left in used_l or q.right in used_r:
            continue
        used_l.add(p.left)
        used_r.add(q.right)
        p.status, p.moved_side, p.partner, p.score = MOVED, "left", q.right, s
        q.status, q.moved_side, q.partner, q.score = MOVED, "right", p.left, s
    return pairs
