"""A self-contained, interactive HTML diff viewer.

Everything the viewer needs travels inside the file: the tokens of every
rectangle, the crops as inline JPEGs, page thumbnails and the alignment.  Rows
are rendered *in the browser* from that model rather than baked into the HTML,
which is what makes the interesting part possible: when you merge two
rectangles, the word diff is recomputed on the spot instead of needing another
run of the tool.

Still one file, still no server.
"""

from __future__ import annotations

import base64
import html
import io
import json
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PIL import Image

from .align import CHANGED, DELETED, EQUAL, INSERTED, MOVED, Pair
from .document import Block, Document
from .textdiff import TextDiff


@dataclass
class ReportOptions:
    mode: str = "text"
    #: on-screen width, in CSS px, of a rectangle spanning the full text width.
    #: Everything else scales proportionally, so the type size is the same in
    #: every crop and a half-width rectangle shows at half width.
    page_width: int = 520
    #: initial value of the zoom slider (0.5x .. 4x of page_width).
    zoom: float = 1.0
    #: crops are embedded at `oversample` times their base display width, so
    #: that zooming in stays sharp; this caps the resulting raster width.
    max_crop_width: int = 1100
    oversample: float = 1.8
    jpeg_quality: int = 64
    crops: str = "all"          # all | changed | none
    sidebar: bool = True
    thumb_width: int = 116
    #: initial state of the viewer's text filters (all applied to the diff
    #: keys only; the raw text is always what gets displayed)
    ignore_case: bool = False
    ignore_punctuation: bool = False
    ignore_symbols: bool = False
    ignore_word_splits: bool = True
    filter_regex: str = ""
    #: run the auto-merge pass as soon as the report opens
    automerge: bool = False


# --------------------------------------------------------------------------
# images
# --------------------------------------------------------------------------

def _jpeg(img: Image.Image, quality: int) -> str:
    if img.mode not in ("L", "RGB"):
        img = img.convert("L")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _crop_data(arr: np.ndarray, css_w: int, opt: ReportOptions) -> Optional[str]:
    if arr.size == 0:
        return None
    img = Image.fromarray(arr)
    target = int(min(opt.max_crop_width, max(60, opt.oversample * css_w)))
    if img.width > target:
        img = img.resize((target, max(1, round(img.height * target / img.width))),
                         Image.LANCZOS)
    return _jpeg(img, opt.jpeg_quality)


def _thumb(arr: np.ndarray, width: int) -> str:
    img = Image.fromarray(arr)
    h = max(1, round(img.height * width / img.width))
    return _jpeg(img.resize((width, h), Image.LANCZOS), 55)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------

def _doc_model(doc: Document, opt: ReportOptions, want_crop) -> dict:
    pages = []
    for pg in doc.pages:
        h, w = pg.image.shape
        pages.append({"w": w, "h": h,
                      "t": _thumb(pg.image, opt.thumb_width) if opt.sidebar else None})

    blocks = []
    for b in doc.blocks:
        rects = b.rects or [b.rect]
        pagenos = b.pages or [b.page]
        pw = doc.pages[b.page].image.shape[1]
        css_w = max(40, round(b.rect.w / pw * opt.page_width))
        blocks.append({
            "p": b.page,
            "k": b.rect.kind,
            "w": css_w,
            # every piece, as page index plus fractional coordinates, so the
            # page map can highlight a paragraph that spans a page break
            "boxes": [[pn,
                       round(r.x0 / pages[pn]["w"], 5), round(r.y0 / pages[pn]["h"], 5),
                       round(r.x1 / pages[pn]["w"], 5), round(r.y1 / pages[pn]["h"], 5)]
                      for pn, r in zip(pagenos, rects)],
            "raw": [w.text for w in b.words],
            "img": _crop_data(doc.crop(b), css_w, opt) if want_crop(b) else None,
        })
    return {"path": doc.path, "pages": pages, "blocks": blocks}


def _keys(doc: Document) -> List[List[str]]:
    out: List[List[str]] = [[] for _ in doc.blocks]
    for t in doc.tokens:
        out[t.block].append(t.key)
    return out


def build_model(a: Document, b: Document, pairs: List[Pair], stats: dict,
                opt: ReportOptions) -> dict:
    ch_l = {p.left for p in pairs if p.status != EQUAL and p.left is not None}
    ch_r = {p.right for p in pairs if p.status != EQUAL and p.right is not None}

    def want(changed):
        def f(blk: Block) -> bool:
            if opt.crops == "none":
                return False
            if opt.crops == "all":
                return True
            return blk.index in changed
        return f

    ma = _doc_model(a, opt, want(ch_l))
    mb = _doc_model(b, opt, want(ch_r))
    for blocks, keys in ((ma["blocks"], _keys(a)), (mb["blocks"], _keys(b))):
        for blk, k in zip(blocks, keys):
            blk["key"] = k

    rows = [{"l": p.left, "r": p.right, "s": p.status, "sc": round(float(p.score), 3),
             "ms": p.moved_side, "pn": p.partner} for p in pairs]
    return {"mode": opt.mode, "a": ma, "b": mb, "rows": rows,
            "opt": {"zoom": opt.zoom, "sidebar": opt.sidebar,
                    "thumb": opt.thumb_width, "automerge": opt.automerge,
                    "filters": {"case": opt.ignore_case,
                                "punct": opt.ignore_punctuation,
                                "symbols": opt.ignore_symbols,
                                "splits": opt.ignore_word_splits,
                                "regex": opt.filter_regex}}}


# --------------------------------------------------------------------------
# CSS
# --------------------------------------------------------------------------

CSS = """
:root{
  --bg:#F5EBD9; --pane:#faf6ed; --pane-2:#fcf9f3; --controls:#ecddc5;
  --ink:#46433A; --ink-strong:#38362e; --dim:#6b675c;
  --rule:#b9a793; --rule-soft:#d4c5b4; --rule-strong:#9c866d;
  --accent:#902015; --accent-dark:#6d180f; --accent-soft:#c28577;
  --add:#4a7c3f; --add-bg:#e7efe2;
  --del:#902015; --del-bg:#f3e2dd;
  --mov:#2a6a63; --mov-bg:#e2ece9;
  --changed:#b07d18; --changed-bg:#f7eedc;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,"DejaVu Sans Mono",monospace;
  --sans:Optima,"URW Classico",system-ui,sans-serif;
  --text:texgyrepagella,Palatino,"Palatino Linotype","URWPalladio L",serif;
  --cz:1;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--text);font-size:13px;
  display:flex;flex-direction:column;overflow:hidden}
header{background:var(--pane);border-bottom:1px solid var(--rule);padding:6px 12px;
  display:flex;gap:14px;align-items:center;flex-wrap:wrap;flex:0 0 auto}
.brand{display:flex;flex-direction:column;gap:2px}
header h1{font-family:var(--sans);font-size:16px;margin:0;font-weight:700;
  letter-spacing:.05em;color:var(--accent)}
.tagline{font-family:var(--sans);font-size:10px;color:var(--dim);max-width:290px}
.files{color:var(--dim);display:flex;gap:12px;min-width:0}
.files span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:20vw}
.files b{color:var(--ink)}
.grp{display:flex;gap:4px;align-items:center}
.grp>label{font-family:var(--sans);color:var(--dim);margin-right:2px}
button,.tog{font:inherit;font-family:var(--sans);background:var(--pane);
  border:1px solid var(--rule-soft);border-radius:4px;
  padding:2px 8px;cursor:pointer;color:var(--ink);user-select:none}
button:hover,.tog:hover{background:var(--pane-2);border-color:var(--rule-strong)}
button:focus-visible,.tog:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.tog[aria-pressed="false"]{opacity:.42;text-decoration:line-through}
.tog.s-changed[aria-pressed="true"]{background:var(--changed-bg);border-color:#d5bd85}
.tog.s-inserted[aria-pressed="true"]{background:var(--add-bg);border-color:#a9bb9e}
.tog.s-deleted[aria-pressed="true"]{background:var(--del-bg);border-color:#cba69b}
.tog.s-moved[aria-pressed="true"]{background:var(--mov-bg);border-color:#9cb8b2}
input[type=range]{width:110px;vertical-align:middle;accent-color:var(--accent)}
input[type=text]{font:inherit;font-size:12px;width:96px;padding:2px 5px;border:1px solid var(--rule);
  border-radius:4px;background:var(--pane);color:var(--ink)}
.spacer{margin-left:auto}
#body{flex:1 1 auto;display:flex;min-height:0}
.side{flex:0 0 auto;overflow-y:auto;background:var(--controls);border-right:1px solid var(--rule);
  padding:6px;display:flex;flex-direction:column;gap:6px;align-items:center}
.side.right{border-right:0;border-left:1px solid var(--rule)}
.side.off{display:none}
.pg{position:relative;cursor:pointer;line-height:0;border:1px solid var(--rule);background:#fff}
.pg img{display:block;width:100%}
.pg.cur{outline:2px solid var(--accent)}
.pg .n{position:absolute;top:1px;left:2px;font-size:9px;color:var(--dim);
  background:rgba(255,255,255,.8);padding:0 2px;border-radius:2px;line-height:1.4}
.pg .hl{position:absolute;background:rgba(144,32,21,.22);outline:1px solid var(--accent);
  pointer-events:none}
main{flex:1 1 auto;overflow-y:auto;padding:6px 8px 50vh}
.row{display:flex;align-items:stretch;margin:3px 0;scroll-margin-top:12px}
.cell{flex:1 1 0;min-width:0;background:var(--pane);border:1px solid var(--rule-soft);
  padding:6px 9px;font-family:var(--text);font-size:14px;line-height:1.45}
.cell.empty{background:repeating-linear-gradient(135deg,#faf6ed,#faf6ed 6px,#f1e7d6 6px,#f1e7d6 12px);
  border-style:dashed}
.gut{flex:0 0 30px;display:flex;flex-direction:column;align-items:center;justify-content:center;
  color:var(--dim);font-size:11px;user-select:none;gap:3px}
.gut .m{cursor:pointer;border:1px solid transparent;border-radius:3px;padding:0 3px;font-size:11px}
.gut .m:hover{border-color:var(--rule);background:var(--pane);color:var(--mov)}
.row[data-s="equal"] .cell{opacity:.6}
.row[data-s="changed"] .cell{border-color:#d5bd85;background:#fcf7ed}
.row[data-s="inserted"] .cell:last-child{border-color:#a9bb9e;background:#f3f6ef}
.row[data-s="deleted"] .cell:first-child{border-color:#cba69b;background:#faf1ee}
.row[data-s="moved"] .cell{border-color:#9cb8b2;background:#f1f6f4}
.row.sel .cell{box-shadow:0 0 0 2px var(--accent) inset}
.row.merged .gut{color:var(--mov);font-weight:700}
ins{background:var(--add-bg);color:#355d33;text-decoration:none;border-radius:2px;padding:0 1px}
del{background:var(--del-bg);color:var(--del);text-decoration:line-through;border-radius:2px;padding:0 1px}
.meta{font-family:var(--mono);font-size:10px;color:var(--dim);margin-bottom:3px}
.meta .mv{color:var(--mov);font-weight:600}
.meta .kind{border:1px solid var(--rule);border-radius:3px;padding:0 3px}
.crop{margin-top:5px;border-top:1px dotted var(--rule);padding-top:5px}
.crop img,.cell>img{display:block;background:#fff;margin-bottom:2px}
.nocrop{color:var(--dim);font-style:italic;font-size:11px}
footer{flex:0 0 auto;background:var(--pane);border-top:1px solid var(--rule);padding:4px 12px;
  color:var(--dim);font-size:11px;display:flex;gap:14px;flex-wrap:wrap}
kbd{font-family:var(--mono);border:1px solid var(--rule);border-bottom-width:2px;
  border-radius:3px;padding:0 4px;background:var(--pane-2)}
"""

# --------------------------------------------------------------------------
# JS  (ES5 on purpose: it also has to render in older engines)
# --------------------------------------------------------------------------

JS = r"""
var M = JSON.parse(document.getElementById('model').textContent);
var A = M.a, B = M.b, THUMB = M.opt.thumb;
var groups = M.rows.map(function (_, i) { return [i]; });   // the merge state
var sel = 0;
var show = {equal:false, changed:true, inserted:true, deleted:true, moved:true,
            text:true, graphic:true, furniture:false};
var showCrops = true;
var main = document.getElementById('main');
var rowEls = [];

/* ---- text filters, applied before the diff (meld's "ignore" options) -----
   The raw token is always what gets displayed; only the *key* the diff
   compares is filtered.  Whitespace needs no option: tokens are already
   whitespace-split, so runs of spaces, newlines and column breaks can never
   reach the comparison. */
var F = M.opt.filters;
var customRe = null;
var keyCache = {};                       /* blockKey -> filtered key array */
var PUNCT = /[^0-9A-Za-zÀ-ɏͰ-Ͽ]+/g;
var ALNUM = /[0-9A-Za-zÀ-ɏͰ-Ͽ]/;

function filterSig() {
  return (F.case?'c':'') + (F.punct?'p':'') + (F.symbols?'s':'') +
         (F.splits?'w':'') + '|' + (F.regex || '');
}
function compileRe() {
  customRe = null;
  if (!F.regex) return;
  try { customRe = new RegExp(F.regex, 'g'); }
  catch (e) { customRe = null; }
  var el = document.getElementById('rxin');
  if (el) el.style.background = (F.regex && !customRe) ? '#fbe1df' : '';
}
function keyOf(raw) {
  var s = raw;
  if (F.case) s = s.toLowerCase();
  if (customRe) { customRe.lastIndex = 0; s = s.replace(customRe, ''); }
  if (F.punct) s = s.replace(PUNCT, '');
  if (F.symbols && !ALNUM.test(s)) s = '\u00b7';
  return s;
}
function keysOf(which, bi) {
  var ck = which + bi + '@' + filterSig();
  var hit = keyCache[ck];
  if (hit) return hit;
  var doc = which === 'a' ? A : B, raw = doc.blocks[bi].raw, out = new Array(raw.length);
  for (var i = 0; i < raw.length; i++) out[i] = keyOf(raw[i]);
  keyCache[ck] = out;
  return out;
}

/* word diff (LCS) -- the job difflib does server-side, redone here so that
   merging two rectangles can recompute the diff without another run. */
function diffOps(x, y) {
  var n = x.length, m = y.length, i, j;
  if (n * m > 4000000) return [['replace', 0, n, 0, m]];
  var dp = new Int32Array((n + 1) * (m + 1));
  for (i = n - 1; i >= 0; i--)
    for (j = m - 1; j >= 0; j--)
      dp[i * (m + 1) + j] = x[i] === y[j]
        ? dp[(i + 1) * (m + 1) + j + 1] + 1
        : Math.max(dp[(i + 1) * (m + 1) + j], dp[i * (m + 1) + j + 1]);
  var ops = [];
  function push(tag, i1, i2, j1, j2) {
    if (i1 === i2 && j1 === j2) return;
    var last = ops[ops.length - 1];
    if (last && last[0] === tag) { last[2] = i2; last[4] = j2; }
    else ops.push([tag, i1, i2, j1, j2]);
  }
  i = 0; j = 0;
  while (i < n && j < m) {
    if (x[i] === y[j]) { push('equal', i, i + 1, j, j + 1); i++; j++; }
    else if (dp[(i + 1) * (m + 1) + j] >= dp[i * (m + 1) + j + 1]) {
      push('delete', i, i + 1, j, j); i++;
    } else { push('insert', i, i, j, j + 1); j++; }
  }
  push('delete', i, n, j, j);
  push('insert', n, n, j, m);
  return ops;
}

function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/* one merge group, flattened to a virtual block per side */
function side(doc, idxs) {
  var raw = [], key = [], boxes = [], imgs = [], kinds = {}, page = null;
  var which = doc === A ? 'a' : 'b';
  for (var t = 0; t < idxs.length; t++) {
    var b = doc.blocks[idxs[t]];
    raw = raw.concat(b.raw); key = key.concat(keysOf(which, idxs[t]));
    boxes = boxes.concat(b.boxes);
    if (b.img) imgs.push([b.img, b.w]);
    kinds[b.k] = 1;
    if (page === null) page = b.p;
  }
  var kl = []; for (var k in kinds) kl.push(k);
  return {raw:raw, key:key, boxes:boxes, imgs:imgs, page:page, kinds:kl, n:idxs.length};
}

function groupSides(g) {
  var L = [], R = [];
  for (var t = 0; t < g.length; t++) {
    var r = M.rows[g[t]];
    if (r.s === 'moved') {              /* a move shows on its own side only */
      if (r.ms === 'left' && r.l !== null) L.push(r.l);
      if (r.ms === 'right' && r.r !== null) R.push(r.r);
    } else {
      if (r.l !== null) L.push(r.l);
      if (r.r !== null) R.push(r.r);
    }
  }
  return [L.length ? side(A, L) : null, R.length ? side(B, R) : null];
}

/* Tokens whose key filtered down to nothing (bare punctuation, once "ignore
   punctuation" is on) take no part in the diff but must still be displayed, so
   we diff the kept subsequence and map the opcodes back onto raw indices.
   Boundaries are chosen so a dropped token joins the group *before* it. */
function prep(key) {
  var idx = [], k = [];
  for (var i = 0; i < key.length; i++) if (key[i] !== '') { idx.push(i); k.push(key[i]); }
  return {idx: idx, k: k, n: key.length};
}
function bound(p, f) {
  if (f <= 0) return 0;
  return f >= p.idx.length ? p.n : p.idx[f];
}

/* "ignore word splits": a deletion immediately followed by an insertion whose
   keys concatenate to the same string is a tokenisation difference, not an
   edit -- `instance-optimal` vs `instance optimal`, `Hˆk` vs `H ˆk`. */
function repairSplits(ops, x, y) {
  for (var i = 0; i + 1 < ops.length; i++) {
    var a = ops[i], b = ops[i + 1];
    if (!((a[0] === 'delete' && b[0] === 'insert') ||
          (a[0] === 'insert' && b[0] === 'delete'))) continue;
    var d = a[0] === 'delete' ? a : b, n = a[0] === 'delete' ? b : a;
    /* compare with punctuation stripped, so that the hyphen in
       `instance-optimal` does not defeat the very case this is here for */
    if (x.slice(d[1], d[2]).join('').replace(PUNCT, '') !==
        y.slice(n[3], n[4]).join('').replace(PUNCT, '')) continue;
    ops.splice(i, 2, ['equal', Math.min(a[1], b[1]), Math.max(a[2], b[2]),
                              Math.min(a[3], b[3]), Math.max(a[4], b[4])]);
  }
  return ops;
}

function rowDiff(l, r) {
  if (!l || !r) {
    var s = l || r, n = s ? s.raw.length : 0;
    return {ops: [[l ? 'delete' : 'insert', 0, l ? n : 0, 0, r ? n : 0]],
            sim: 0, equal: false};
  }
  var pa = prep(l.key), pb = prep(r.key);
  var ops = diffOps(pa.k, pb.k);
  if (F.splits) ops = repairSplits(ops, pa.k, pb.k);
  var matched = 0, allEq = true, out = [];
  for (var i = 0; i < ops.length; i++) {
    var o = ops[i];
    if (o[0] === 'equal') matched += o[2] - o[1]; else allEq = false;
    out.push([o[0], bound(pa, o[1]), bound(pa, o[2]), bound(pb, o[3]), bound(pb, o[4])]);
  }
  var denom = Math.max(pa.k.length, pb.k.length);
  return {ops: out, sim: denom ? matched / denom : 1, equal: allEq};
}

function groupStatus(g, l, r, d) {
  if (g.length === 1 && M.rows[g[0]].s === 'moved') return 'moved';
  if (!l) return 'inserted';
  if (!r) return 'deleted';
  return d.equal ? 'equal' : 'changed';
}

function markup(toks, ops, which) {
  var out = [];
  for (var k = 0; k < ops.length; k++) {
    var o = ops[k], lo = which === 'a' ? o[1] : o[3], hi = which === 'a' ? o[2] : o[4];
    if (lo === hi) continue;
    var txt = esc(toks.slice(lo, hi).join(' '));
    if (o[0] === 'equal') out.push(txt);
    else if (which === 'a') out.push('<del>' + txt + '</del>');
    else out.push('<ins>' + txt + '</ins>');
  }
  return out.join(' ');
}

function cropHTML(s) {
  if (!s || !s.imgs.length) return '';
  var h = '';
  for (var i = 0; i < s.imgs.length; i++)
    h += '<img loading="lazy" style="width:calc(var(--cz) * ' + s.imgs[i][1] +
         'px)" src="' + s.imgs[i][0] + '">';
  return h;
}

function metaHTML(s, row, which) {
  if (!s) return '&nbsp;';
  var pages = {}, pl = [], out = [];
  for (var i = 0; i < s.boxes.length; i++) pages[s.boxes[i][0] + 1] = 1;
  for (var p in pages) pl.push(p);
  out.push('p.' + pl.join(',') + (s.n > 1 ? ' &middot; ' + s.n + ' rects' : ''));
  for (var k = 0; k < s.kinds.length; k++)
    if (s.kinds[k] !== 'text') out.push('<span class="kind">' + s.kinds[k] + '</span>');
  if (row && row.s === 'moved' && row.pn !== null && row.pn !== undefined) {
    var other = row.ms === 'left' ? B.blocks[row.pn] : A.blocks[row.pn];
    if (other) out.push('<span class="mv">moved ' +
      (row.ms === 'left' ? 'to' : 'from') + ' p.' + (other.p + 1) + '</span>');
  }
  return out.join(' &middot; ');
}

function visible(status, l, r) {
  if (!show[status]) return false;
  var kinds = (l ? l.kinds : []).concat(r ? r.kinds : []);
  if (!kinds.length) return true;
  for (var i = 0; i < kinds.length; i++) if (show[kinds[i]]) return true;
  return false;
}

function render() {
  var frag = document.createDocumentFragment();
  rowEls = [];
  for (var gi = 0; gi < groups.length; gi++) {
    var g = groups[gi], sides = groupSides(g), l = sides[0], r = sides[1];
    var d = rowDiff(l, r);
    var st = groupStatus(g, l, r, d), row = g.length === 1 ? M.rows[g[0]] : null;
    var el = document.createElement('div');
    el.className = 'row' + (g.length > 1 ? ' merged' : '');
    el.setAttribute('data-s', st);
    if (!visible(st, l, r)) el.style.display = 'none';

    var la = '', lb = '';
    if (M.mode !== 'visual') {
      if (l && r) {
        la = markup(l.raw, d.ops, 'a'); lb = markup(r.raw, d.ops, 'b');
      } else {
        la = l ? (st === 'equal' || st === 'moved' ? esc(l.raw.join(' '))
                  : '<del>' + esc(l.raw.join(' ')) + '</del>') : '';
        lb = r ? (st === 'equal' || st === 'moved' ? esc(r.raw.join(' '))
                  : '<ins>' + esc(r.raw.join(' ')) + '</ins>') : '';
      }
    }
    var ca = cropHTML(l), cb = cropHTML(r);
    if (M.mode === 'visual') {
      la = ca || (l ? '<span class="nocrop">[no crop embedded]</span>' : '');
      lb = cb || (r ? '<span class="nocrop">[no crop embedded]</span>' : '');
    } else if (showCrops) {
      if (ca) la += '<div class="crop">' + ca + '</div>';
      if (cb) lb += '<div class="crop">' + cb + '</div>';
    }
    var glyph = {equal:'=', changed:'~', deleted:'\u2212', inserted:'+', moved:'\u21c4'}[st];
    el.innerHTML =
      '<div class="cell' + (l ? '' : ' empty') + '"><div class="meta">' +
        metaHTML(l, row, 'a') + '</div>' + la + '</div>' +
      '<div class="gut"><span title="similarity ' + d.sim.toFixed(2) + '">' + glyph + '</span>' +
        (gi + 1 < groups.length ? '<span class="m" data-merge="' + gi +
          '" title="merge with the row below (m)">\u2913</span>' : '') +
        (g.length > 1 ? '<span class="m" data-split="' + gi +
          '" title="undo merge (u)">\u2911</span>' : '') +
      '</div>' +
      '<div class="cell' + (r ? '' : ' empty') + '"><div class="meta">' +
        metaHTML(r, row, 'b') + '</div>' + lb + '</div>';
    frag.appendChild(el);
    rowEls.push(el);
  }
  main.innerHTML = '';
  main.appendChild(frag);
  var n = 0;
  for (var i = 0; i < rowEls.length; i++)
    if (rowEls[i].getAttribute('data-s') !== 'equal') n++;
  document.getElementById('nchanged').textContent = n;
  document.getElementById('nrows').textContent = rowEls.length;
  if (sel >= groups.length) sel = groups.length - 1;
  markSel();
}

function changedRows() {
  var out = [];
  for (var i = 0; i < rowEls.length; i++)
    if (rowEls[i].getAttribute('data-s') !== 'equal' && rowEls[i].style.display !== 'none')
      out.push(i);
  return out;
}

/* ---- page map ---------------------------------------------------------- */
function buildSide(doc, id) {
  var host = document.getElementById(id);
  if (!doc.pages.length || !doc.pages[0].t) { host.className += ' off'; return; }
  var h = '';
  for (var i = 0; i < doc.pages.length; i++)
    h += '<div class="pg" data-p="' + i + '" style="width:' + THUMB + 'px">' +
         '<img src="' + doc.pages[i].t + '"><span class="n">' + (i + 1) + '</span></div>';
  host.innerHTML = h;
  host.onclick = function (e) {
    var t = e.target;
    while (t && t !== host && t.className.indexOf('pg') !== 0) t = t.parentNode;
    if (!t || t === host) return;
    jumpToPage(id === 'sideA' ? 0 : 1, +t.getAttribute('data-p'));
  };
}

function jumpToPage(which, page) {
  for (var gi = 0; gi < groups.length; gi++) {
    var s = groupSides(groups[gi])[which];
    if (s && s.page >= page) { select(gi, true); return; }
  }
}

function paintMap(host, s) {
  var pgs = host.getElementsByClassName('pg');
  for (var i = 0; i < pgs.length; i++) {
    pgs[i].className = 'pg';
    var old = pgs[i].getElementsByClassName('hl');
    while (old.length) old[0].parentNode.removeChild(old[0]);
  }
  if (!s) return;
  var first = null;
  for (var i = 0; i < s.boxes.length; i++) {
    var b = s.boxes[i], pg = pgs[b[0]];
    if (!pg) continue;
    pg.className = 'pg cur';
    if (first === null) first = pg;
    var d = document.createElement('div');
    d.className = 'hl';
    d.style.left = (b[1] * 100) + '%'; d.style.top = (b[2] * 100) + '%';
    d.style.width = ((b[3] - b[1]) * 100) + '%';
    d.style.height = ((b[4] - b[2]) * 100) + '%';
    pg.appendChild(d);
  }
  if (first) host.scrollTop = first.offsetTop - host.clientHeight / 2 + first.clientHeight / 2;
}

/* ---- selection --------------------------------------------------------- */
function markSel() {
  for (var i = 0; i < rowEls.length; i++) {
    var c = rowEls[i].className.replace(' sel', '');
    rowEls[i].className = (i === sel) ? c + ' sel' : c;
  }
  var sides = groups[sel] ? groupSides(groups[sel]) : [null, null];
  paintMap(document.getElementById('sideA'), sides[0]);
  paintMap(document.getElementById('sideB'), sides[1]);
  var ch = changedRows(), at = ch.indexOf(sel);
  document.getElementById('pos').textContent =
    at >= 0 ? (at + 1) + ' / ' + ch.length : '\u2013';
}

function select(i, scroll) {
  if (i < 0 || i >= rowEls.length) return;
  sel = i;
  markSel();
  if (scroll && rowEls[i].style.display !== 'none' && rowEls[i].scrollIntoView)
    rowEls[i].scrollIntoView({block: 'center'});
}

function step(d) {
  var ch = changedRows();
  if (!ch.length) return;
  var at = ch.indexOf(sel);
  if (at < 0) {
    at = 0;
    for (var i = 0; i < ch.length; i++) if (ch[i] > sel) { at = i; break; }
    if (d < 0) at = Math.max(0, at - 1);
  } else at = (at + d + ch.length) % ch.length;
  select(ch[at], true);
}

/* ---- merging ----------------------------------------------------------- */
function mergeDown(gi) {
  if (gi + 1 >= groups.length) return;
  groups[gi] = groups[gi].concat(groups[gi + 1]);
  groups.splice(gi + 1, 1);
  sel = gi; render(); select(gi, false);
}

function splitGroup(gi) {
  if (!groups[gi] || groups[gi].length < 2) return;
  var singles = [];
  for (var i = 0; i < groups[gi].length; i++) singles.push([groups[gi][i]]);
  var args = [gi, 1].concat(singles);
  groups.splice.apply(groups, args);
  render(); select(gi, false);
}

/* ---- auto-merge ---------------------------------------------------------
   Segmentation is never perfect: a paragraph gets split in one version and
   not the other, or a stray two-word rectangle lands out of step, and the
   result is a pair of rows that would read as (nearly) identical once glued.

   The criterion is on *unmatched tokens*, not on similarity.  For an adjacent
   pair we count how many tokens fail to match before the merge (an insertion
   or deletion contributes all of its tokens) and how many still fail after,
   and we merge when gluing the rows explains away most of the mismatch.

   Comparing similarities instead does not work: similarity is a ratio, so a
   genuinely new 40-word paragraph sitting next to a 400-word one merges to
   0.90 and gets absorbed, and the insertion stops being visible as an
   insertion.  Counting unmatched tokens is scale-free -- a real insertion has
   just as many unmatched tokens after the merge as before, so it is left
   alone, while a paragraph split in one version and not the other goes from
   dozens of unmatched tokens to none.
*/
var AM = {keep: 0.5, minU: 2, weak: 0.80, small: 12, passes: 4};

/* tokens that do not match, counted on both sides */
function unmatched(l, r) {
  if (!l && !r) return 0;
  if (!l) return r.raw.length;
  if (!r) return l.raw.length;
  var d = rowDiff(l, r), m = 0;
  for (var i = 0; i < d.ops.length; i++)
    if (d.ops[i][0] === 'equal') m += d.ops[i][2] - d.ops[i][1];
  return (l.raw.length + r.raw.length) - 2 * m;
}

function isWeak(gi) {
  var s = groupSides(groups[gi]);
  if (!s[0] || !s[1]) return true;                        /* insertion/deletion */
  if (rowDiff(s[0], s[1]).sim < AM.weak) return true;
  return Math.min(s[0].raw.length, s[1].raw.length) < AM.small;
}
function joinSide(x, y) {
  if (!x) return y;
  if (!y) return x;
  return {raw: x.raw.concat(y.raw), key: x.key.concat(y.key), boxes: [], imgs: [],
          page: x.page, kinds: [], n: x.n + y.n};
}

function autoMerge() {
  var total = 0;
  for (var pass = 0; pass < AM.passes; pass++) {
    var did = 0, gi = 0;
    while (gi + 1 < groups.length) {
      if (!isWeak(gi) && !isWeak(gi + 1)) { gi++; continue; }
      var a = groupSides(groups[gi]), b = groupSides(groups[gi + 1]);
      var before = unmatched(a[0], a[1]) + unmatched(b[0], b[1]);
      var after = unmatched(joinSide(a[0], b[0]), joinSide(a[1], b[1]));
      if (before >= AM.minU && after <= AM.keep * before) {
        groups[gi] = groups[gi].concat(groups[gi + 1]);
        groups.splice(gi + 1, 1);
        did++; total++;            /* stay on gi so chains can keep growing */
      } else gi++;
    }
    if (!did) break;
  }
  render();
  flash(total ? total + ' rows merged' : 'nothing to merge');
}

var flashTimer = null;
function flash(msg) {
  var el = document.getElementById('flash');
  el.textContent = msg;
  if (flashTimer) clearTimeout(flashTimer);
  flashTimer = setTimeout(function () { el.textContent = ''; }, 4000);
}

/* ---- wiring ------------------------------------------------------------ */
main.onclick = function (e) {
  var t = e.target;
  if (t.getAttribute && t.getAttribute('data-merge') !== null) {
    mergeDown(+t.getAttribute('data-merge')); return;
  }
  if (t.getAttribute && t.getAttribute('data-split') !== null) {
    splitGroup(+t.getAttribute('data-split')); return;
  }
  while (t && t !== main && t.className.indexOf('row') !== 0) t = t.parentNode;
  if (t && t !== main) select(rowEls.indexOf(t), false);
};

document.getElementById('next').onclick = function () { step(1); };
document.getElementById('prev').onclick = function () { step(-1); };
document.getElementById('reset').onclick = function () {
  groups = M.rows.map(function (_, i) { return [i]; });
  render(); flash('merges undone');
};
document.getElementById('automerge').onclick = autoMerge;

var rx = document.getElementById('rxin');
rx.onchange = rx.onblur = function () {
  F.regex = this.value.trim();
  compileRe(); keyCache = {}; render();
};
rx.onkeydown = function (e) { if (e.key === 'Enter') this.blur(); };

var togs = document.getElementsByClassName('tog');
for (var i = 0; i < togs.length; i++) {
  togs[i].onclick = function () {
    var k = this.getAttribute('data-k');
    if (k === 'crops') {
      showCrops = !showCrops;
      this.setAttribute('aria-pressed', showCrops ? 'true' : 'false');
    } else if (k === 'sidebar') {
      var a = document.getElementById('sideA'), b = document.getElementById('sideB');
      var on = a.className.indexOf('off') < 0;
      a.className = on ? 'side off' : 'side';
      b.className = on ? 'side right off' : 'side right';
      this.setAttribute('aria-pressed', on ? 'false' : 'true');
      return;
    } else if (F.hasOwnProperty(k)) {
      F[k] = !F[k];
      this.setAttribute('aria-pressed', F[k] ? 'true' : 'false');
      keyCache = {};
    } else {
      show[k] = !show[k];
      this.setAttribute('aria-pressed', show[k] ? 'true' : 'false');
    }
    render();
  };
}

document.getElementById('zoom').oninput = function () {
  document.documentElement.style.setProperty('--cz', this.value);
  document.getElementById('zval').textContent = (+this.value).toFixed(1) + '\u00d7';
};

document.onkeydown = function (e) {
  if (e.target && e.target.tagName === 'INPUT') return;
  if (e.key === 'n' || e.key === 'j') { step(1); e.preventDefault(); }
  else if (e.key === 'p' || e.key === 'k') { step(-1); e.preventDefault(); }
  else if (e.key === 'm') { mergeDown(sel); e.preventDefault(); }
  else if (e.key === 'u') { splitGroup(sel); e.preventDefault(); }
  else if (e.key === 'a') { autoMerge(); e.preventDefault(); }
};

compileRe();
buildSide(A, 'sideA');
buildSide(B, 'sideB');
document.documentElement.style.setProperty('--cz', M.opt.zoom);
render();
if (M.opt.automerge) autoMerge();
step(1);
"""


def _tog(key: str, label: str, on: bool, cls: str = "") -> str:
    return (f'<span class="tog {cls}" role="button" tabindex="0" data-k="{key}" '
            f'aria-pressed="{"true" if on else "false"}">{label}</span>')


def build_html(a: Document, b: Document, pairs: List[Pair],
               td: Optional[TextDiff], stats: dict,
               opt: ReportOptions = ReportOptions()) -> str:
    payload = json.dumps(build_model(a, b, pairs, stats, opt), separators=(",", ":"))
    words = ""
    if td is not None:
        words = (f'<span>words <b>{stats["words_a"]}</b>/<b>{stats["words_b"]}</b> '
                 f'&middot; <b>{100 * stats["changed_fraction"]:.1f}%</b> touched</span>')
    description = (
        "Text mode: paragraph similarity uses text extracted from the PDFs; "
        "each paragraph is shown with its PDF image."
        if opt.mode == "text" else
        "Visual mode: compares paragraph images."
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>pdfdiff &mdash; {html.escape(os.path.basename(a.path))} vs {html.escape(os.path.basename(b.path))}</title>
<style>{CSS}</style></head><body>
<header>
  <div class="brand"><h1>pdfdiff</h1><div class="tagline">{description}</div></div>
  <div class="files">
    <span title="{html.escape(a.path)}"><b>A</b> {html.escape(os.path.basename(a.path))}</span>
    <span title="{html.escape(b.path)}"><b>B</b> {html.escape(os.path.basename(b.path))}</span>
  </div>
  <div class="grp"><label>show</label>
    {_tog("changed", "edited", True, "s-changed")}
    {_tog("inserted", "added", True, "s-inserted")}
    {_tog("deleted", "removed", True, "s-deleted")}
    {_tog("moved", "moved", True, "s-moved")}
    {_tog("equal", "unchanged", False)}
  </div>
  <div class="grp"><label>kind</label>
    {_tog("text", "text", True)}
    {_tog("graphic", "figures", True)}
    {_tog("furniture", "headers", False)}
  </div>
  <div class="grp"><label>ignore</label>
    {_tog("case", "case", opt.ignore_case)}
    {_tog("punct", "punct", opt.ignore_punctuation)}
    {_tog("symbols", "maths", opt.ignore_symbols)}
    {_tog("splits", "word splits", opt.ignore_word_splits)}
    <input id="rxin" type="text" placeholder="regex" title="regular expression stripped from each token before comparing; the text itself is unchanged" value="{html.escape(opt.filter_regex)}">
  </div>
  <div class="grp"><label>crops</label>
    {_tog("crops", "on", True)}
    <input type="range" id="zoom" min="0.5" max="4" step="0.1" value="{opt.zoom}">
    <span id="zval">{opt.zoom:.1f}&times;</span>
  </div>
  <div class="grp spacer">
    {_tog("sidebar", "pages", opt.sidebar)}
    <span id="pos">&ndash;</span>
    <button id="prev">&uarr;</button><button id="next">&darr;</button>
    <button id="automerge" title="merge adjacent rows that read as one once glued (a)">auto-merge</button>
    <button id="reset" title="undo all merges">reset</button>
  </div>
</header>
<div id="body">
  <aside class="side" id="sideA"></aside>
  <main id="main"></main>
  <aside class="side right" id="sideB"></aside>
</div>
<footer>
  <span><b id="nchanged">0</b> changed of <b id="nrows">0</b> rows</span>
  <span id="flash" style="color:var(--mov);font-weight:600"></span>
  {words}
  <span><kbd>n</kbd>/<kbd>p</kbd> next / previous</span>
  <span><kbd>m</kbd> merge with the row below, <kbd>u</kbd> undo, <kbd>a</kbd> auto-merge &mdash; the word diff is recomputed</span>
  <span>Created with Claude.</span>
</footer>
<script type="application/json" id="model">{payload}</script>
<script>{JS}</script></body></html>"""
