# pdfdiff — what changed between two versions of a paper

You are handed a revised version of a paper you refereed, with no changelog.
`pdfdiff` takes the two PDFs and shows you what moved, what was edited, and
where to look in the new version.

Open `index.html` for a short introduction and an interactive example using the
PDFs in `example/`. To publish it at
<https://sebawild.github.io/paperdiff/>, select **Settings → Pages → Deploy from
a branch**, with branch `gh-pages` and folder `/ (root)`. Subsequent changes
pushed to `gh-pages` will be published there.

The baseline it replaces:

    meld <(pdftotext -layout a.pdf /dev/stdout) <(pdftotext -layout b.pdf /dev/stdout)

which breaks as soon as the layout changes, because it diffs *lines* and every
line break shifts.

    pip install -r requirements.txt
    python -m pdfdiff old.pdf new.pdf --mode text     # opens an HTML report
    python -m pdfdiff old.pdf new.pdf --mode visual
    python -m pdfdiff old.pdf new.pdf --ui none       # plain stdout summary

## The two modes

**`--mode text`** (default) is the layout-independent one. It diffs the word
stream, never lines, so reflow, different column widths, different hyphenation
and different page breaks are invisible to it. Use it for preprint vs
publisher version. Output is a meld-style two-pane view with word-level
highlighting, and every changed paragraph carries a picture of itself as it
appears in the PDF, plus its page and coordinates — that is the "quickly locate
the different places in the PDF" part.

**`--mode visual`** compares the paragraph rectangles as images. Use it for
same-layout revisions (arXiv v1 vs v2), where it catches things the text layer
cannot: a redrawn figure, a changed font, a formula whose symbols moved. It is
the wrong tool across a re-typeset — see the calibration numbers below.

Both modes produce the same shape of output — a list of aligned rows — so they
feel like one tool with a switch.

## How it works

1. **Rasterise** each page to greyscale (PyMuPDF, or `pdftoppm` as fallback).
2. **Segment** each page into paragraph rectangles, by recursive XY cut on the
   projection profiles (this separates columns, headings, displays, figures,
   captions and footnotes), then a paragraph split inside each leaf.
3. **Extract** words with bounding boxes, from the PDF text layer or, for
   text-layer-less pages, from tesseract. Boxes get mapped into raster pixels.
4. **Map** each word to the rectangle containing its centre. The document text
   is then *built from* the per-rectangle word lists, so every character offset
   resolves back to a rectangle exactly, with no fuzzy alignment step.
5. **Align** the rectangles of the two documents and render the result.

### Why the paragraph split is not just "look for a gap"

In a LaTeX `article`, `\parskip` is zero: measured on a real LNCS paper at
150 dpi, the vertical gap between two lines of one paragraph and between two
*paragraphs* is the same 5 px. Cutting on gaps alone merges whole sections into
one rectangle. What actually marks a paragraph boundary:

* the first line is indented by `\parindent` (+31 px at 150 dpi — a very clean
  signal);
* in justified text the *previous* line is short (only the last line of a
  paragraph is);
* a genuinely larger gap — headings, displays, figures.

Any of the three fires a split. Centred display maths trips the first two and
therefore lands in its own rectangle, which is what you want.

### Things that would otherwise wreck the diff, and what is done about them

| problem | handling |
|---|---|
| running heads and page numbers differ on every page | geometric candidates in the top/bottom band are dropped only if the same line (digits masked) recurs on ≥3 pages, or is pure digits — so section headings near a page top survive |
| a paragraph is cut by a page break, in different places in the two versions | rectangles are glued back together when the previous one runs to the right margin and the next is not indented; a glued block keeps all its pieces and shows them stacked |
| line-breaking hyphens depend on the column width | `compres-`/`sion` is rejoined before tokenising |
| publisher PDFs emit `Liverpo` `ol` because of a kerning operator | words closer than 0.08 line pitches are glued (real inter-word space is ≥0.15) |
| the arXiv stamp runs sideways down the first page's margin | sideways text in the outer 9 % of the page is furniture; unlike a running head it appears on one page only, so the repetition test cannot catch it |
| a TikZ figure gets shredded into a dozen fragments by the XY cut | adjacent textless rectangles are fused into one `graphic` block |
| maths extracts differently in two typesettings | `--normalise aggressive` folds any token without letters or digits into one wildcard |
| paragraphs get reordered between versions | a second pass re-pairs leftover deletions and insertions by token-multiset similarity and reports them as `moved`, with a pointer to the other location |

### Visual similarity

Rectangles are scaled to a fixed grid and compared with a soft Dice
coefficient, `2·Σmin(a,b) / (Σa+Σb)`, **not** mean pixel difference: pages are
~95 % white, so mean |a−b| makes every pair of paragraphs look 96 % identical
and the threshold is unusable. A mild aspect-ratio factor stops a one-line
heading matching a twenty-line paragraph of similar ink density.

Calibrated against text identity on a reflowed pair (21 321 rectangle pairs):

| | similarity |
|---|---|
| identical paragraphs | ≥ 0.94 (5th pct), median 1.00 |
| unrelated paragraphs | ≤ 0.89 (max) |

Hence the defaults `--equal-threshold 0.90` (96 % recall, no false "unchanged")
and `--match-threshold 0.75`.

**Known limit, by measurement:** across a genuine re-typesetting, corresponding
paragraphs only reach ≈0.65 similarity — *below* what unrelated paragraphs in
the same layout reach. Visual mode cannot align across a layout change, and no
threshold fixes that. Use text mode there.

Rectangles are treated as lines of a text file, as you suggested, but with a
fuzzy equality, so `difflib` is not usable: `align.py` does a Needleman-Wunsch
DP maximising Σ(similarity − threshold) over a monotone matching. O(nm), about
250×250 for a 20-page paper.

## Tuning

Everything with a threshold is a flag; `--help` lists them. The ones worth
reaching for:

* `--dpi 150` — raise if segmentation looks coarse on small type; 110–130 is
  plenty and much faster.
* `--indent`, `--para-gap`, `--row-gap`, `--col-gap` — segmentation, in units
  of the estimated line pitch, so they are resolution independent.
* `--normalise aggressive` — for maths-heavy papers across different
  typesettings.
* `--keep-running-heads` — if your document's headers are content.
* `--width`, `--zoom` — crop display size and the slider's starting point.
* `--crops all|changed|none`, `--oversample`, `--jpeg-quality`, `--no-sidebar` —
  report size; see the table below.
* `--automerge`, `--ignore-case`, `--ignore-punctuation`, `--ignore-symbols`,
  `--filter-regex RE`, `--no-ignore-word-splits` — initial state of the
  viewer's controls; all of them can also be flipped in the toolbar.

## The viewer

The HTML report is self-contained — crops, page thumbnails and the tokens of
every rectangle all travel inside the file. No server, no Tk. The rows are
rendered in the browser from that model rather than baked into the HTML, which
is what lets you merge rectangles and have the diff recomputed on the spot.

    ┌──────────┬───────────────────────────────────────┬──────────┐
    │ pages of │  A                │  B                │ pages of │
    │ A        │  ─────────────────┼─────────────────  │ B        │
    │ ▓ ▓ ▓ ▓  │  paragraph rows, word-level highlight │ ▓ ▓ ▓ ▓  │
    └──────────┴───────────────────────────────────────┴──────────┘

**Crop size.** Crops are laid out at a constant fraction of the page width, so
a half-width rectangle shows at half width and the type size is the same in
every crop — scaling each crop to a fixed pixel width makes a two-line
rectangle render its text three times larger than a twenty-line one. Set the
base with `--width` (default 520 px = a full-measure paragraph) and then use
the **zoom slider** in the toolbar, 0.5× to 4×, without regenerating. Crops are
embedded at `--oversample` times their base width so zooming stays sharp;
raise it if 4× looks soft.

**Filters.** The toolbar toggles rows by status — edited / added / removed /
moved / unchanged (unchanged starts off) — and by rectangle kind: text,
figures, headers. Headers only appear if you passed `--keep-running-heads`;
they are then tagged rather than dropped, so you can look at them when you
suspect the detector ate something.

**Ignore filters.** meld-style, applied to the keys the diff compares while
the text on screen stays untouched: *case*, *punct* (punctuation is dropped
from the comparison; the tokens are still displayed, joined to the group before
them), *maths* (any token with no letters or digits folds into one wildcard),
*word splits* (on by default — a deletion immediately followed by an insertion
whose text concatenates to the same string is a tokenisation difference, not an
edit: `instance-optimal` vs `instance optimal`, `Hˆk` vs `H ˆk`), and a free
**regex** box stripped from each token. `\[[^\]]*\]` in that box takes a
preprint-vs-published paragraph whose only difference is `[LMS19a]` → `[22]`
from similarity 0.50 to a clean *unchanged*, which is what makes the
cross-layout case readable. All are live — no regeneration.

There is deliberately no "ignore whitespace" option: tokens are whitespace-split
before they ever reach the comparison, so runs of spaces, line breaks and
column breaks are already invisible. The residue that whitespace normalisation
would catch in a line-based tool is exactly the word-splits case above.

**Page maps.** The outer columns are thumbnails of both PDFs. The current
rectangle is highlighted on the page — all of its pieces, if it spans a page
break — and the sidebar scrolls to follow. Click any thumbnail to jump to the
first row on that page. `pages` collapses both columns.

**Auto-merge.** One button (or <kbd>a</kbd>) sweeps the whole document and
glues adjacent rows that read as one paragraph once joined — the case where
segmentation split a paragraph in one version but not the other, or a stray
two-word rectangle landed out of step.

The criterion is on *unmatched tokens*, not on similarity. For an adjacent
pair we count how many tokens fail to match before the merge — an insertion or
deletion contributes all of its tokens — and how many still fail after, and
merge when gluing explains away at least half the mismatch. Comparing
similarities does not work: similarity is a ratio, so a genuinely new 40-word
paragraph next to a 400-word one merges to 0.90 and gets quietly absorbed.
Counting unmatched tokens is scale-free. Measured on constructed cases:

| situation | unmatched before → after | merged? |
|---|---|---|
| paragraph split in one version only | 60 → 0 | yes |
| a real 43-word insertion next to a matched paragraph | 43 → 43 | no |
| a real 60-word deletion next to a matched paragraph | 60 → 60 | no |
| two already well-matched rows | 0 → 0 | no |
| stray two-word rectangle out of step | 4 → 0 | yes |

On the 2403.00465 pair it merges 8 rows and leaves all 36 real insertions and
deletions standing. `reset` undoes it; `--automerge` runs it at load.

**Manual merging.** This is the escape hatch for the 1-to-1 alignment limit. When the
segmentation splits a paragraph in one version but not the other, or a figure
lands one row out of step, select the row and press <kbd>m</kbd> (or click ⤓ in
the gutter) to merge it with the row below. The two rectangles are concatenated
on both sides and **the word diff is recomputed in the browser** — the merged
row gets a fresh status too, so a split paragraph that really is unchanged goes
green→grey. <kbd>u</kbd> undoes one merge, `reset` undoes all. Merges are view
state; nothing is written back.

<kbd>n</kbd>/<kbd>p</kbd> step through changes.

### Report size

Crops dominate. A 35-page pair with everything on is ~11 MB, which a browser
opens without complaint but which you may not want to email:

| flags | size |
|---|---|
| defaults (`--crops all`, sidebar on) | 11 MB |
| `--crops changed` | 3.4 MB |
| `--crops changed --oversample 1.5 --no-sidebar` | 2.2 MB |

`--jpeg-quality` (default 64) is the other knob.

A Tk viewer (`--ui tk`) is still included for both modes; it needs `python3-tk`
and has none of the interaction above.

## Testing

`tools/fetch_arxiv_pair.py 2403.00465 1 2` downloads a version pair;
`--source` also fetches the e-print tarballs, so you can diff the `.tex` and
check the tool against ground truth.

`tools/make_test_pair.py in.pdf out.pdf` re-typesets a PDF in a completely
different layout (A4, sans, different measure) with a scripted set of edits —
deletions, an insertion, in-paragraph replacements and a paragraph swap — and
writes the edit list as `out.truth.json`. That is how the hard case was tested
without a network.

## Measured behaviour

| pair | pages | rectangles | time | result |
|---|---|---|---|---|
| 2403.00465 v1 vs v2 (same layout) | 35 / 35 | 513 / 521 | 5 s | 121 changed rows, 5.3 % of words touched |
| 2506.21436 vs LNCS version (re-typeset) | 22 / 16 | 345 / 194 | 2.5 s | body text aligns across the layout change; most paragraphs report as edited because the citation keys differ throughout ([LMS19a] → [22,23]), which is correct |

## Known limitations

* Rectangle alignment is 1-to-1, so if a revision splits one paragraph into two
  the pair is reported as a change plus an insertion rather than a split. The
  viewer's merge (<kbd>m</kbd>) is the manual fix; the diff is recomputed live.
* Equation numbers sometimes segment into their own rectangle in one version
  and not in the other, producing a spurious inserted/deleted row.
* `moved` detection is greedy and only matches whole rectangles.
* Multi-column layouts are handled by the XY cut but have not been tested on a
  real two-column paper; `--col-gap` is the knob if columns are not separated.
* OCR mode is wired up and used automatically for pages without a text layer,
  but the accuracy of the resulting diff on a fully scanned paper is untested.
