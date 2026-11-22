"""A Tk viewer, for when you would rather not go through a browser.

Same two panes as the HTML report; the difference is that here the rectangle
crop for the *selected* row is shown in a preview strip at the bottom, so the
text stays compact while you still get "show me that spot in the PDF".

Requires tkinter (Debian/Ubuntu: `apt install python3-tk`) and Pillow.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import List, Optional

import numpy as np
from PIL import Image, ImageTk

from .align import CHANGED, DELETED, EQUAL, INSERTED, MOVED, Pair
from .document import Document
from .textdiff import TextDiff, inline_ops
from .visual import diff_image

COLOURS = {
    EQUAL: "#ffffff",
    CHANGED: "#fffbe9",
    DELETED: "#fdf0ef",
    INSERTED: "#f1faf3",
    MOVED: "#f8f4ff",
}


class Viewer(tk.Tk):
    def __init__(self, a: Document, b: Document, pairs: List[Pair],
                 td: Optional[TextDiff], mode: str):
        super().__init__()
        self.a, self.b, self.pairs, self.td, self.mode = a, b, pairs, td, mode
        self.title(f"pdfdiff \u2014 {a.path}  vs  {b.path}")
        self.geometry("1500x950")
        self._photos = []          # keep references alive
        self.changed = [i for i, p in enumerate(pairs) if p.status != EQUAL]
        self.cursor = -1

        self._build_toolbar()
        if mode == "visual":
            self._build_visual()
        else:
            self._build_text()
        self._build_preview()
        self.bind("<n>", lambda e: self.go(1))
        self.bind("<p>", lambda e: self.go(-1))
        self.bind("<Down>", lambda e: self.go(1))
        self.bind("<Up>", lambda e: self.go(-1))
        if self.changed:
            self.go(1)

    # -- chrome ------------------------------------------------------------
    def _build_toolbar(self):
        bar = ttk.Frame(self, padding=(8, 5))
        bar.pack(fill="x")
        ttk.Label(bar, text=f"mode: {self.mode}").pack(side="left", padx=(0, 14))
        self.pos = ttk.Label(bar, text="-")
        self.pos.pack(side="left", padx=(0, 14))
        ttk.Button(bar, text="\u2191 prev  (p)", command=lambda: self.go(-1)).pack(side="left")
        ttk.Button(bar, text="next \u2193  (n)", command=lambda: self.go(1)).pack(side="left", padx=4)
        ttk.Label(bar, text=f"{len(self.changed)} changes / {len(self.pairs)} rectangles"
                  ).pack(side="right")

    def _build_preview(self):
        self.preview = ttk.Frame(self, padding=4)
        self.preview.pack(fill="x", side="bottom")
        self.prev_a = ttk.Label(self.preview, background="#ffffff")
        self.prev_b = ttk.Label(self.preview, background="#ffffff")
        self.prev_a.pack(side="left", expand=True, fill="both", padx=3)
        self.prev_b.pack(side="left", expand=True, fill="both", padx=3)

    # -- text mode ---------------------------------------------------------
    def _build_text(self):
        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True)
        self.left = tk.Text(frame, wrap="word", font=("Georgia", 11),
                            padx=8, pady=6, cursor="arrow")
        self.right = tk.Text(frame, wrap="word", font=("Georgia", 11),
                             padx=8, pady=6, cursor="arrow")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self._yview)
        self.left.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.right.pack(side="left", fill="both", expand=True)
        for t in (self.left, self.right):
            t.configure(yscrollcommand=lambda *a, s=sb: s.set(*a))
            t.tag_configure("del", background="#fbe1df", foreground="#a8241f",
                            overstrike=True)
            t.tag_configure("ins", background="#dcf3e3", foreground="#1f7a3d")
            t.tag_configure("equal", foreground="#555555")
            t.tag_configure("meta", font=("TkFixedFont", 8), foreground="#888888")
            t.bind("<Button-1>", self._on_click)
        self._fill_text()
        for t in (self.left, self.right):
            t.configure(state="disabled")

    def _fill_text(self):
        self.row_marks = []            # (row index, left mark, right mark)
        for i, p in enumerate(self.pairs):
            ba = self.a.blocks[p.left] if p.left is not None else None
            bb = self.b.blocks[p.right] if p.right is not None else None
            if p.status == MOVED:
                if p.moved_side == "left":
                    bb = None
                else:
                    ba = None
            ma, mb = f"r{i}a", f"r{i}b"
            self.left.mark_set(ma, "end-1c")
            self.right.mark_set(mb, "end-1c")
            self.left.mark_gravity(ma, "left")
            self.right.mark_gravity(mb, "left")
            tag = f"row{i}"
            sa, sb = self.left.index("end-1c"), self.right.index("end-1c")
            self._insert_side(self.left, ba, self.a, "a", p)
            self._insert_side(self.right, bb, self.b, "b", p)
            # pad the shorter side so the two panes stay roughly in step
            na = int(self.left.index("end-1c").split(".")[0]) - int(sa.split(".")[0])
            nb = int(self.right.index("end-1c").split(".")[0]) - int(sb.split(".")[0])
            if na < nb:
                self.left.insert("end", "\n" * (nb - na))
            elif nb < na:
                self.right.insert("end", "\n" * (na - nb))
            self.left.tag_add(tag, sa, "end-1c")
            self.right.tag_add(tag, sb, "end-1c")
            for t in (self.left, self.right):
                t.tag_configure(tag, background=COLOURS[p.status])
            self.row_marks.append((i, ma, mb))

    def _insert_side(self, widget, blk, doc, side, p):
        if blk is None:
            widget.insert("end", "\n")
            return
        widget.insert("end", f"p.{blk.page + 1}  {p.status}\n", "meta")
        other = (p.right if side == "a" else p.left)
        if other is not None and p.status in (CHANGED, EQUAL):
            ta, tb, ops = inline_ops(self.a, self.b, p.left, p.right)
            toks = ta if side == "a" else tb
            for tag, i1, i2, j1, j2 in ops:
                lo, hi = (i1, i2) if side == "a" else (j1, j2)
                if lo == hi:
                    continue
                txt = " ".join(t.raw for t in toks[lo:hi]) + " "
                if tag == "equal":
                    widget.insert("end", txt, "equal")
                elif side == "a":
                    widget.insert("end", txt, "del")
                else:
                    widget.insert("end", txt, "ins")
        else:
            style = "del" if side == "a" and p.status == DELETED else (
                "ins" if side == "b" and p.status == INSERTED else "equal")
            widget.insert("end", blk.text or f"[{blk.rect.kind}]", style)
        widget.insert("end", "\n\n")

    def _yview(self, *args):
        self.left.yview(*args)
        self.right.yview(*args)

    def _on_click(self, event):
        w = event.widget
        idx = w.index(f"@{event.x},{event.y}")
        for i, ma, mb in self.row_marks:
            mark = ma if w is self.left else mb
            if w.compare(mark, "<=", idx):
                best = i
            else:
                break
        self.select(best)

    # -- visual mode -------------------------------------------------------
    def _build_visual(self):
        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(frame, background="#f6f6f4", highlightthickness=0)
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind_all("<MouseWheel>",
                             lambda e: self.canvas.yview_scroll(-e.delta // 120, "units"))
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))
        self._fill_visual()

    def _fill_visual(self, colw: int = 620):
        y = 6
        self.row_y = []
        for i, p in enumerate(self.pairs):
            ba = self.a.blocks[p.left] if p.left is not None else None
            bb = self.b.blocks[p.right] if p.right is not None else None
            imgs = []
            for doc, blk in ((self.a, ba), (self.b, bb)):
                if blk is None:
                    imgs.append(None)
                    continue
                imgs.append(_photo(doc.crop(blk), colw))
            h = max([im.height() for im in imgs if im] + [18])
            self.canvas.create_rectangle(0, y - 3, 2 * colw + 40, y + h + 3,
                                         fill=COLOURS[p.status], width=0,
                                         tags=(f"row{i}", "rowbg"))
            for k, im in enumerate(imgs):
                if im is None:
                    continue
                self.canvas.create_image(10 + k * (colw + 20), y, anchor="nw",
                                         image=im, tags=(f"row{i}",))
                self._photos.append(im)
            self.row_y.append((y, h, i))
            y += h + 10
        self.canvas.configure(scrollregion=(0, 0, 2 * colw + 40, y))

    def _on_canvas_click(self, event):
        cy = self.canvas.canvasy(event.y)
        for y, h, i in self.row_y:
            if y - 3 <= cy <= y + h + 3:
                self.select(i)
                return

    # -- shared ------------------------------------------------------------
    def go(self, d: int):
        if not self.changed:
            return
        self.cursor = (self.cursor + d) % len(self.changed)
        self.select(self.changed[self.cursor], scroll=True)

    def select(self, row: int, scroll: bool = True):
        if row in self.changed:
            self.cursor = self.changed.index(row)
        self.pos.configure(
            text=f"{self.cursor + 1} / {len(self.changed)}"
            if self.cursor >= 0 else "-")
        p = self.pairs[row]
        if scroll:
            if self.mode == "visual":
                y, h, _ = self.row_y[row]
                total = float(self.canvas.cget("scrollregion").split()[-1])
                self.canvas.yview_moveto(max(0.0, (y - 120) / total))
            else:
                _, ma, mb = self.row_marks[row]
                self.left.see(ma)
                self.right.see(mb)
        self._show_preview(p)

    def _show_preview(self, p: Pair):
        for lbl, doc, idx in ((self.prev_a, self.a, p.left), (self.prev_b, self.b, p.right)):
            if idx is None:
                lbl.configure(image="", text="\u2014")
                lbl.image = None
                continue
            crop = doc.crop(doc.blocks[idx])
            im = _photo(crop, 640, cap_h=230)
            lbl.configure(image=im, text="")
            lbl.image = im


def _photo(arr: np.ndarray, width: int, cap_h: Optional[int] = None) -> ImageTk.PhotoImage:
    img = Image.fromarray(arr)
    if img.width > width:
        img = img.resize((width, max(1, round(img.height * width / img.width))),
                         Image.LANCZOS)
    if cap_h and img.height > cap_h:
        img = img.crop((0, 0, img.width, cap_h))
    return ImageTk.PhotoImage(img)


def launch(a: Document, b: Document, pairs: List[Pair],
           td: Optional[TextDiff], mode: str) -> None:
    Viewer(a, b, pairs, td, mode).mainloop()
