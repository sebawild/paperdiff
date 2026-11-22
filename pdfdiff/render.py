"""Rasterise PDF pages to greyscale numpy arrays.

Two backends, tried in this order:
  * PyMuPDF  (fast, no external binary, also used for the text layer)
  * pdftoppm (poppler; the fallback so the tool still runs on a box that only
              has poppler-utils installed)

All later stages work in *raster pixel coordinates* of these images, so this
module also owns the point->pixel scale factor.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from PIL import Image

try:  # pragma: no cover - import guard
    import pymupdf  # PyMuPDF >= 1.24 exposes the `pymupdf` name

    HAVE_PYMUPDF = True
except ImportError:  # pragma: no cover
    try:
        import fitz as pymupdf  # older releases

        HAVE_PYMUPDF = True
    except ImportError:
        pymupdf = None
        HAVE_PYMUPDF = False


@dataclass
class Page:
    """One rasterised page."""

    number: int  # 0-based
    image: np.ndarray  # uint8 greyscale, shape (h, w)
    dpi: float
    width_pt: float
    height_pt: float

    @property
    def scale(self) -> float:
        """Multiply a PDF point coordinate by this to get a raster pixel."""
        return self.dpi / 72.0

    @property
    def shape(self):
        return self.image.shape


@dataclass
class RasterDoc:
    path: str
    pages: List[Page] = field(default_factory=list)
    backend: str = ""

    def __len__(self) -> int:
        return len(self.pages)


def rasterise(path: str, dpi: float = 150.0, backend: str = "auto",
              max_pages: Optional[int] = None) -> RasterDoc:
    if backend == "auto":
        backend = "pymupdf" if HAVE_PYMUPDF else "pdftoppm"
    if backend == "pymupdf":
        if not HAVE_PYMUPDF:
            raise RuntimeError("PyMuPDF not installed; use --render-backend pdftoppm")
        return _rasterise_pymupdf(path, dpi, max_pages)
    if backend == "pdftoppm":
        return _rasterise_pdftoppm(path, dpi, max_pages)
    raise ValueError(f"unknown render backend {backend!r}")


def _rasterise_pymupdf(path: str, dpi: float, max_pages) -> RasterDoc:
    doc = pymupdf.open(path)
    out = RasterDoc(path=path, backend="pymupdf")
    n = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
    scale = dpi / 72.0
    mat = pymupdf.Matrix(scale, scale)
    for i in range(n):
        page = doc[i]
        pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        out.pages.append(
            Page(number=i, image=img.copy(), dpi=dpi,
                 width_pt=page.rect.width, height_pt=page.rect.height)
        )
    doc.close()
    return out


def _rasterise_pdftoppm(path: str, dpi: float, max_pages) -> RasterDoc:
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("pdftoppm not found on PATH")
    out = RasterDoc(path=path, backend="pdftoppm")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["pdftoppm", "-gray", "-png", "-r", str(int(dpi))]
        if max_pages:
            cmd += ["-l", str(max_pages)]
        cmd += [path, os.path.join(tmp, "pg")]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for i, name in enumerate(sorted(os.listdir(tmp))):
            img = np.asarray(Image.open(os.path.join(tmp, name)).convert("L"))
            h, w = img.shape
            out.pages.append(
                Page(number=i, image=img, dpi=dpi,
                     width_pt=w * 72.0 / dpi, height_pt=h * 72.0 / dpi)
            )
    return out
