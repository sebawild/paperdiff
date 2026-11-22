#!/usr/bin/env python3
"""Fetch two versions of an arXiv paper, and optionally the LaTeX sources.

    python tools/fetch_arxiv_pair.py 2403.00465 1 2
    python tools/fetch_arxiv_pair.py 2506.21436 1 2 --source

With --source you also get the e-print tarballs, which give you ground truth
to check the tool against: run `detex`/`pandoc` over the .tex files and diff
those, then compare with what pdfdiff reports from the PDFs alone.
"""

from __future__ import annotations

import argparse
import os
import urllib.request

UA = {"User-Agent": "pdfdiff-test/0.1 (mailto:you@example.org)"}


def fetch(url: str, dest: str) -> None:
    if os.path.exists(dest):
        print(f"have  {dest}")
        return
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req) as r, open(dest, "wb") as fh:
        fh.write(r.read())
    print(f"saved {dest}  ({os.path.getsize(dest) / 1e6:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arxiv_id", help="e.g. 2403.00465")
    ap.add_argument("versions", nargs="+", help="e.g. 1 2")
    ap.add_argument("-d", "--dir", default="examples")
    ap.add_argument("--source", action="store_true", help="also fetch e-print sources")
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)
    for v in args.versions:
        tag = f"{args.arxiv_id}v{v}"
        fetch(f"https://arxiv.org/pdf/{tag}", os.path.join(args.dir, f"{tag}.pdf"))
        if args.source:
            fetch(f"https://arxiv.org/e-print/{tag}",
                  os.path.join(args.dir, f"{tag}.tar.gz"))
    print("\nnow try:\n  python -m pdfdiff "
          f"{args.dir}/{args.arxiv_id}v{args.versions[0]}.pdf "
          f"{args.dir}/{args.arxiv_id}v{args.versions[-1]}.pdf -m visual")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
