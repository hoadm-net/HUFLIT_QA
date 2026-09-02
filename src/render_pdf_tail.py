"""Render the last N pages of a PDF in data/raw/ to PNG files for manual visual
inspection — useful when a document is suspected to have a trailing appendix/table
that pipeline.py silently dropped (see "Dense tabular appendices" in
docs/data-quality.md#known-limitations).

Usage:
    python3 src/render_pdf_tail.py <pdf-filename-in-data-raw> <n-last-pages> <out-dir>
"""

import sys
from pathlib import Path

import fitz

REPO_ROOT = Path(__file__).resolve().parent.parent


def render_tail(pdf_name, n, out_dir):
    pdf_path = REPO_ROOT / "data" / "raw" / pdf_name
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    start = max(0, doc.page_count - n)
    for i in range(start, doc.page_count):
        pix = doc[i].get_pixmap(matrix=fitz.Matrix(2, 2))
        fp = out / f"page_{i + 1}.png"
        pix.save(str(fp))
        print(fp)
    print(f"total pages: {doc.page_count}")


if __name__ == "__main__":
    pdf_name, n, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    render_tail(pdf_name, n, out_dir)
