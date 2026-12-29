"""Handcrafted minimal PDFs for the document boundary fixtures.

No PDF library is available in this environment, so the writer emits the
objects, xref table and trailer directly with exact byte offsets. Output is
validated with pdfinfo/pdftotext after generation (see run log).

Documents per the reference contract (clairic_runtime/documents.py):
  - content_type must be application/pdf (data URI or object form)
  - decoded size <= MAX_IMAGE_BYTES (4 MiB)
  - rendered pages + images together <= MAX_IMAGES (4)

Run: python3 generators/gen_pdfs.py   (from the fixtures/ root)
"""

from __future__ import annotations

from common import FIXTURES, write_json

OUT = FIXTURES / "boundary" / "payloads"

PAGE_W, PAGE_H = 612, 792  # US Letter in points


def _content_stream(page_no: int, page_count: int, filler_lines: int = 0) -> bytes:
    lines = [
        b"BT",
        b"/F1 24 Tf",
        b"72 720 Td",
        f"(Fixture PDF page {page_no} of {page_count}) Tj".encode("ascii"),
        b"ET",
    ]
    if filler_lines:
        # valid no-op graphics operators, repeated to push the decoded size
        # over the 4 MiB document limit deterministically
        lines.extend([b"0.8 0.2 0.2 rg"] * filler_lines)
    return b"\n".join(lines) + b"\n"


def write_pdf(page_count: int, filler_lines: int = 0) -> bytes:
    """A valid PDF with page_count pages; each content stream carries filler_lines."""
    # object layout: 1 catalog, 2 pages, 3 font, then per page: page obj, content obj
    n_objs = 3 + 2 * page_count
    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = b" ".join(f"{4 + 2 * i} 0 R".encode() for i in range(page_count))
    objects[2] = f"<< /Type /Pages /Kids [{kids.decode()}] /Count {page_count} >>".encode()
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    for i in range(page_count):
        page_obj = 4 + 2 * i
        content_obj = page_obj + 1
        objects[page_obj] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj} 0 R >>"
        ).encode()
        stream = _content_stream(i + 1, page_count, filler_lines)
        objects[content_obj] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream"
        )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for obj_no in range(1, n_objs + 1):
        offsets[obj_no] = len(out)
        out += f"{obj_no} 0 obj\n".encode() + objects[obj_no] + b"\nendobj\n"
    xref_off = len(out)
    out += f"xref\n0 {n_objs + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for obj_no in range(1, n_objs + 1):
        out += f"{offsets[obj_no]:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {n_objs + 1} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n".encode()
    )
    return bytes(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = {
        "pdf-1p.pdf": dict(page_count=1, filler_lines=0),
        "pdf-2p.pdf": dict(page_count=2, filler_lines=0),
        "pdf-3p.pdf": dict(page_count=3, filler_lines=0),
        "pdf-4p.pdf": dict(page_count=4, filler_lines=0),
        # > 4 MiB decoded: 300k filler ops * 14 bytes = 4.2 MB inside one stream
        "pdf-over-4mib.pdf": dict(page_count=1, filler_lines=300_000),
    }
    for name, kw in specs.items():
        data = write_pdf(**kw)
        (OUT / name).write_bytes(data)
        print(f"{name}: {len(data)} bytes, {kw['page_count']} page(s)")


if __name__ == "__main__":
    main()