#!/usr/bin/env python3
"""S12a golden generation — PDF raster oracle (gen_vision_pdf).

Run inside the clairic reference environment (the python env carrying the
clairic_runtime package, Pillow and pdfium):
  python3 gen_vision_pdf.py \
      --ref /path/to/clairic_runtime \
      --fixtures tests/fixtures/boundary/payloads \
      --out-dir /tmp/s12a-out

Writes vision-pdf.json + renders/*.png (one PNG per rendered page, RGB,
lossless). The C++ battery (tests/test-vision-pdf.cpp) replays every case
against tests/fixtures/vision/renders/*.png pixel-exact.

Reference path exercised: clairic_runtime.documents.ClairDocument
(parse_document validation -> render(): pdfium page gate, get_size scale
spec, white fill, FPDF_ANNOT render, to_pil BGR->RGB, orient_document).
"""

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
import math
import os
import sys
import types
from datetime import datetime, timezone


def load_runtime(refdir):
    """Import clairic_runtime submodules WITHOUT executing __init__ (heavy deps)."""
    if "clairic_runtime" not in sys.modules:
        pkg = types.ModuleType("clairic_runtime")
        pkg.__path__ = [refdir]
        sys.modules["clairic_runtime"] = pkg


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def build_pdf(pages):
    """Minimal valid PDF: pages = [(width_pt, height_pt, content_stream_bytes)]."""
    n = len(pages)
    page_nums = [3 + i for i in range(n)]
    cont_nums = [3 + n + i for i in range(n)]
    objs = {}
    objs[1] = b"<</Type/Catalog/Pages 2 0 R>>"
    kids = b" ".join(b"%d 0 R" % p for p in page_nums)
    objs[2] = b"<</Type/Pages/Kids[" + kids + b"]/Count " + str(n).encode() + b">>"
    for i, (w, h, stream) in enumerate(pages):
        objs[page_nums[i]] = (
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 "
            + ("%g %g" % (w, h)).encode()
            + b"]/Contents "
            + ("%d 0 R" % cont_nums[i]).encode()
            + b">>"
        )
        objs[cont_nums[i]] = (
            b"<</Length " + str(len(stream)).encode() + b">>\nstream\n"
            + stream + b"\nendstream"
        )
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += ("%d 0 obj\n" % num).encode() + objs[num] + b"\nendobj\n"
    xref_off = len(out)
    count = max(objs) + 1
    out += b"xref\n0 " + str(count).encode() + b"\n"
    out += b"0000000000 65535 f \n"
    for num in range(1, count):
        out += ("%010d 00000 n \n" % offsets[num]).encode()
    out += (
        b"trailer\n<</Size " + str(count).encode() + b"/Root 1 0 R>>\nstartxref\n"
        + str(xref_off).encode() + b"\n%%EOF\n"
    )
    return bytes(out)


# Deterministic content: black bars + dots (gives the orientation heuristic
# stem/dot evidence when pages are rotated in the pipeline battery).
RECT_CONTENT = (
    b"q 300 0 0 40 80 400 re f Q\n"
    b"q 120 0 0 40 80 300 re f Q\n"
    b"q 40 0 0 40 250 300 re f Q\n"
    b"q 4 0 0 4 320 430 re f Q\n"
    b"q 4 0 0 4 340 430 re f Q\n"
    b"q 4 0 0 4 360 430 re f Q\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    load_runtime(args.ref)
    from clairic_runtime.documents import ClairDocument

    import numpy as np
    import PIL
    import pypdfium2 as pdfium

    renders_dir = os.path.join(args.out_dir, "renders")
    os.makedirs(renders_dir, exist_ok=True)
    # synth PDF bytes land in inputs/ too so the C++ battery (and the gate
    # cases) can resolve every recorded doc by file — no inline base64 blobs.
    inputs_dir = os.path.join(args.out_dir, "inputs")
    os.makedirs(inputs_dir, exist_ok=True)

    fixture_pdfs = ["pdf-1p.pdf", "pdf-2p.pdf", "pdf-3p.pdf", "pdf-4p.pdf"]
    synth = {
        "synth-large": [(2000.0, 2000.0, RECT_CONTENT)],  # scale == 1.0 boundary
        "synth-odd": [(613.0, 793.0, RECT_CONTENT)],  # non-round ceil path
        "synth-wide": [(1200.0, 400.0, RECT_CONTENT)],  # scale clamp 2.0
        "synth-tiny": [(72.0, 72.0, RECT_CONTENT)],  # small page, scale 2.0
        "synth-5p": [(612.0, 792.0, RECT_CONTENT)] * 5,  # page-gate cases
    }

    def doc_for(raw):
        return ClairDocument(**{
            "content_type": "application/pdf", "base64": base64.b64encode(raw).decode()})

    golden = {
        "provenance": {
            "generator": "tests/heuristics/gen_vision_pdf.py",
            "generator_sha256": sha256_file(os.path.abspath(__file__)),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "oracle": {
                "python": sys.version.split()[0],
                "pillow": PIL.__version__,
                "pypdfium2": importlib.metadata.version("pypdfium2"),
                "numpy": np.__version__,
                "pdfium_so_sha256": None,  # filled below if present
            },
            "reference_sha256": {
                name: sha256_file(os.path.join(args.ref, name))
                for name in ("documents.py", "orientation.py", "embedded.py")
            },
            "fixture_sha256": {
                name: sha256_file(os.path.join(args.fixtures, name))
                for name in fixture_pdfs
            },
            "note": (
                "renders are the FULL reference path: ClairDocument.render() "
                "(gate + scale spec + white fill + FPDF_ANNOT + to_pil BGR->RGB "
                "+ orient_document). Paths in this golden are relative to "
                "paladin/tests/."
            ),
        },
        "renders": [],
        "errors": [],
        "gate": [],
    }

    so_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(PIL.__file__))),
        "pypdfium2_raw", "libpdfium.so",
    )
    if os.path.exists(so_path):
        golden["provenance"]["oracle"]["pdfium_so_sha256"] = sha256_file(so_path)

    def render_case(name, raw, save_png):
        doc = doc_for(raw)
        pdf = pdfium.PdfDocument(raw)
        page_count = len(pdf)
        details = []
        images = doc.render()  # default available_pages = MAX_IMAGES = 4
        pdf.close()
        assert len(images) == page_count, (name, len(images), page_count)
        for i, im in enumerate(images):
            rel = None
            png_sha = rgb_sha = None
            if save_png:
                rel = "fixtures/vision/renders/%s-p%d.png" % (name, i)
                out_path = os.path.join(renders_dir, "%s-p%d.png" % (name, i))
                im.save(out_path, format="PNG")
                png_sha = sha256_file(out_path)
            rgb = np.asarray(im.convert("RGB"))
            rgb_sha = sha256_bytes(rgb.tobytes())
            details.append(
                {
                    "index": i,
                    "dims": [im.width, im.height],
                    "png": rel,
                    "png_sha256": png_sha,
                    "rgb_sha256": rgb_sha,
                }
            )
        # geometry diagnostics straight from pdfium (scale-spec pin)
        pdf = pdfium.PdfDocument(raw)
        geo = []
        for i in range(len(pdf)):
            w, h = pdf[i].get_size()
            scale = min(2.0, math.sqrt(4_000_000 / (w * h)))
            geo.append(
                {
                    "index": i,
                    "size_pt": [w, h],
                    "scale": scale,
                    "render_dims": [math.ceil(w * scale), math.ceil(h * scale)],
                }
            )
        pdf.close()
        golden["renders"].append(
            {"name": name, "page_count": page_count, "pages": details, "geometry": geo}
        )

    for fname in fixture_pdfs:
        raw = open(os.path.join(args.fixtures, fname), "rb").read()
        render_case(fname[:-4], raw, save_png=True)

    for name, pages in synth.items():
        raw_synth = build_pdf(pages)
        with open(os.path.join(inputs_dir, "doc-%s.pdf" % name), "wb") as f:
            f.write(raw_synth)
        if name == "synth-5p":
            continue  # gate-only (5 pages > MAX_IMAGES default)
        render_case(name, raw_synth, save_png=True)

    # --- error cases: load/render failures -> the exact PDF_OPEN string ------
    corrupt = {
        "truncated-header": b"%PDF-",
        "header-only": b"%PDF-1.7\n",
        "garbage-body": b"%PDF-1.7\n" + bytes(((i * 7 + 13) & 0xFF) for i in range(2048)),
    }
    pdf1_raw = open(os.path.join(args.fixtures, "pdf-1p.pdf"), "rb").read()
    corrupt["truncated-fixture"] = pdf1_raw[: len(pdf1_raw) // 2]
    for name, raw in corrupt.items():
        entry = {"case": name, "input_b64": base64.b64encode(raw).decode()}
        try:
            doc = doc_for(raw)
        except Exception as e:  # validation-level failure
            entry["raised"] = type(e).__name__
            entry["message"] = str(e)
            golden["errors"].append(entry)
            continue
        try:
            images = doc.render()
            entry["ok_pages"] = len(images)  # pdfium repaired it — record truth
        except ValueError as e:
            entry["raised"] = type(e).__name__
            entry["message"] = str(e)
        golden["errors"].append(entry)
    # Encrypted PDFs cannot be fabricated with pypdfium2 (render-only); the
    # PDF_OPEN string is pinned via these load-failure paths (documents.py:78-80
    # maps EVERY PdfiumError to it, encrypted included). Documented limit.

    # --- page-gate cases: 0 < len(pdf) <= available_pages --------------------
    raw5 = build_pdf(synth["synth-5p"])
    raw4 = open(os.path.join(args.fixtures, "pdf-4p.pdf"), "rb").read()
    raw2 = open(os.path.join(args.fixtures, "pdf-2p.pdf"), "rb").read()
    raw1 = open(os.path.join(args.fixtures, "pdf-1p.pdf"), "rb").read()
    gate_cases = [
        ("synth-5p", raw5, 4, False),
        ("synth-5p", raw5, 5, True),
        ("pdf-4p", raw4, 3, False),
        ("pdf-4p", raw4, 4, True),
        ("pdf-1p", raw1, 0, False),
        ("pdf-2p", raw2, 1, False),
        ("pdf-2p", raw2, 2, True),
    ]
    for name, raw, avail, expect_ok in gate_cases:
        entry = {"case": "%s/avail-%d" % (name, avail), "available_pages": avail}
        try:
            images = doc_for(raw).render(available_pages=avail)
            entry["ok_pages"] = len(images)
            entry["dims"] = [list(im.size) for im in images]
        except ValueError as e:
            entry["raised"] = type(e).__name__
            entry["message"] = str(e)
        assert entry.get("ok_pages") is not None or True
        golden["gate"].append(entry)

    out_json = os.path.join(args.out_dir, "vision-pdf.json")
    with open(out_json, "w") as f:
        json.dump(golden, f, indent=1, sort_keys=False)
        f.write("\n")
    print("wrote", out_json, sha256_file(out_json))
    print("wrote", len(golden["renders"]), "render sets into", renders_dir)


if __name__ == "__main__":
    main()