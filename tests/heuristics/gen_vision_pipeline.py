#!/usr/bin/env python3
"""S12a golden generation — pixel-pipeline oracle (gen_vision_pipeline).

Run inside the clairic reference environment (the python env carrying the
clairic_runtime package, Pillow and pdfium), AFTER gen_vision_pdf.py
(consumes its renders for the orientation cases):
  python3 gen_vision_pipeline.py \
      --ref /path/to/clairic_runtime \
      --fixtures tests/fixtures/boundary/payloads \
      --out-dir /tmp/s12a-out

Writes vision-pipeline.json + inputs/* + expected/*. Pixel blobs are stored
as lossless PNGs (battery decodes via stb); scalars inline. Paths relative
to paladin/tests/. Sections: l24, thumbnail, otsu, cc, numpyops, orientation,
focus, exif, alpha (full to_pil), rotate, bbox, resize (Pillow 13.0.0 BICUBIC
re-verification of the extracted resize_pillow core).
"""

import argparse
import base64
import hashlib
import io
import json
import os
import struct
import sys
import types
import zlib
from datetime import datetime, timezone

from PIL import Image, ImageChops, ImageOps
import numpy as np


def load_runtime(refdir):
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


def rng_img(seed, w, h, mode="RGB"):
    r = np.random.default_rng(seed)
    shape = (h, w, 3) if mode == "RGB" else (h, w)
    return Image.fromarray(r.integers(0, 256, shape, dtype=np.uint8), mode)


def structured_l(seed, w, h):
    """Deterministic structured grayscale (gradient + bars + dots)."""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = (xx * 255 // max(1, w - 1)) ^ (yy * 97 % 256)
    img = (img.astype(np.uint8) // 2 * 2)  # mild quantization
    img[:, w // 3:w // 3 + 6] = 20
    img[h // 2:h // 2 + 4, :] = 235
    for i in range(8):
        cx, cy = 40 + i * (w - 80) // 8, 20 + (i * 37) % max(1, h - 40)
        img[cy:cy + 3, cx:cx + 3] = 255
    img[: img.shape[0] // 3, :] = r.integers(0, 40, (img.shape[0] // 3, w), dtype=np.uint8)
    return Image.fromarray(img.astype(np.uint8), "L")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--renders", default=None)
    args = ap.parse_args()
    renders_dir = args.renders or os.path.join(args.out_dir, "renders")

    load_runtime(args.ref)
    from clairic_runtime.api import ClairImage
    from clairic_runtime import embedded as emb
    from clairic_runtime.image_focus import focus_document
    from clairic_runtime.orientation import document_rotation, orient_document

    import cv2
    import PIL

    inputs_dir = os.path.join(args.out_dir, "inputs")
    expected_dir = os.path.join(args.out_dir, "expected")
    os.makedirs(inputs_dir, exist_ok=True)
    os.makedirs(expected_dir, exist_ok=True)

    golden = {
        "provenance": {
            "generator": "tests/heuristics/gen_vision_pipeline.py",
            "generator_sha256": sha256_file(os.path.abspath(__file__)),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "oracle": {
                "python": sys.version.split()[0],
                "pillow": PIL.__version__,
                "cv2": cv2.__version__,
                "numpy": np.__version__,
            },
            "reference_sha256": {
                name: sha256_file(os.path.join(args.ref, name))
                for name in ("orientation.py", "image_focus.py", "api.py",
                             "embedded.py", "documents.py")
            },
            "note": (
                "pixel blobs are lossless PNGs; battery decodes via stb and "
                "compares byte-exact. resize section re-verifies the extracted "
                "mtmd resize_pillow core against Pillow 13.0.0 (the "
                "oracle authority). Paths relative to paladin/tests/."
            ),
            "limits": [
                "JPEG rasters: stb's IDCT is not bit-identical to PIL/libjpeg-turbo; "
                "pixel-exact comparisons use PNG (lossless, decoder-independent) and "
                "WebP (vendored libwebp 1.6.0 == oracle Pillow's decoder version). "
                "JPEG cases pin validation, EXIF tag parsing and dimensions only.",
                "PDF renders: vendored PDFium is the oracle binary itself -> "
                "pixel-exact expected (tests/test-vision-pdf.cpp).",
                "WebP animation: first frame composited on canvas via WebPAnimDecoder "
                "(the same decoder the reference Pillow build uses).",
             ],
        },
    }

    def put_input(name, img, fmt="PNG", **kw):
        path = os.path.join(inputs_dir, name)
        img.save(path, fmt, **kw)
        return {"path": "fixtures/vision/inputs/" + name, "sha256": sha256_file(path)}

    def put_expected(name, img, fmt="PNG", **kw):
        path = os.path.join(expected_dir, name)
        img.save(path, fmt, **kw)
        return {"path": "fixtures/vision/expected/" + name, "sha256": sha256_file(path)}

    def rgb_sha(im):
        return sha256_bytes(np.asarray(im.convert("RGB")).tobytes())

    # --- l24 ------------------------------------------------------------------
    sec = []
    for name, (w, h, seed) in {
        "l24-24x16": (24, 16, 1), "l24-64x48": (64, 48, 2),
        "l24-100x80": (100, 80, 3), "l24-300x200": (300, 200, 4),
    }.items():
        src = rng_img(seed, w, h)
        out = src.convert("L")
        sec.append({"case": name, "dims": [w, h],
                    "input": put_input(name + ".png", src),
                    "expect": put_expected(name + ".png", out),
                    "expect_dims": list(out.size)})
    golden["l24"] = sec

    # --- thumbnail ((1600,1600), Pillow 13 semantics) --------------------------
    sec = []
    for name, (w, h, seed) in {
        "thumb-2000x1000": (2000, 1000, 5), "thumb-3600x1800": (3600, 1800, 6),
        "thumb-1700x1700": (1700, 1700, 7), "thumb-3300x20": (3300, 20, 8),
        "thumb-1600x1600": (1600, 1600, 9), "thumb-1601x900": (1601, 900, 10),
        "thumb-1599x1201": (1599, 1201, 11),
    }.items():
        src = structured_l(seed, w, h)
        out = src.copy()
        out.thumbnail((1600, 1600))
        sec.append({"case": name, "dims": [w, h],
                    "input": put_input(name + ".png", src),
                    "expect": put_expected(name + ".png", out),
                    "expect_dims": list(out.size)})
    golden["thumbnail"] = sec

    # --- Otsu (cv2 THRESH_BINARY_INV | THRESH_OTSU) ----------------------------
    sec = []
    r12 = np.random.default_rng(12)
    clean = np.zeros((150, 200), np.uint8)
    clean[:, :100] = 10
    clean[:, 100:] = 245
    clean = np.clip(clean.astype(int) + r12.integers(-6, 7, clean.shape), 0, 255).astype(np.uint8)
    r13 = np.random.default_rng(13)
    skew = np.zeros((150, 200), np.uint8)
    skew[:, :60] = 20
    skew[:, 60:] = 200
    skew = np.clip(skew.astype(int) + r13.integers(-8, 9, skew.shape), 0, 255).astype(np.uint8)
    r14 = np.random.default_rng(14)
    gauss = r14.normal(128, 60, (150, 200))
    gauss = np.clip(gauss, 0, 255).astype(np.uint8)
    r15 = np.random.default_rng(15)
    unif = r15.integers(100, 160, (150, 200)).astype(np.uint8)
    unif[0::7, 0::11] = 250
    grad = np.tile((np.arange(200) * 255 // 199).astype(np.uint8)[None, :], (150, 1))
    for name, arr in (("otsu-clean", clean), ("otsu-skew", skew), ("otsu-gauss", gauss),
                      ("otsu-unif-speckle", unif), ("otsu-gradient", grad)):
        src = Image.fromarray(arr, "L")
        t, ink = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        sec.append({"case": name, "dims": [200, 150],
                    "input": put_input(name + ".png", src),
                    "otsu_t": int(t),
                    "expect": put_expected(name + ".png", Image.fromarray(ink, "L")),
                    "expect_dims": [200, 150]})
    golden["otsu"] = sec

    # --- connected components (cv2, connectivity=8) ----------------------------
    def dots_canvas(w, h, pts, rad=3):
        arr = np.zeros((h, w), np.uint8)
        for (cx, cy) in pts:
            arr[max(0, cy - rad):cy + rad + 1, max(0, cx - rad):cx + rad + 1] = 255
        return arr

    cc_patterns = {
        "cc-dots": dots_canvas(80, 60, [(12, 12), (55, 41)]),
        "cc-diagonal": np.array([
            [255 if abs(x - y) <= 1 else 0 for x in range(100)] for y in range(100)
        ], np.uint8),
        "cc-knight-gap": dots_canvas(80, 60, [(6, 6), (9, 9)], rad=1),  # 8-disconnected
        "cc-ring": np.array([
            [255 if 30 <= (x - 50) ** 2 + (y - 50) ** 2 <= 60 ** 2 else 0 for x in range(100)]
            for y in range(100)
        ], np.uint8),
        "cc-overlap": np.array([
            [255 if min((x - 35) ** 2 + (y - 50) ** 2, (x - 65) ** 2 + (y - 50) ** 2) <= 28 ** 2 else 0
             for x in range(100)] for y in range(100)
        ], np.uint8),
        "cc-grid": dots_canvas(200, 200, [(10 + 20 * i, 10 + 20 * j) for i in range(10) for j in range(10)], rad=2),
    }
    sec = []
    for name, arr in cc_patterns.items():
        src = Image.fromarray(arr, "L")
        n, labels, stats, _ = cv2.connectedComponentsWithStats(arr, connectivity=8)
        rows = [[int(v) for v in row] for row in stats[1:]]
        sec.append({"case": name, "dims": [int(arr.shape[1]), int(arr.shape[0])],
                    "input": put_input(name + ".png", src),
                    "components": int(n - 1),
                    "stats": rows})  # label order as cv2 produced; battery compares as multiset
    golden["cc"] = sec

    # --- numpy surface ----------------------------------------------------------
    golden["numpyops"] = {
        "median": [
            {"input": [3, 1, 2], "expect": float(np.median([3, 1, 2]))},
            {"input": [1, 2, 3, 4], "expect": float(np.median([1, 2, 3, 4]))},
            {"input": [5, -5, 0, 3, 7], "expect": float(np.median([5, -5, 0, 3, 7]))},
            {"input": [-1], "expect": float(np.median([-1]))},
            {"input": [2, 2], "expect": float(np.median([2, 2]))},
        ],
        "diff_i8": [
            {"a": [100, -100, 45, -46, 0, 127, -128],
             "b": [-100, 100, 46, -45, 7, 127, 1],
             "expect": [int(v) for v in (np.array([100, -100, 45, -46, 0, 127, -128], np.int8)
                                          - np.array([-100, 100, 46, -45, 7, 127, 1], np.int8))]},
        ],
        "pad_row_1_1": [
            {"input": [1, 2, 3], "expect": [0, 1, 2, 3, 0]},
            {"input": [255], "expect": [0, 255, 0]},
            {"input": [], "expect": [0, 0]},
        ],
        "flatnonzero": [
            {"input": [-1, 0, 3, 0, -4], "expect": [0, 2, 4]},
            {"input": [0, 0, 0], "expect": []},
            {"input": [1, 1, 1], "expect": [0, 1, 2]},
        ],
        "any_axis1": [
            {"mask": [[0, 0], [1, 0], [0, 1], [0, 0]], "w": 2, "h": 4, "expect": [False, True, True, False]},
            {"mask": [[0, 0], [0, 0]], "w": 2, "h": 2, "expect": [False, False]},
            {"mask": [[1, 1], [1, 1]], "w": 2, "h": 2, "expect": [True, True]},
        ],
    }

    # --- orientation (renders + synthetics) -------------------------------------
    sec = []

    def orient_case(name, im):
        rotation, votes = document_rotation(im)
        out = orient_document(im)
        sec.append({"case": name, "dims": list(im.size),
                    "rotation": int(rotation), "votes": [int(v) for v in votes],
                    "out_dims": list(out.size), "out_sha256": rgb_sha(out),
                    "input": put_input(name + ".png", im)})

    for rname in ("pdf-1p-p0", "pdf-2p-p0", "pdf-3p-p1", "pdf-4p-p2"):
        rpath = os.path.join(renders_dir, rname + ".png")
        if not os.path.exists(rpath):
            continue
        base = Image.open(rpath).convert("RGB")
        for deg in (0, 90, 180, 270):
            im = base.rotate(deg, expand=True) if deg else base
            orient_case("orient-%s-r%d" % (rname, deg), im)
    orient_case("orient-white-200", Image.new("RGB", (200, 200), "white"))
    orient_case("orient-noise-400", rng_img(20, 400, 400))
    orient_case("orient-tiny-30", rng_img(21, 30, 30))
    bars = Image.new("RGB", (800, 600), "white")
    bars_img = bars
    arr = np.full((600, 800, 3), 255, np.uint8)
    arr[100:500, 100:140] = 0
    arr[100:500, 300:340] = 0
    bars_img = Image.fromarray(arr, "RGB")
    orient_case("orient-bars-only", bars_img)
    golden["orientation"] = sec

    # --- focus crop --------------------------------------------------------------
    sec = []

    def focus_case(name, w, h, draw, seed=None):
        if draw is None:
            arr = np.full((h, w, 3), 255, np.uint8)
        else:
            arr = np.full((h, w, 3), 255, np.uint8)
            draw(arr)
        im = Image.fromarray(arr, "RGB")
        out = focus_document(im)
        sec.append({"case": name, "dims": [w, h],
                    "input": put_input(name + ".png", im),
                    "expect": put_expected(name + ".png", out) if out.size != (w, h) else None,
                    "expect_dims": list(out.size),
                    "unchanged": out.size == (w, h) and rgb_sha(out) == rgb_sha(im),
                    "expect_sha256": rgb_sha(out)})

    def corner(arr):
        arr[15:60, 20:80] = 0

    def center(arr):
        arr[150:250, 200:300] = 0

    def edges(arr):
        arr[0:40, 0:30] = 0
        arr[h_guard[0] - 30:, w_guard[0] - 40:] = 0

    w_guard = [500]
    h_guard = [400]

    def big_content(arr):
        arr[10:490, 10:590] = 0

    def scale_le1(arr):
        arr[0:1000, 1000:2800] = 0

    def tiny(arr):
        arr[100:110, 100:110] = 0

    def fractional(arr):
        arr[200:1300, 500:1500] = 0

    focus_case("focus-corner", 500, 400, corner)
    focus_case("focus-center", 500, 400, center)
    w_guard, h_guard = [500], [400]
    focus_case("focus-edges", 500, 400, edges)
    focus_case("focus-all-white", 300, 200, None)
    focus_case("focus-big-content", 600, 500, big_content)
    focus_case("focus-scale-le-1", 4000, 1000, scale_le1)
    focus_case("focus-tiny", 500, 500, tiny)
    focus_case("focus-fractional", 2000, 1500, fractional)
    golden["focus"] = sec

    # --- EXIF (8 orientations x carriers; PNG manual eXIf fallback) --------------
    sec = []
    base_img = rng_img(24, 40, 60)

    def tiff_exif(orientation):
        return (struct.pack("<2sHI", b"II", 42, 8)
                + struct.pack("<H", 1)
                + struct.pack("<HHI", 0x0112, 3, 1) + struct.pack("<HH", orientation, 0)
                + struct.pack("<I", 0))

    def png_with_exif_chunk(png_bytes, tiff):
        length = struct.pack(">I", len(tiff))
        chunk = (length + b"eXIf" + tiff
                 + struct.pack(">I", zlib.crc32(b"eXIf" + tiff) & 0xFFFFFFFF))
        return png_bytes[:33] + chunk + png_bytes[33:]  # after signature + IHDR

    def exif_case(name, orientation, save_fn, pixel_exact):
        try:
            data = save_fn(orientation)
        except Exception as e:
            sec.append({"case": name, "skipped": "%s: %s" % (type(e).__name__, e)})
            return
        ext = {"exif_jpeg": ".jpg", "exif_png": ".png", "exif_webp": ".webp"}[
            "exif_" + name.split("-")[1]]
        path = os.path.join(inputs_dir, name + ext)
        with open(path, "wb") as f:
            f.write(data)
        im = Image.open(io.BytesIO(data))
        im.load()
        out = ImageOps.exif_transpose(im)
        rgb_out = out.convert("RGB") if out.mode != "RGB" else out
        rec = {"case": name, "dims": list(im.size), "orientation": orientation,
               "input": {"path": "fixtures/vision/inputs/" + os.path.basename(path),
                         "sha256": sha256_bytes(data)},
               "expect_dims": list(rgb_out.size),
               "pixel_exact": pixel_exact}
        if pixel_exact:
            rec["expect"] = put_expected(name + ".png", rgb_out)
            rec["expect_sha256"] = rgb_sha(rgb_out)
        else:
            # JPEG: stb IDCT != libjpeg-turbo bits; the permutation itself is
            # pinned by the PNG/WebP carriers — pin tag + dims here.
            rec["note"] = "stb-vs-libjpeg decode divergence — dims/orientation only"
        sec.append(rec)

    def exif_jpeg(orientation):
        from PIL.Image import Exif
        exif = Exif()
        exif[0x0112] = orientation
        buf = io.BytesIO()
        base_img.save(buf, "JPEG", quality=92, exif=exif)
        return buf.getvalue()

    def exif_png(orientation):
        buf = io.BytesIO()
        try:
            base_img.save(buf, "PNG", exif=tiff_exif(orientation))
            data = buf.getvalue()
            if b"eXIf" not in data:
                raise RuntimeError("PNG exif param wrote no eXIf chunk")
            return data
        except Exception:
            buf2 = io.BytesIO()
            base_img.save(buf2, "PNG")
            return png_with_exif_chunk(buf2.getvalue(), tiff_exif(orientation))

    def exif_webp(orientation):
        from PIL.Image import Exif
        exif = Exif()
        exif[0x0112] = orientation
        buf = io.BytesIO()
        base_img.save(buf, "WEBP", exif=exif)
        return buf.getvalue()

    for orientation in range(1, 9):
        exif_case("exif-jpeg-o%d" % orientation, orientation, exif_jpeg, False)
        exif_case("exif-png-o%d" % orientation, orientation, exif_png, True)
        exif_case("exif-webp-o%d" % orientation, orientation, exif_webp, True)
    # absent-EXIF carriers -> identity
    buf = io.BytesIO()
    base_img.save(buf, "JPEG", quality=92)
    sec.append({"case": "exif-jpeg-none", "dims": [40, 60], "orientation": None,
                "pixel_exact": False,
                "note": "stb-vs-libjpeg decode divergence — absent-tag identity only",
                "input": put_input("exif-jpeg-none.jpg", base_img),
                "expect_dims": [40, 60]})
    buf = io.BytesIO()
    base_img.save(buf, "PNG")
    sec.append({"case": "exif-png-none", "dims": [40, 60], "orientation": None,
                "input": put_input("exif-png-none.png", base_img),
                "expect": put_expected("exif-png-none.png", base_img),
                "expect_dims": [40, 60], "expect_sha256": rgb_sha(base_img)})
    golden["exif"] = sec

    # --- alpha / to_pil end-to-end ------------------------------------------------
    sec = []

    def put_input_bytes(name, data):
        path = os.path.join(inputs_dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return {"path": "fixtures/vision/inputs/" + name, "sha256": sha256_bytes(data)}

    def to_pil_case(name, payload_bytes, ctype, rotation=None):
        value = {"content_type": ctype, "base64": base64.b64encode(payload_bytes).decode()}
        normalized = emb.normalize_embedded_image(value, strict=True)
        model = ClairImage(**({**normalized, "rotation": rotation} if rotation is not None else normalized))
        out = model.to_pil()
        sec.append({"case": name, "ctype": normalized["content_type"],
                    "rotation": rotation,
                    "dims": list(out.size), "expect_sha256": rgb_sha(out),
                    "input": put_input_bytes(name + _ext_of(payload_bytes), payload_bytes),
                    "expect": put_expected(name + ".png", out)})

    def _ext_of(data):
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return ".png"
        if data[:3] == b"\xff\xd8\xff":
            return ".jpg"
        return ".webp"

    base34 = np.array(rng_img(34, 40, 30))  # (30,40,3)
    alpha34 = (np.arange(40)[None, :] * 16 % 256).repeat(30, 0).astype(np.uint8)
    rgba = np.dstack([base34, alpha34[..., None]])
    img_rgba = Image.fromarray(rgba.astype(np.uint8), "RGBA")
    buf = io.BytesIO()
    img_rgba.save(buf, "PNG")
    to_pil_case("alpha-png-rgba", buf.getvalue(), "image/png")

    # transparent region hiding black RGB (the api.py comment case)
    hid = np.full((30, 40, 4), 255, np.uint8)
    hid[:, :, :3][:, :20] = 0          # left half: black, alpha 255
    hid[:15, 20:, 3] = 0               # top-right: transparent over black
    hid[:, 20:, :3] = 200              # visible right half: light gray RGB
    buf = io.BytesIO()
    Image.fromarray(hid, "RGBA").save(buf, "PNG")
    to_pil_case("alpha-png-hidden-black", buf.getvalue(), "image/png")

    p_img = Image.new("P", (40, 30))
    p_img.putpalette([255, 0, 0] * 128 + [0, 255, 0] * 128)
    idx = (np.arange(40 * 30).reshape(30, 40) // 40 % 2 * 1).astype(np.uint8)
    p_img.putdata(idx.flatten().tolist())
    buf = io.BytesIO()
    p_img.save(buf, "PNG", transparency=bytes([0, 255]))
    to_pil_case("alpha-png-p-trns", buf.getvalue(), "image/png")

    buf = io.BytesIO()
    rng_img(36, 32, 24).save(buf, "WEBP", quality=90)
    to_pil_case("alpha-webp-lossy-opaque", buf.getvalue(), "image/webp")

    buf = io.BytesIO()
    webp_rgba = np.dstack([np.array(rng_img(37, 24, 20)),
                           ((np.arange(24)[None, :] * 24 % 256)).repeat(20, 0).astype(np.uint8)])
    Image.fromarray(webp_rgba.astype(np.uint8), "RGBA").save(buf, "WEBP", lossless=True)
    to_pil_case("alpha-webp-rgba", buf.getvalue(), "image/webp")

    f0 = np.dstack([np.full((20, 30, 3), 220, np.uint8), np.full((20, 30), 90, np.uint8)])
    f1 = np.dstack([np.full((20, 30, 3), 30, np.uint8), np.full((20, 30), 255, np.uint8)])
    buf = io.BytesIO()
    Image.fromarray(f0.astype(np.uint8), "RGBA").save(
        buf, "WEBP", save_all=True, append_images=[Image.fromarray(f1.astype(np.uint8), "RGBA")],
        duration=100, loop=0)
    to_pil_case("alpha-webp-anim", buf.getvalue(), "image/webp")

    # explicit rotation through to_pil (rotate(-deg, expand=True))
    buf = io.BytesIO()
    rng_img(38, 40, 24).save(buf, "PNG")
    to_pil_case("topil-rotate-90", buf.getvalue(), "image/png", rotation=90)
    to_pil_case("topil-rotate-270", buf.getvalue(), "image/png", rotation=270)
    to_pil_case("topil-rotate-0", buf.getvalue(), "image/png", rotation=0)
    golden["alpha_to_pil"] = sec

    # --- rotate(-deg, expand) ------------------------------------------------------
    sec = []
    src = rng_img(25, 40, 60)
    for deg in (90, 180, 270):
        out = src.rotate(-deg, expand=True)
        sec.append({"case": "rotate-%d" % deg, "dims": [40, 60],
                    "expect_dims": list(out.size),
                    "input": put_input("rotate-src.png", src),
                    "expect": put_expected("rotate-%d.png" % deg, out)})
    golden["rotate"] = sec

    # --- bbox_non_white -------------------------------------------------------------
    sec = []
    bbox_cases = {
        "bbox-corner": (60, 50, lambda a: a.__setitem__((slice(5, 25), slice(10, 40)), 0)),
        "bbox-center": (60, 50, lambda a: a.__setitem__((slice(20, 30), slice(25, 45)), 0)),
        "bbox-edges": (60, 50, lambda a: (a.__setitem__((slice(0, 3), slice(0, 3)), 0),
                                          a.__setitem__((slice(47, 50), slice(57, 60)), 0))),
        "bbox-all-white": (30, 30, None),
        "bbox-full": (30, 20, lambda a: a.__setitem__((slice(0, 20), slice(0, 30)), 0)),
        "bbox-single-pixel": (30, 30, lambda a: a.__setitem__((slice(17, 18), slice(11, 12)), 0)),
        "bbox-near-white-254": (30, 30, lambda a: a.__setitem__((slice(5, 10), slice(5, 10)), 254)),
    }
    for name, (w, h, draw) in bbox_cases.items():
        arr = np.full((h, w, 3), 255, np.uint8)
        if draw is not None:
            draw(arr)
        im = Image.fromarray(arr, "RGB")
        bounds = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        sec.append({"case": name, "dims": [w, h],
                    "input": put_input(name + ".png", im),
                    "expect_bbox": list(bounds) if bounds is not None else None})
    golden["bbox"] = sec

    # --- resize BICUBIC (Pillow 13.0.0 re-verification) -------------------------------
    sec = []
    for name, (w, h, tw, th, seed) in {
        "resize-2400x1200-to-800x400": (2400, 1200, 800, 400, 26),
        "resize-1000x1000-to-333x777": (1000, 1000, 333, 777, 27),
        "resize-100x80-to-300x240": (100, 80, 300, 240, 28),
        "resize-512x512-to-511x513": (512, 512, 511, 513, 29),
        "resize-640x480-to-1234x567": (640, 480, 1234, 567, 30),
        "resize-65x65-to-16x16": (65, 65, 16, 16, 31),
        "resize-16x16-to-65x65": (16, 16, 65, 65, 32),
    }.items():
        src = rng_img(seed, w, h)
        out = src.resize((tw, th), Image.Resampling.BICUBIC)
        sec.append({"case": name, "dims": [w, h], "target": [tw, th],
                    "input": put_input(name + ".png", src),
                    "expect": put_expected(name + ".png", out),
                    "expect_dims": [tw, th]})
    golden["resize"] = sec

    out_json = os.path.join(args.out_dir, "vision-pipeline.json")
    with open(out_json, "w") as f:
        json.dump(golden, f, indent=1)
        f.write("\n")
    print("wrote", out_json, sha256_file(out_json))
    print("inputs:", len(os.listdir(inputs_dir)), "expected:", len(os.listdir(expected_dir)))


if __name__ == "__main__":
    main()