#!/usr/bin/env python3
"""S12a golden generation — media validation oracle (gen_vision_media).

Run inside the clairic reference environment (the python env carrying the
clairic_runtime package, Pillow and pdfium):
  python3 gen_vision_media.py \
      --ref /path/to/clairic_runtime \
      --fixtures tests/fixtures/boundary/payloads \
      --out-dir /tmp/s12a-out

Writes vision-media.json + inputs/* payload files. Sections: strict base64
rules, b64encode, ClairDocument.parse_document, ClairImage.parse_image
(rotation domain, strict raster verification incl. bomb/dims), embedded
count/aggregate validators, ImageCache.key, view-key constants (backend.py
source pin). Battery: tests/test-vision-media.cpp.
"""

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
import os
import sys
import types
from datetime import datetime, timezone

B64CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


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


def b64_str(data):
    return base64.b64encode(data).decode("ascii")


def noncanonical_variants(data, count=2):
    """Alternate b64 strings decoding to the SAME bytes (trailing-bit flips)."""
    canon = b64encode = base64.b64encode(data).decode("ascii")
    pad = len(canon) - len(canon.rstrip("="))
    if pad == 0 or len(canon) < 4:
        return []
    last = len(canon) - pad - 1  # index of last data char
    ch = canon[last]
    idx = B64CHARS.index(ch)
    # trailing unused bits: 1 pad -> 2 bits, 2 pads -> 4 bits
    keep = idx >> (2 if pad == 1 else 0) if pad == 1 else idx
    out = []
    span = 4 if pad == 2 else 1
    for delta in range(1, 16):
        alt = (idx & ~((1 << (2 if pad == 1 else 4)) - 1)) | delta
        if alt > 63 or B64CHARS[alt] == ch:
            continue
        variant = canon[:last] + B64CHARS[alt] + canon[last + 1:]
        if base64.b64decode(variant, validate=True) == data:
            out.append(variant)
            if len(out) >= count:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    load_runtime(args.ref)
    from clairic_runtime import embedded as emb
    from clairic_runtime.api import ClairImage
    from clairic_runtime.documents import ClairDocument
    from clairic_runtime.image_identifier import VIEW_ID
    from clairic_runtime.media_cache import ImageCache

    import numpy as np
    import PIL
    from PIL import Image

    inputs_dir = os.path.join(args.out_dir, "inputs")
    os.makedirs(inputs_dir, exist_ok=True)

    rng = np.random.default_rng(20261216)

    def noise_rgb(w, h, seed):
        r = np.random.default_rng(seed)
        return Image.fromarray(r.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")

    def save_input(name, data):
        path = os.path.join(inputs_dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return {"kind": "file", "path": "fixtures/vision/inputs/" + name,
                "sha256": sha256_file(path)}

    def save_input_img(name, img, fmt=None, **kw):
        if fmt is None:
            fmt = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}[
                os.path.splitext(name)[1].lower()]
        buf = io.BytesIO()
        img.save(buf, fmt, **kw)
        return save_input(name, buf.getvalue())

    golden = {
        "provenance": {
            "generator": "tests/heuristics/gen_vision_media.py",
            "generator_sha256": sha256_file(os.path.abspath(__file__)),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "oracle": {
                "python": sys.version.split()[0],
                "pillow": PIL.__version__,
                "pillow_max_image_pixels": Image.MAX_IMAGE_PIXELS,
                "pypdfium2": importlib.metadata.version("pypdfium2"),
                "numpy": np.__version__,
            },
            "reference_sha256": {
                name: sha256_file(os.path.join(args.ref, name))
                for name in ("documents.py", "embedded.py", "api.py",
                             "media_cache.py", "image_identifier.py", "backend.py")
            },
            "note": (
                "validators are called DIRECTLY (parse_document / parse_image "
                "classmethods, embedded helpers) so the recorded messages are the "
                "reference's own ValueError/EmbeddedImageError strings, not "
                "pydantic-wrapped text. expect.base64 is pinned by sha256+length "
                "of the canonical re-encode string. Paths relative to "
                "paladin/tests/."
            ),
        },
        "b64": [],
        "b64_encode": [],
        "document": [],
        "image": [],
        "counts": [],
        "cache_key": [],
        "view": {},
    }

    # --- strict base64: base64.b64decode(s, validate=True) -------------------
    valid_strs = [
        "", "AAAA", "AA==", "AAA=", "QUJD", "RQ==", "AB==", "aGk=", "+/+/",
        "////0AAA", "Mg==", "=", "==", "RFG=", "QR==", "ABCD=", "AAECAwQF",
        "///8", "AAAv", "qw==", "7L8=", "//w=", "A" * 100, "AB" * 500,
    ]
    invalid_strs = [
        "A", "QQ", "AA", "AA=", "AAA", "AAAAA", "AA=A", "A=AA", "A===",
        "====", "AA==AA", "AB=CD=", "QQ===", "A A", "AA\nAA", "AA-AA",
        "-AAA", "_AAA", "AA_", "h\u00e9llo", "0AAA=extra", "AA====", "Q",
        "Q=", "QU=", "QUJD=", "QUJDRE=", "A" * 99, "ABC=", "!!!!",
        b"\xff\xfe".decode("latin-1"),
    ]
    for s in valid_strs + invalid_strs:
        entry = {"input": s}
        try:
            dec = base64.b64decode(s, validate=True)
            entry["valid"] = True
            entry["decoded_b64"] = b64_str(dec)
        except Exception as e:
            entry["valid"] = False
            entry["exc"] = type(e).__name__
        golden["b64"].append(entry)

    # --- b64encode -----------------------------------------------------------
    enc_cases = [b"", b"\x00", b"\xff", b"A", b"AB", b"ABC", b"ABCD",
                 b"\x00\x00\x00", b"\xff\xff\xff", b"\xfb\xff\xbf",
                 bytes(range(13)), rng.integers(0, 256, 100, dtype=np.uint8).tobytes()]
    for data in enc_cases:
        golden["b64_encode"].append(
            {"data_b64": b64_str(data), "encoded": b64_str(data)} if False else
            {"data_b64": b64_str(data), "encoded": base64.b64encode(data).decode()}
        )

    # --- small valid PDF payload (synthetic, saved as input file) -------------
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_vision_pdf import build_pdf, RECT_CONTENT
    synth1 = build_pdf([(200.0, 100.0, RECT_CONTENT)])
    _extra = 0
    while not noncanonical_variants(synth1) and _extra < 8:
        _extra += 1
        synth1 = build_pdf([(200.0, 100.0, RECT_CONTENT + b"q 2 0 0 2 %d 90 re f Q\n" % _extra)])
    doc_payload = save_input("doc-synth1.pdf", synth1)
    doc_b64 = b64_str(synth1)

    def doc_case(name, inp, expect=None):
        entry = {"case": name, "input": inp}
        value = None
        if inp["kind"] == "file":
            value = {"content_type": "application/pdf", "base64": b64_str(
                open(os.path.join(inputs_dir, inp["path"][len("fixtures/vision/inputs/"):]), "rb").read())}
        elif inp["kind"] == "uri":
            value = inp["prefix"] + inp["b64"]
        elif inp["kind"] == "dict":
            value = {k: v for k, v in inp.items() if k != "kind"}
        elif inp["kind"] == "str":
            value = inp["value"]
        elif inp["kind"] == "fixture":
            value = {"content_type": "application/pdf", "base64": b64_str(
                open(os.path.join(args.fixtures, inp["name"]), "rb").read())}
        elif inp["kind"] == "literal-pad":
            base = open(os.path.join(args.fixtures, inp["fixture"]), "rb").read()
            assert len(base) <= inp["pad_to"]
            value = {"content_type": "application/pdf",
                     "base64": b64_str(base + b"%" * (inp["pad_to"] - len(base)))}
        try:
            out = ClairDocument.parse_document(value)
            entry["expect"] = {
                "ok": True,
                "content_type": out["content_type"],
                "base64_sha256": sha256_bytes(out["base64"].encode()),
                "base64_len": len(out["base64"]),
            }
        except ValueError as e:
            entry["expect"] = {"raised": "ValueError", "message": str(e), "code": None}
        golden["document"].append(entry)

    doc_case("uri-valid", {"kind": "uri", "prefix": "data:application/pdf;base64,", "b64": doc_b64})
    doc_case("uri-mixedcase", {"kind": "str", "value": "DaTa:Application/PDF;Base64," + doc_b64})
    doc_case("uri-not-pdf-uri", {"kind": "str", "value": "data:application/json;base64," + doc_b64})
    doc_case("uri-plain-str", {"kind": "str", "value": "hello"})
    doc_case("uri-bad-charset", {"kind": "str", "value": "data:application/pdf;base64,AA-A"})
    doc_case("uri-not-pdf-magic", {"kind": "str", "value": "data:application/pdf;base64," + b64_str(b"NOTPDF-1.4\n")})
    doc_case("dict-valid", {"kind": "file", "path": "fixtures/vision/inputs/doc-synth1.pdf"})
    doc_case("dict-ctype-uppercase", {"kind": "dict", "content_type": "application/PDF", "base64": doc_b64})
    doc_case("dict-extra-field", {"kind": "dict", "content_type": "application/pdf", "base64": doc_b64, "foo": 1})
    doc_case("dict-missing-field", {"kind": "dict", "content_type": "application/pdf"})
    doc_case("dict-base64-int", {"kind": "dict", "content_type": "application/pdf", "base64": 123})
    doc_case("dict-bad-b64", {"kind": "dict", "content_type": "application/pdf", "base64": "AA-A"})
    doc_case("dict-empty-b64", {"kind": "dict", "content_type": "application/pdf", "base64": ""})
    doc_case("dict-not-dict", {"kind": "str", "value": 123})  # falls to str branch below
    golden["document"][-1]["input"] = {"kind": "literal", "value_repr": "int(123)"}
    doc_case("dict-over-4mib", {"kind": "fixture", "name": "pdf-over-4mib.pdf"})
    doc_case("dict-exact-4mib", {
        "kind": "literal-pad",
        "fixture": "pdf-1p.pdf",
        "pad_to": 4 * 1024 * 1024,
    })

    # non-canonical trailing-bit b64 -> canonical re-encode pin
    for i, variant in enumerate(noncanonical_variants(synth1)):
        doc_case("uri-noncanonical-%d" % i,
                 {"kind": "uri", "prefix": "data:application/pdf;base64,", "b64": variant})

    # --- image payloads -------------------------------------------------------
    img_png = save_input_img("img-png-rgb.png", noise_rgb(24, 16, 33))
    rgba = noise_rgb(24, 16, 34).convert("RGBA")
    a = np.array(rgba)[:, :, 3].reshape(16, 24)
    a[:] = (np.arange(24)[None, :] * 16) % 256
    rgba = Image.fromarray(np.dstack([np.array(noise_rgb(24, 16, 34)), a]), "RGBA")
    img_png_rgba = save_input_img("img-png-rgba.png", rgba)
    p_img = Image.new("P", (24, 16))
    p_img.putpalette(list(rng.integers(0, 256, 768, dtype=np.uint8)))
    idx = np.array(noise_rgb(24, 16, 35).convert("L")) % 4
    p_img.putdata(idx.flatten().tolist())
    img_png_trns = save_input_img("img-png-p-trns.png", p_img, transparency=bytes([0, 200, 120, 255]))
    img_jpeg = save_input_img("img-jpeg.jpg", noise_rgb(32, 24, 36), "JPEG", quality=90)
    img_webp = save_input_img("img-webp-lossy.webp", noise_rgb(32, 24, 37), "WEBP", quality=90)
    img_webp_ll = save_input_img("img-webp-lossless.webp", noise_rgb(24, 16, 38), "WEBP", lossless=True)
    f0 = Image.new("RGBA", (20, 16), (200, 30, 30, 255))
    f1 = Image.new("RGBA", (20, 16), (30, 200, 30, 128))
    buf = io.BytesIO()
    f0.save(buf, "WEBP", save_all=True, append_images=[f1], duration=100, loop=0)
    img_webp_anim = save_input("img-webp-anim.webp", buf.getvalue())
    img_big = save_input_img("img-png-4001x4000.png", Image.new("L", (4001, 4000), 128))
    img_bomb = save_input_img("img-png-bomb.png", Image.new("1", (18920, 18920)))
    img_garbage = save_input("img-garbage.bin", bytes(rng.integers(0, 256, 100, dtype=np.uint8)))
    img_trunc_png = {"kind": "file", "path": "fixtures/vision/inputs/img-png-rgb-trunc.png"}
    with open(os.path.join(inputs_dir, "img-png-rgb-trunc.png"), "wb") as f:
        f.write(open(os.path.join(inputs_dir, "img-png-rgb.png"), "rb").read()[:20])
    img_trunc_png["sha256"] = sha256_file(os.path.join(inputs_dir, "img-png-rgb-trunc.png"))
    img_trunc_jpeg = {"kind": "file", "path": "fixtures/vision/inputs/img-jpeg-trunc.jpg"}
    with open(os.path.join(inputs_dir, "img-jpeg-trunc.jpg"), "wb") as f:
        f.write(open(os.path.join(inputs_dir, "img-jpeg.jpg"), "rb").read()[:10])
    img_trunc_jpeg["sha256"] = sha256_file(os.path.join(inputs_dir, "img-jpeg-trunc.jpg"))
    img_bad_webp = save_input("img-webp-bad.webp", b"RIFF\x00\x00\x00\x00WEBPVP8L" + b"\x00" * 16)

    def img_case(name, inp, ctype=None, rotation=None, rotation_mode="absent"):
        entry = {"case": name}
        if inp is None:
            value = None
        elif rotation_mode == "absent":
            value = None
        entry_input = dict(inp) if isinstance(inp, dict) else {"kind": "literal", "value": inp}
        if entry_input.get("kind") in ("file", "fixture") and ctype is not None:
            entry_input["ctype"] = ctype  # battery reconstructs the declared type verbatim
        entry["input"] = entry_input
        # build the python value
        if entry_input.get("kind") == "uri":
            value = entry_input["prefix"] + b64_str(
                open(os.path.join(args.out_dir, "inputs", os.path.basename(entry_input["path"])), "rb").read()
            ) if "path" in entry_input else entry_input["prefix"] + entry_input.get("b64", "")
        elif entry_input.get("kind") == "file":
            rel = entry_input["path"]
            if rel.startswith("fixtures/vision/inputs/"):
                data = open(os.path.join(inputs_dir, rel[len("fixtures/vision/inputs/"):]), "rb").read()
            else:
                data = open(os.path.join(args.fixtures, os.path.basename(rel)), "rb").read()
            value = {"content_type": ctype, "base64": b64_str(data)}
            if rotation_mode == "explicit":
                value["rotation"] = rotation
        elif entry_input.get("kind") == "fixture":
            value = {"content_type": ctype, "base64": b64_str(
                open(os.path.join(args.fixtures, entry_input["name"]), "rb").read())}
        elif entry_input.get("kind") == "dict":
            value = {k: v for k, v in entry_input.items() if k not in ("kind", "rotation_raw")}
            if "rotation_raw" in entry_input:
                value["rotation"] = entry_input["rotation_raw"]
        elif entry_input.get("kind") == "str":
            value = entry_input["value"]
        else:
            value = entry_input.get("value")
        try:
            out = ClairImage.parse_image(value)
            rec = {"ok": True, "content_type": out.get("content_type"),
                   "rotation_in_result": "rotation" in out}
            if "rotation" in out:
                rec["rotation"] = out["rotation"]
            if isinstance(value, dict):
                rec["base64_sha256"] = sha256_bytes(out["base64"].encode())
                rec["base64_len"] = len(out["base64"])
            # model-level fields_set semantics
            model = ClairImage(**out)
            rec["model_fields_set"] = sorted(model.model_fields_set)
            rec["model_rotation"] = model.rotation
            entry["expect"] = rec
        except Exception as e:
            cause = e.__cause__ if e.__cause__ is not None else e
            rec = {"raised": type(e).__name__, "message": str(cause),
                   "code": getattr(cause, "code", None)}
            if isinstance(cause, emb.EmbeddedImageError):
                rec["code"] = cause.code
            entry["expect"] = rec
        golden["image"].append(entry)

    png_b64 = b64_str(open(os.path.join(inputs_dir, "img-png-rgb.png"), "rb").read())
    jpg_b64 = b64_str(open(os.path.join(inputs_dir, "img-jpeg.jpg"), "rb").read())

    img_case("dict-png-valid", {"kind": "file", "path": "fixtures/vision/inputs/img-png-rgb.png"}, ctype="image/png")
    img_case("dict-png-ctype-uppercase", {"kind": "dict", "content_type": "IMAGE/PNG", "base64": png_b64})
    img_case("dict-jpg-normalizes", {"kind": "file", "path": "fixtures/vision/inputs/img-jpeg.jpg"}, ctype="image/jpg")
    img_case("dict-jpeg-explicit", {"kind": "dict", "content_type": "image/jpeg", "base64": jpg_b64})
    img_case("uri-png", {"kind": "uri", "path": "img-png-rgb.png", "prefix": "data:image/png;base64,"})
    img_case("uri-jpeg-mixedcase", {"kind": "uri", "path": "img-jpeg.jpg", "prefix": "data:IMAGE/JPEG;BASE64,"})
    img_case("uri-webp", {"kind": "uri", "path": "img-webp-lossy.webp", "prefix": "data:image/webp;base64,"})
    for _pname, _ptype in (("img-png-rgb.png", "image/png"), ("img-jpeg.jpg", "image/jpeg")):
        _praw = open(os.path.join(inputs_dir, _pname), "rb").read()
        _vs = noncanonical_variants(_praw)
        if _vs:
            img_case("noncanonical-" + _ptype.replace("/", "-"),
                     {"kind": "dict", "content_type": _ptype, "base64": _vs[0]})
            break
    img_case("uri-not-image", {"kind": "str", "value": "data:image/gif;base64," + png_b64})
    img_case("uri-bad-charset", {"kind": "str", "value": "data:image/png;base64,AA-A"})
    img_case("plain-str", {"kind": "str", "value": "hello"})
    img_case("dict-extra-field", {"kind": "dict", "content_type": "image/png", "base64": png_b64, "foo": 1})
    img_case("dict-missing-base64", {"kind": "dict", "content_type": "image/png"})
    img_case("dict-ctype-int", {"kind": "dict", "content_type": 5, "base64": png_b64})
    img_case("dict-base64-int", {"kind": "dict", "content_type": "image/png", "base64": 7})
    img_case("ctype-unsupported-gif", {"kind": "dict", "content_type": "image/gif", "base64": png_b64})
    img_case("ctype-unsupported-bare", {"kind": "dict", "content_type": "png", "base64": png_b64})
    img_case("b64-malformed", {"kind": "dict", "content_type": "image/png", "base64": "AA-A"})
    img_case("b64-empty", {"kind": "dict", "content_type": "image/png", "base64": ""})
    img_case("oversized-fixture", {"kind": "fixture", "name": "pdf-over-4mib.pdf"}, ctype="image/png")
    img_case("garbage-payload", {"kind": "file", "path": "fixtures/vision/inputs/img-garbage.bin"}, ctype="image/png")
    img_case("truncated-png", img_trunc_png, ctype="image/png")
    img_case("truncated-jpeg", img_trunc_jpeg, ctype="image/jpeg")
    img_case("bad-webp", img_bad_webp, ctype="image/webp")
    img_case("type-mismatch-png-decl-jpeg-bytes", {"kind": "file", "path": "fixtures/vision/inputs/img-jpeg.jpg"}, ctype="image/png")
    img_case("type-mismatch-jpeg-decl-png-bytes", {"kind": "file", "path": "fixtures/vision/inputs/img-png-rgb.png"}, ctype="image/jpeg")
    img_case("type-mismatch-webp-decl-png-bytes", {"kind": "file", "path": "fixtures/vision/inputs/img-png-rgb.png"}, ctype="image/webp")
    img_case("dims-over-16m", {"kind": "file", "path": "fixtures/vision/inputs/img-png-4001x4000.png"}, ctype="image/png")
    img_case("bomb-over-2x", {"kind": "file", "path": "fixtures/vision/inputs/img-png-bomb.png"}, ctype="image/png")
    img_case("webp-lossless-valid", {"kind": "file", "path": "fixtures/vision/inputs/img-webp-lossless.webp"}, ctype="image/webp")
    img_case("webp-animated-valid", {"kind": "file", "path": "fixtures/vision/inputs/img-webp-anim.webp"}, ctype="image/webp")
    img_case("png-p-trns-valid", {"kind": "file", "path": "fixtures/vision/inputs/img-png-p-trns.png"}, ctype="image/png")
    img_case("png-rgba-valid", {"kind": "file", "path": "fixtures/vision/inputs/img-png-rgba.png"}, ctype="image/png")

    # rotation domain
    for rot in (0, 90, 180, 270):
        img_case("rotation-%d" % rot,
                 {"kind": "file", "path": "fixtures/vision/inputs/img-png-rgb.png", "rotation": rot},
                 ctype="image/png", rotation=rot, rotation_mode="explicit")
    for bad, repr_ in ((45, "int-45"), (-90, "int--90"), ("90", "str-90"),
                       (True, "bool-true"), (1.5, "float-1-5"), (None, "none"),
                       (90.0, "float-90-0")):
        img_case("rotation-bad-%s" % repr_,
                 {"kind": "dict", "content_type": "image/png", "base64": png_b64,
                  "rotation_raw": bad},
                 ctype="image/png")
    img_case("rotation-with-uri-string", {"kind": "uri", "path": "img-png-rgb.png", "prefix": "data:image/png;base64,"})

    # --- aggregate validators -------------------------------------------------
    for n in (0, 1, 4, 5, 6):
        entry = {"case": "count-%d" % n, "input": [0] * n}
        try:
            emb.validate_image_count([0] * n)
            entry["expect"] = {"ok": True}
        except emb.EmbeddedImageError as e:
            entry["expect"] = {"raised": "EmbeddedImageError", "message": str(e), "code": e.code}
        golden["counts"].append(entry)
    entry = {"case": "count-tuple-5", "input": "tuple(5)"}
    try:
        emb.validate_image_count((0,) * 5)
        entry["expect"] = {"ok": True}
    except emb.EmbeddedImageError as e:
        entry["expect"] = {"raised": "EmbeddedImageError", "message": str(e), "code": e.code}
    golden["counts"].append(entry)
    entry = {"case": "count-str", "input": "str"}
    try:
        emb.validate_image_count("abcd")
        entry["expect"] = {"ok": True}
    except emb.EmbeddedImageError as e:
        entry["expect"] = {"raised": "EmbeddedImageError", "message": str(e), "code": e.code}
    golden["counts"].append(entry)
    mib = 1024 * 1024
    for name, sizes in (("total-0", []), ("total-8mib", [4 * mib, 4 * mib]),
                        ("total-8mib-plus-1", [4 * mib, 4 * mib, 1]),
                        ("total-over", [8 * mib + 1]), ("total-4mib", [4 * mib])):
        entry = {"case": name, "input": sizes}
        try:
            emb.validate_total_image_bytes(sizes)
            entry["expect"] = {"ok": True}
        except emb.EmbeddedImageError as e:
            entry["expect"] = {"raised": "EmbeddedImageError", "message": str(e), "code": e.code}
        golden["counts"].append(entry)

    # --- ImageCache.key -------------------------------------------------------
    doc_inst = ClairDocument(**{"content_type": "application/pdf", "base64": doc_b64})
    img_inst = ClairImage(**{"content_type": "image/png", "base64": png_b64})
    img_rot90 = ClairImage(**{"content_type": "image/png", "base64": png_b64, "rotation": 90})
    img_rot0 = ClairImage(**{"content_type": "image/png", "base64": png_b64, "rotation": 0})
    import types as _t
    duck_min = _t.SimpleNamespace(base64=png_b64)
    duck_full = _t.SimpleNamespace(base64=png_b64, content_type="image/png",
                                   rotation=270, model_fields_set={"rotation"})

    def key_case(name, images, descriptors):
        golden["cache_key"].append({"case": name, "entries": descriptors,
                                    "key": ImageCache.key(images)})

    key_case("empty", [], [])
    key_case("doc", [doc_inst],
             [{"kind": "doc-synth1"}])
    key_case("img", [img_inst],
             [{"kind": "img", "content_type": "image/png", "base64_sha256": sha256_bytes(png_b64.encode()),
               "rotation": None, "rotation_set": False}])
    key_case("img-rot90", [img_rot90],
             [{"kind": "img", "content_type": "image/png", "base64_sha256": sha256_bytes(png_b64.encode()),
               "rotation": 90, "rotation_set": True}])
    key_case("img-rot0-explicit", [img_rot0],
             [{"kind": "img", "content_type": "image/png", "base64_sha256": sha256_bytes(png_b64.encode()),
               "rotation": 0, "rotation_set": True}])
    key_case("doc-img", [doc_inst, img_inst], [{"kind": "doc-synth1"}, {"kind": "img", "content_type": "image/png", "base64_sha256": sha256_bytes(png_b64.encode()), "rotation": None, "rotation_set": False}])
    key_case("img90-doc", [img_rot90, doc_inst], [{"kind": "img", "content_type": "image/png", "base64_sha256": sha256_bytes(png_b64.encode()), "rotation": 90, "rotation_set": True}, {"kind": "doc-synth1"}])
    key_case("duck-minimal", [duck_min], [{"kind": "duck", "content_type": None, "base64_sha256": sha256_bytes(png_b64.encode()), "rotation": None, "rotation_set": None}])
    key_case("duck-full", [duck_full], [{"kind": "duck", "content_type": "image/png", "base64_sha256": sha256_bytes(png_b64.encode()), "rotation": 270, "rotation_set": True}])

    golden["cache_key_defaults"] = {"max_bytes": ImageCache().max_bytes,
                                    "max_entries": ImageCache().max_entries,
                                    "namespace_note": "uuid4().hex per instance — not part of key()"}

    # --- view-key constants (backend.py:533-543 source pin) -------------------
    backend_src = open(os.path.join(args.ref, "backend.py")).read()
    golden["view"] = {
        "VIEW_ID": VIEW_ID,
        "suffix_default": ":default",
        "suffix_identifier": ":identifier:",
        "suffix_view": ":view:",
        "source": "backend.py:533-543",
        "source_pin": all(lit in backend_src for lit in
                          (":identifier:", ":default", ":view:", 'image_identifier.VIEW_ID')),
        "composition": "source_key + (':identifier:' + VIEW_ID if identifier_view else ':default')"
                       " + (':view:' + image_view_key if image_view_key is not None else '')",
    }

    out_json = os.path.join(args.out_dir, "vision-media.json")
    with open(out_json, "w") as f:
        json.dump(golden, f, indent=1)
        f.write("\n")
    print("wrote", out_json, sha256_file(out_json))
    print("wrote", len(os.listdir(inputs_dir)), "input payloads")


if __name__ == "__main__":
    main()