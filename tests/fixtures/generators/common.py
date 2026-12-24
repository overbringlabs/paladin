"""Shared helpers for the paladin fixture generators.

Everything here is deterministic: the same inputs always produce byte-identical
payloads. Image payload sizes are controlled with an inserted tEXt chunk, which
the strict image validator (embedded.py: Pillow verify + content-type + pixel
bounds) accepts as valid ancillary metadata while the decoded byte length is
exactly what the fixture declares.

Reference contract sources (read-only):
  - HF Cloudflare/clairic-flash: clairic_runtime/embedded.py, documents.py,
    api.py, contracts.py, clair_schema.py
  - llama.cpp PR #33729: src/llama-ext.h, tools/server/server-extraction.{h,cpp},
    tests/test-server-component.cpp
"""

from __future__ import annotations

import base64
import io
import struct
import zlib
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = Path("/usr/share/fonts/truetype/dejavu")
FONT_MONO = FONTS / "DejaVuSansMono.ttf"
FONT_MONO_BOLD = FONTS / "DejaVuSansMono-Bold.ttf"
FONT_SANS = FONTS / "DejaVuSans.ttf"
FONT_SANS_BOLD = FONTS / "DejaVuSans-Bold.ttf"

# embedded.py constants (reference runtime)
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MiB, per image, decoded
MAX_IMAGES_BYTES = 8 * 1024 * 1024  # 8 MiB, combined decoded
MAX_PIXELS = 16_000_000

FIXTURES = Path(__file__).resolve().parent.parent


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path), size)


def decoded_base64_size(encoded: str) -> int:
    """Mirror of embedded.decoded_base64_size: what the aggregate limit checks."""
    return len(encoded) * 3 // 4 - (len(encoded) - len(encoded.rstrip("=")))


def to_data_uri(content_type: str, data: bytes) -> str:
    return f"data:{content_type};base64,{base64.b64encode(data).decode('ascii')}"


def to_inline_image(content_type: str, data: bytes) -> dict:
    """A ClairImage wire object: {content_type, base64} (+ optional rotation)."""
    return {"content_type": content_type, "base64": base64.b64encode(data).decode("ascii")}


def png_size(data: bytes) -> tuple[int, int]:
    w, h = struct.unpack(">II", data[16:24])
    return int(w), int(h)


def _png_chunks(data: bytes):
    """Yield (type, payload) for every chunk of a PNG, in order."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos = 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        yield ctype, data[pos + 8 : pos + 8 + length]
        pos += 12 + length


def pad_png_to(src: bytes, target_size: int, keyword: str = "Comment") -> bytes:
    """Insert a tEXt chunk so the PNG is exactly target_size bytes.

    The chunk is inserted before IEND; CRCs of all other chunks are untouched.
    Raises if the source is already at or above the target.
    """
    assert src[:8] == b"\x89PNG\r\n\x1a\n"
    iend = src.rfind(b"\x00\x00\x00\x00IEND")
    assert iend > 0, "no IEND chunk found"
    body = src[:iend]
    tail = src[iend:]
    # chunk overhead: 4 (length) + 4 (type) + len(data) + 4 (crc); data = keyword \0 filler
    filler = target_size - len(body) - len(tail) - 12 - len(keyword) - 1
    assert filler >= 0, f"source {len(body) + len(tail)} already >= target {target_size}"
    text = keyword.encode("latin-1") + b"\x00" + b"." * filler
    chunk = struct.pack(">I", len(text)) + b"tEXt" + text
    chunk += struct.pack(">I", zlib.crc32(b"tEXt" + text) & 0xFFFFFFFF)
    out = body + chunk + tail
    assert len(out) == target_size
    # the result must still be a valid, verifiable PNG of the same dimensions
    img = Image.open(io.BytesIO(out))
    img.verify()
    with Image.open(io.BytesIO(out)) as img2:
        assert img2.format == "PNG"
        w, h = img2.size
        assert w * h <= MAX_PIXELS
    assert decoded_base64_size(base64.b64encode(out).decode()) == len(out)
    return out


def solid_png(width: int, height: int, color=(204, 204, 204)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def cents(value: str) -> int:
    """'404.60' -> 40460; integer cents avoid float drift in expected values."""
    whole, _, frac = value.partition(".")
    frac = (frac + "00")[:2]
    sign = -1 if whole.startswith("-") else 1
    return sign * (abs(int(whole)) * 100 + int(frac))


def money(c: int) -> str:
    sign = "-" if c < 0 else ""
    c = abs(c)
    return f"{sign}{c // 100}.{c % 100:02d}"


def money_f(c: int) -> float:
    return round(c / 100, 2)


def write_json(path: Path, obj) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")