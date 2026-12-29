#!/usr/bin/env python3
"""D7 ph3 S11 Cluster C goldens for the paladin image_focus port.

The reference module (clairic_runtime/image_focus.py) is the golden oracle:
this generator imports it (PIL 12.3.0 on local python3.10 - the module's
runtime imports are PIL only; api/backend sit behind TYPE_CHECKING) and
records outputs for a fixed battery.
tests/test-image-focus.cpp replays the same battery in C++ against
tools/server/server-image-focus.{h,cpp}, AND replays the S12a oracle-pinned
focus section of tests/goldens/vision-pipeline.json (8 cases, Pillow 13.0.0
oracle) through the server surface for pixel-exact resize confirmation.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_focus.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/image-focus.json]

Battery sections:
  - copy_instruction: the byte-exact constant (value + sha256 + length; the
    constant is read from the live reference, never transcribed).
  - preserve: preserve_scalar_fields over a fixed corpus - the type == "text"
    gate (13), the falsy-knowledge gate (14), the str-instructions gate (15),
    the {**spec} append (12, input never mutated) and the passthrough
    identity (16).
  - preserve_errors: the AttributeError domain (non-object fields / spec) -
    the port re-raises as std::logic_error (PORT_ERROR_MAP precedent).
  - focus: focus_document over synthetic fixtures (abort paths - bbox None,
    crop > half area, scale <= 1 - return the input value-identical; resize
    paths crop + BICUBIC upscale), defaults and explicit params.
  - focus_fuzz: seeded differential fuzz over small synthetic pages.

Known port approximations (documented in the module header, not gated):
- image.mode != "RGB" gates (24-25): rgb_bitmap is RGB by construction
  (clair_vision::image_to_rgb guarantees the mode); the port domain is
  RGB-only.
- The max(1, ...) clamp (46) is unreachable on the resize path (scale > 1
  strictly and crop dims >= 1 imply int(w*scale) >= 1); transcribed anyway.
- The reference returns the SAME spec/image object on passthrough/abort; the
  port returns the same json value / bitmap value. `unchanged` below is the
  reference's object identity (`out is im`); the battery checks value
  equality on it (the image_identifier reduction: on the pinned domain a
  focus resize never reproduces the input value).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import io
import json
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import PIL
from PIL import Image

HERE = Path(__file__).resolve().parent
GOLDENS = HERE.parent / "goldens"
FUZZ_SEED = 20261221

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.image_focus with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.image_focus")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_image(img: Image.Image) -> str:
    return hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest()


def image_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- image fixtures

def solid(width: int, height: int, rgb: tuple) -> Image.Image:
    return Image.new("RGB", (width, height), rgb)


def page(width: int, height: int) -> Image.Image:
    return solid(width, height, (255, 255, 255))


def with_block(img: Image.Image, box: tuple, rgb: tuple) -> Image.Image:
    """Paint a solid block (no antialiasing - ImageDraw-free)."""
    out = img.copy()
    px = out.load()
    x0, y0, x1, y1 = box
    for y in range(y0, y1):
        for x in range(x0, x1):
            if 0 <= x < out.width and 0 <= y < out.height:
                px[x, y] = rgb
    return out


# ---------------------------------------------------------------- sections

def section_copy_instruction(imf: Any) -> dict:
    value = imf.COPY_INSTRUCTION
    return {
        "value": value,
        "sha256": hashlib.sha256(value.encode()).hexdigest(),
        "length": len(value),
    }


PRESERVE_CORPUS: list[tuple[str, dict]] = [
    ("append_missing_instructions", {"a": {"type": "text"}}),
    ("append_existing_instructions",
     {"a": {"type": "text", "instructions": "Copy it"}}),
    ("append_empty_instructions", {"a": {"type": "text", "instructions": ""}}),
    ("append_unicode_instructions",
     {"a": {"type": "text", "instructions": "Copy the 数值 verbatim"}}),
    ("knowledge_false_appends", {"a": {"type": "text", "knowledge": False}}),
    ("knowledge_zero_appends", {"a": {"type": "text", "knowledge": 0}}),
    ("knowledge_empty_string_appends",
     {"a": {"type": "text", "knowledge": ""}}),
    ("knowledge_null_appends", {"a": {"type": "text", "knowledge": None}}),
    ("knowledge_empty_list_appends", {"a": {"type": "text", "knowledge": []}}),
    ("knowledge_true_passes", {"a": {"type": "text", "knowledge": True}}),
    ("knowledge_one_passes", {"a": {"type": "text", "knowledge": 1}}),
    ("knowledge_string_passes", {"a": {"type": "text", "knowledge": "x"}}),
    ("knowledge_list_passes", {"a": {"type": "text", "knowledge": [1]}}),
    ("knowledge_dict_passes", {"a": {"type": "text", "knowledge": {"k": 1}}}),
    ("instructions_number_passes",
     {"a": {"type": "text", "instructions": 42}}),
    ("instructions_null_passes", {"a": {"type": "text", "instructions": None}}),
    ("instructions_empty_list_passes",
     {"a": {"type": "text", "instructions": []}}),
    ("instructions_empty_dict_passes",
     {"a": {"type": "text", "instructions": {}}}),
    ("instructions_bool_passes", {"a": {"type": "text", "instructions": True}}),
    ("type_number_passes", {"a": {"type": 1}}),
    ("type_bool_passes", {"a": {"type": True}}),
    ("type_null_passes", {"a": {"type": None}}),
    ("type_list_passes", {"a": {"type": ["text"]}}),
    ("type_missing_passes", {"a": {"knowledge": False}}),
    ("type_text_upper_passes", {"a": {"type": "Text"}}),
    ("type_number_value_passes",
     {"a": {"type": "number", "instructions": "page 2"}}),
    ("extra_keys_kept_on_append",
     {"a": {"type": "text", "source_only": True, "knowledge": False,
            "max_length": 40}}),
    ("extra_keys_kept_on_passthrough",
     {"a": {"type": "number", "source_only": True}}),
    ("mixed_fields", {
        "invoice_number": {"type": "text", "instructions": "Copy"},
        "total": {"type": "number"},
        "notes": {"type": "text", "knowledge": True},
        "due_date": {"type": "date", "instructions": ""},
    }),
    ("empty_fields", {}),
]


def section_preserve(imf: Any) -> list:
    cases = []
    for name, fields in PRESERVE_CORPUS:
        work = json.loads(json.dumps(fields))
        before = json.loads(json.dumps(fields))
        out = imf.preserve_scalar_fields(work)
        # The reference never mutates the input (12 builds a new dict; 16
        # returns the same object untouched).
        assert work == before, f"{name}: input mutated"
        cases.append({
            "name": name,
            "fields": fields,
            "expected": json.loads(json.dumps(out)),
            "input_unchanged": True,
        })
    return cases


def section_preserve_errors(imf: Any) -> list:
    cases = []
    for name, fields in [
        ("fields_list", []),
        ("fields_string", "abc"),
        ("fields_number", 42),
        ("fields_null", None),
        ("spec_list", {"a": []}),
        ("spec_string", {"a": "x"}),
        ("spec_number", {"a": 1}),
    ]:
        try:
            imf.preserve_scalar_fields(fields)
        except AttributeError:
            cases.append({"name": name, "fields": fields,
                          "error": "AttributeError"})
        else:
            raise AssertionError(f"{name}: expected AttributeError")
    return cases


def focus_case(imf: Any, name: str, img: Image.Image,
               params: dict | None) -> dict:
    if params is None:
        out = imf.focus_document(img)
    else:
        out = imf.focus_document(img, **params)
    unchanged = out is img
    entry = {
        "name": name,
        "params": params,
        "dims": [img.width, img.height],
        "input_b64": image_b64(img),
        "expect": {"width": out.width, "height": out.height,
                   "sha256": sha256_image(out)},
        "unchanged": unchanged,
    }
    if unchanged:
        assert out.size == img.size and sha256_image(out) == sha256_image(img)
    return entry


def section_focus(imf: Any) -> list:
    corner = with_block(page(500, 400), (20, 15, 80, 60), (0, 0, 0))
    center = with_block(page(500, 400), (200, 150, 300, 250), (0, 0, 0))
    edges = with_block(page(500, 400), (0, 0, 30, 40), (0, 0, 0))
    edges = with_block(edges, (460, 360, 500, 400), (0, 0, 0))
    big = with_block(page(600, 500), (10, 10, 590, 490), (0, 0, 0))
    wide = with_block(page(4000, 1000), (1000, 0, 2800, 1000), (0, 0, 0))
    tiny = with_block(page(500, 500), (245, 245, 255, 255), (0, 0, 0))
    fractional = with_block(page(2000, 1500), (300, 200, 900, 800),
                            (0, 0, 0))
    return [
        focus_case(imf, "default_corner", corner, None),
        focus_case(imf, "default_center", center, None),
        focus_case(imf, "default_edges", edges, None),
        focus_case(imf, "default_all_white", page(300, 200), None),
        focus_case(imf, "default_big_content", big, None),
        focus_case(imf, "default_scale_le1", wide, None),
        focus_case(imf, "default_tiny", tiny, None),
        focus_case(imf, "default_fractional", fractional, None),
        focus_case(imf, "params_max_scale_3", corner,
                   {"max_pixels": 1600000, "max_scale": 3.0}),
        focus_case(imf, "params_max_pixels_small", corner,
                   {"max_pixels": 25000, "max_scale": 2.0}),
        focus_case(imf, "params_scale_le1", corner,
                   {"max_pixels": 8000, "max_scale": 1.5}),
    ]


def section_focus_fuzz(imf: Any) -> list:
    rng = random.Random(FUZZ_SEED)
    cases = []
    for i in range(12):
        w = rng.choice([120, 200, 320, 480])
        h = rng.choice([90, 160, 240, 400])
        img = page(w, h)
        # 0-3 blocks at random positions/sizes/colors.
        for _ in range(rng.randint(0, 3)):
            bw = rng.randint(1, max(1, w // 3))
            bh = rng.randint(1, max(1, h // 3))
            x0 = rng.randint(0, max(0, w - bw))
            y0 = rng.randint(0, max(0, h - bh))
            rgb = tuple(rng.randint(0, 200) for _ in range(3))
            img = with_block(img, (x0, y0, x0 + bw, y0 + bh), rgb)
        cases.append(focus_case(imf, f"fuzz-{i:02d}", img, None))
    return cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime")
    ap.add_argument("--out", default=str(GOLDENS / "image-focus.json"))
    args = ap.parse_args()
    ref_dir = Path(args.ref)
    if not ref_dir.is_dir():
        print(f"ref dir missing: {ref_dir}", file=sys.stderr)
        return 2
    imf = load_ref(ref_dir)
    golden = {
        "meta": {
            "module": "clairic_runtime/image_focus.py",
            "ref_sha256": sha256_file(ref_dir / "image_focus.py"),
            "copy_instruction_sha256": hashlib.sha256(
                imf.COPY_INSTRUCTION.encode()).hexdigest(),
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "numpy": np.__version__,
            "fuzz_seed": FUZZ_SEED,
            "notes": "focus pixel-exactness for the resize paths is "
                     "additionally replayed from tests/goldens/"
                     "vision-pipeline.json (S12a oracle: Pillow 13.0.0, "
                     "8 default-param cases) through the server surface in "
                     "the same battery; local fixtures use PIL 12.3.0 (the "
                     "resize_pillow core is verified against both - "
                     "vision-pipeline provenance note). Paths in the "
                     "vision-pipeline replay resolve against tests/.",
        },
        "copy_instruction": section_copy_instruction(imf),
        "preserve": section_preserve(imf),
        "preserve_errors": section_preserve_errors(imf),
        "focus": section_focus(imf),
        "focus_fuzz": section_focus_fuzz(imf),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=1) + "\n")
    counts = {k: (len(v) if isinstance(v, list) else 1)
              for k, v in golden.items()}
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print("sections:", json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
