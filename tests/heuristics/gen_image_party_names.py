#!/usr/bin/env python3
"""D7 ph2 S11f Cluster B goldens for the paladin image_party_names port.

The reference module (clairic_runtime/image_party_names.py) is the golden
oracle: this generator imports it (numpy/PIL on local python3.10 - the
module has no package-internal imports) and records outputs for a fixed
battery. tests/test-image-party-names.cpp replays the same battery in C++
against tools/server/server-image-party-names.{h,cpp}.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_party_names.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/image-party-names.json]

Battery sections:
  - fields: the schema selector (type/knowledge/instructions gates, the
    first-clause split, \\bname\\b + _ROLE + not _OTHER_VALUE, ci fold incl.
    U+017F, the bill[- ]?to alternatives);
  - header_detail: the None gates (corner pixel, ink mean, band count/height,
    white block) + detail cases (dims + sha256 of raw RGB through the
    BICUBIC resize);
  - views: the (image[, detail]) composition;
  - fuzz_fields / fuzz_header_detail: seeded differential fuzz.

Image fixtures are synthetic PNGs recorded as base64 in the golden; the C++
battery decodes them through the library's own stb PNG path (lossless) and
compares sha256 of the raw RGB bytes.

Known port approximations (documented in the module header, not gated):
- image.mode != "RGB" gate: rgb_bitmap is RGB by construction;
- the ci fold is the committed py_ci_fold precedent (ASCII + U+017F); full
  Unicode case folding is out of domain;
- header_detail assumes a non-empty image (getpixel((0,0))); a 0-dimension
  bitmap yields nullopt in the port instead of raising.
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
FUZZ_SEED = 20261216

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.image_party_names")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_image(img: Image.Image) -> str:
    return hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest()


def image_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- image fixtures

def blank(width: int = 300, height: int = 200, corner=(255, 255, 255)) -> Image.Image:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    img.putpixel((0, 0), corner)
    return img


def header_image(bands: list[tuple[int, int]], width: int = 300,
                 height: int = 200, corner=(255, 255, 255)) -> Image.Image:
    """White canvas with (top, height) ink bands."""
    img = blank(width, height, corner)
    px = img.load()
    for top, h in bands:
        for y in range(top, top + h):
            for x in range(20, width - 20):
                px[x, y] = (20, 20, 20)
    return img


# ---------------------------------------------------------------- sections

def section_fields(ipn: Any) -> list[dict]:
    cases: list[dict] = []

    def add(name: str, schema: dict) -> None:
        cases.append({"name": name, "schema": schema,
                      "expected": ipn.fields(schema)})

    add("happy_seller", {
        "seller_name": {"type": "text",
                        "instructions": "The seller's name as printed on the document."}})
    add("non_text_type", {
        "seller_name": {"type": "number",
                        "instructions": "The seller's name as printed."}})
    add("missing_type", {
        "seller_name": {"instructions": "The seller's name as printed."}})
    add("knowledge_true", {
        "seller_name": {"type": "text", "knowledge": True,
                        "instructions": "The seller's name as printed."}})
    add("knowledge_empty_list_falsy", {
        "seller_name": {"type": "text", "knowledge": [],
                        "instructions": "The seller's name as printed."}})
    add("instructions_non_str", {
        "seller_name": {"type": "text", "instructions": 5}})
    add("missing_instructions", {
        "seller_name": {"type": "text"}})
    add("no_name_word", {
        "seller_name": {"type": "text",
                        "instructions": "The seller legal entity title."}})
    add("no_role_word", {
        "seller_name": {"type": "text",
                        "instructions": "The buyer name field."}})
    add("other_value_amount", {
        "seller_name": {"type": "text",
                        "instructions": "The seller name and its amount."}})
    add("other_value_row", {
        "seller_name": {"type": "text",
                        "instructions": "The seller name on each row."}})
    add("clause_split_dot", {
        "seller_name": {"type": "text",
                        "instructions": "Total due. The seller name."}})
    add("clause_split_newline", {
        "seller_name": {"type": "text",
                        "instructions": "First line.\nThe seller name."}})
    add("name_after_split_not_selected", {
        "seller_name": {"type": "text",
                        "instructions": "The vendor entity. Print the name."}})
    add("ci_upper", {
        "seller_name": {"type": "text",
                        "instructions": "THE SELLER NAME, PRINTED EXACTLY."}})
    add("bill_to_hyphen", {
        "seller_name": {"type": "text",
                        "instructions": "The bill-to name as printed."}})
    add("bill_to_space", {
        "seller_name": {"type": "text",
                        "instructions": "The bill to name as printed."}})
    add("bill_to_solid", {
        "seller_name": {"type": "text",
                        "instructions": "The billto name as printed."}})
    add("long_s_role", {
        "seller_name": {"type": "text",
                        "instructions": "The \u017feller name as printed."}})
    add("name_inside_word", {
        "seller_name": {"type": "text",
                        "instructions": "The seller filename field."}})
    add("role_inside_word", {
        "seller_name": {"type": "text",
                        "instructions": "The wholesaler name field."}})
    add("multi_field_order", {
        "payee_name": {"type": "text",
                       "instructions": "The payee name as printed."},
        "seller_name": {"type": "text",
                        "instructions": "The seller name as printed."},
        "goods_name": {"type": "text",
                       "instructions": "The product name only."}})
    add("guest_and_organization", {
        "guest_label": {"type": "text",
                        "instructions": "The guest name on the booking."}})
    add("legal_name", {
        "legal_name": {"type": "text",
                       "instructions": "The legal name of the company."}})
    return cases


def section_header_detail(ipn: Any) -> list[dict]:
    cases: list[dict] = []

    def add(name: str, img: Image.Image, max_pixels: int = 1600000) -> None:
        detail = ipn.header_detail(img, max_pixels=max_pixels)
        case = {
            "name": name,
            "input_b64": image_b64(img),
            "input_sha256": sha256_image(img),
            "width": img.width,
            "height": img.height,
            "max_pixels": max_pixels,
        }
        if detail is None:
            case["expected"] = None
        else:
            case["expected"] = {
                "width": detail.width,
                "height": detail.height,
                "sha256": sha256_image(detail),
            }
        cases.append(case)

    add("non_white_corner", header_image([(20, 10)], corner=(0, 0, 0)))
    add("blank_small_no_bands", blank(100, 100))
    img = blank(100, 100)
    px = img.load()
    for y in range(50):  # top half dark: corner stays white, mean > 0.22
        for x in range(100):
            px[x, y] = (0, 0, 0)
    add("ink_mean_over_dark_top", img)
    add("no_bands_blank", blank())
    add("band_too_short", header_image([(20, 4)]))
    add("band_too_tall", header_image([(20, 40)]))
    add("happy_two_bands", header_image([(20, 10), (60, 12)]))
    img = blank(600, 400)
    px = img.load()
    for top in (10, 30, 50, 70, 90, 110):  # six valid bands (h=9)
        for y in range(top, top + 9):
            for x in range(20, 580):
                px[x, y] = (20, 20, 20)
    for y in range(150, 170):  # 7th band h=20: excluded by [:6]
        for x in range(20, 580):
            px[x, y] = (20, 20, 20)
    add("seven_bands_first_six", img)
    add("single_band_happy", header_image([(20, 10)]))
    # gray band rows are not ink (<200) but are non-white: the dark band's
    # block margin must not swallow them (block ends at last dark band + 24).
    img = blank(300, 200)
    px = img.load()
    for y in range(20, 30):
        for x in range(20, 280):
            px[x, y] = (20, 20, 20)
    for y in range(80, 90):  # light gray: non-white, not ink
        for x in range(20, 280):
            px[x, y] = (220, 220, 220)
    add("gray_band_outside_block", img)
    add("width_400_scale_three", header_image([(20, 10)], width=400))
    img = blank(400, 120)
    px = img.load()
    for y in range(20, 30):  # ink confined to the right edge
        for x in range(360, 399):
            px[x, y] = (20, 20, 20)
    add("bbox_right_edge", img)
    add("scale_cap_three", header_image([(10, 10)], width=800, height=600))
    add("custom_max_pixels", header_image([(20, 10), (60, 12)]), max_pixels=100000)
    return cases


def section_views(ipn: Any) -> list[dict]:
    cases: list[dict] = []
    fixtures = {
        "happy_two_bands": header_image([(20, 10), (60, 12)]),
        "no_bands_blank": blank(),
        "non_white_corner": header_image([(20, 10)], corner=(0, 0, 0)),
    }
    for name, img in fixtures.items():
        views = ipn.views(img)
        cases.append({
            "name": name,
            "input_b64": image_b64(img),
            "expected": [{"width": v.width, "height": v.height,
                          "sha256": sha256_image(v)} for v in views],
        })
    return cases


# ---------------------------------------------------------------- fuzz

def fuzz_fields_cases() -> list[dict]:
    rng = random.Random(FUZZ_SEED)
    keys = ["seller_name", "payee_name", "vendor_id", "customer_name",
            "bill_to", "goods_name", "note"]
    name_clauses = ["the seller name", "the name", "NAME", "the payee name",
                    "filename", "wholesaler name", "the name of the vendor"]
    role_clauses = ["seller", "vendor", "customer", "payee", "bill-to",
                    "bill to", "billto", "\u017feller", "guest", "merchant", " wholesaler"]
    other_clauses = ["amount", "row", "date", "code", "number", "address",
                     "identifier", "label", "price"]
    neutral = ["as printed", "exactly", "on the document", "the", "legal entity"]
    cases = []
    for index in range(80):
        n_fields = rng.randint(1, 3)
        schema = {}
        for _ in range(n_fields):
            key = rng.choice(keys)
            if key in schema:
                continue
            type_ = rng.choice(["text", "text", "text", "number", "list"])
            knowledge = rng.choice([None, None, None, True, False, []])
            parts = []
            if rng.random() < 0.7:
                parts.append(rng.choice(role_clauses))
            if rng.random() < 0.7:
                parts.append(rng.choice(name_clauses))
            if rng.random() < 0.4:
                parts.append(rng.choice(other_clauses))
            parts.extend(rng.sample(neutral, rng.randint(0, 2)))
            instructions = " ".join(parts)
            if rng.random() < 0.25:  # split the clause somewhere
                cut = rng.randint(1, max(1, len(instructions) - 1))
                sep = rng.choice([". ", ".\n", "\n"])
                instructions = instructions[:cut] + sep + instructions[cut:]
            spec: dict[str, Any] = {}
            if rng.random() < 0.9:
                spec["type"] = type_
            if knowledge is not None:
                spec["knowledge"] = knowledge
            if rng.random() < 0.9:
                spec["instructions"] = instructions
            schema[key] = spec
        cases.append({"index": index, "schema": schema})
    return cases


def fuzz_header_detail_cases() -> list[dict]:
    rng = random.Random(FUZZ_SEED + 1)
    cases = []
    for index in range(40):
        width = rng.choice([120, 200, 300, 400])
        height = rng.choice([100, 160, 200])
        corner = rng.choice([(255, 255, 255), (255, 255, 255), (250, 250, 250),
                             (0, 0, 0)])
        img = blank(width, height, corner)
        px = img.load()
        n_bands = rng.randint(0, 8)
        tops = sorted(rng.sample(range(0, max(1, height - 40)), n_bands)) if n_bands else []
        for top in tops:
            h = rng.choice([4, 8, 10, 16, 32, 40])
            color = rng.choice([(20, 20, 20), (20, 20, 20), (220, 220, 220)])
            x0 = rng.randint(0, max(0, width // 2))
            x1 = rng.randint(x0 + 1, width)
            for y in range(top, min(top + h, height)):
                for x in range(x0, x1):
                    px[x, y] = color
        cases.append({"index": index, "img": img})
    return cases


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--out", default=GOLDENS / "image-party-names.json", type=Path)
    args = parser.parse_args()

    ref_dir = args.ref.resolve()
    ipn = load_ref(ref_dir)

    meta = {
        "generator": "gen_image_party_names.py",
        "seed": FUZZ_SEED,
        "reference": {
            "image_party_names.py": sha256_file(ref_dir / "image_party_names.py"),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
    }

    goldens: dict[str, Any] = {"meta": meta}
    goldens["fields"] = section_fields(ipn)
    goldens["header_detail"] = section_header_detail(ipn)
    goldens["views"] = section_views(ipn)
    goldens["fuzz_fields"] = [
        {"index": c["index"], "schema": c["schema"],
         "expected": ipn.fields(c["schema"])}
        for c in fuzz_fields_cases()
    ]
    fuzz_hd = []
    for c in fuzz_header_detail_cases():
        detail = ipn.header_detail(c["img"])
        fuzz_hd.append({
            "index": c["index"],
            "input_b64": image_b64(c["img"]),
            "input_sha256": sha256_image(c["img"]),
            "expected": None if detail is None else {
                "width": detail.width, "height": detail.height,
                "sha256": sha256_image(detail)},
        })
    goldens["fuzz_header_detail"] = fuzz_hd

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(goldens, indent=1) + "\n")
    counts = {k: (len(v) if isinstance(v, list) else "-") for k, v in goldens.items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
