#!/usr/bin/env python3
"""D7 ph2 S11f Cluster B goldens for the paladin image_identifier port.

The reference module (clairic_runtime/image_identifier.py) is the golden
oracle: this generator imports it (PIL 12.3.0 on local python3.10 - the
module's runtime imports are math/re/PIL/image_focus; api/backend sit behind
TYPE_CHECKING) and records outputs for a fixed battery.
tests/test-image-identifier.cpp replays the same battery in C++ against
tools/server/server-image-identifier.{h,cpp}.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_identifier.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/image-identifier.json]

Battery sections:
  - fields: the _ROLE/_EXCLUDED_ROLE selection gate over field names (after
    the [_-]+ -> space label rewrite) and instructions, incl. the prefix-only
    exclusion semantics (an exclusion word counts only BEFORE a role match),
    any()-over-matches, type/knowledge gates and case folding.
  - detail_view: focus_document(image, max_pixels, max_scale=3.0) - the
    abort paths (uniform-white, crop > half, scale <= 1) return the input
    value-identical; the resize path crops + BICUBIC upscales.
  - header_view: the uniform-vs-top-left-pixel gate, the top-40% crop
    (max(1, ceil(h*0.4))), the min(3, sqrt(max_pixels/area)) scale (no
    scale<=1 gate - downscale and the max(1,...) clamp are reachable) and
    the BICUBIC resize.
  - views / content_views: the Python object-identity dance. The port models
    `focused is not image` by value equality: focus_document returns the
    INPUT OBJECT on every abort path and a differently-sized bitmap on the
    resize path (fixtures keep resizes dimension-changing), so value
    equality <=> object identity on the pinned domain. `image is
    unfocused_image` is pointer identity in the port.
  - content_view: the 64x64-resize median background (ImageStat.median =
    histogram upper-middle, int), the >= 160 floor, the >= 32 contrast mask
    (the threshold that lets faint wide noise coexist with a compact block -
    focus aborts on the noise bbox while the content mask sees only the
    block), the +24 padding, the half-area and scale > 1 gates.
  - prepare: the encode-time orchestration replayed with the deterministic
    stub (passthrough gates, child-field selection, by_name task replacement
    with fallback, constraints/salts writes, record.update keys, the
    unfocused-image identity branch in the image_views closure).
  - fuzz_fields / fuzz_views: seeded differential fuzz.

Image fixtures are synthetic PNGs recorded as base64 in the golden; the C++
battery decodes them through the library's own stb PNG path (lossless) and
compares sha256 of the raw RGB bytes.

Known port approximations (documented in the module header, not gated):
- image.mode != "RGB" gates (header_view/content_view): rgb_bitmap is RGB by
  construction (clair_vision image_to_rgb); the port domain is RGB-only.
- prepare's image resolution (record["_original_images"][0] vs
  request.images[0].to_pil()) is the caller's job in the port; the goldens
  strip _original_images from the recorded record and pass the decoded image
  beside it.
- The identity-by-value reduction above: a focus resize that happened to
  reproduce the input bitmap exactly would read as "returned the original";
  no fixture (and no crop+resize on the domain) can do that - the crop is a
  strict sub-rectangle (the >half abort excludes the full-image case).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import io
import json
import math
import platform
import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import PIL
from PIL import Image

HERE = Path(__file__).resolve().parent
GOLDENS = HERE.parent / "goldens"
FUZZ_SEED = 20261219

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.image_identifier with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.image_identifier")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_image(img: Image.Image) -> str:
    return hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest()


def image_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def view_entry(img: Image.Image) -> dict:
    return {"width": img.width, "height": img.height,
            "sha256": sha256_image(img)}


def opt_entry(img: Image.Image | None) -> dict | None:
    return None if img is None else view_entry(img)


# ---------------------------------------------------------------- image fixtures

def solid(width: int, height: int, rgb: tuple) -> Image.Image:
    return Image.new("RGB", (width, height), rgb)


def faint_noise(width: int, height: int, bg: tuple, amp: int, seed: int) -> Image.Image:
    """Deterministic faint noise around bg (every channel within +-amp)."""
    rng = random.Random(seed)
    img = solid(width, height, bg)
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = tuple(
                max(0, min(255, c + rng.randint(-amp, amp))) for c in bg)
    return img


def with_block(img: Image.Image, box: tuple, rgb: tuple) -> Image.Image:
    """Paste a solid block (no antialiasing - ImageDraw-free)."""
    out = img.copy()
    px = out.load()
    x0, y0, x1, y1 = box
    for y in range(y0, y1):
        for x in range(x0, x1):
            if 0 <= x < out.width and 0 <= y < out.height:
                px[x, y] = rgb
    return out


def fixture_identity() -> dict:
    """The named image fixtures shared by the sections."""
    fx = {}
    # Uniform images: focus aborts (white: bbox None; gray: crop > half),
    # header_view aborts (uniform vs top-left pixel).
    fx["solid_white"] = solid(80, 60, (255, 255, 255))
    fx["solid_gray"] = solid(80, 60, (200, 200, 200))
    fx["solid_dark"] = solid(80, 60, (100, 100, 100))
    # Compact dark block on white: focus crops + upscales (scale 3).
    base = solid(80, 60, (255, 255, 255))
    fx["block_small"] = with_block(base, (10, 10, 30, 20), (40, 40, 40))
    # Faint noise over the whole canvas: the non-white bbox spans the canvas
    # (focus aborts), while the >= 32 contrast mask sees only the block.
    noisy = faint_noise(120, 90, (255, 255, 255), 10, seed=7)
    fx["noise_block"] = with_block(noisy, (40, 30, 70, 60), (30, 30, 30))
    fx["noise_only"] = faint_noise(120, 90, (255, 255, 255), 10, seed=7)
    # Dark canvas: median background < 160 kills content_view; focus aborts
    # (crop > half); header_view produces (non-uniform).
    fx["dark_block"] = with_block(faint_noise(120, 90, (100, 100, 100), 8,
                                              seed=11),
                                  (30, 20, 60, 50), (220, 220, 220))
    # Large canvas (area >= max_pixels): the crop scale <= 1 abort path.
    big = faint_noise(1400, 1200, (255, 255, 255), 6, seed=13)
    fx["big_noise_block"] = with_block(big, (600, 500, 700, 560),
                                       (20, 20, 20))
    # A different image for the unfocused-identity "other" cases.
    fx["other"] = solid(50, 40, (10, 200, 10))
    return fx


# ---------------------------------------------------------------- stub encode

STUB_STATE: dict[str, Any] = {"salts": 0, "calls": []}


def reset_stub() -> None:
    STUB_STATE["salts"] = 0
    STUB_STATE["calls"] = []


class FakeRequest:
    """Minimal PredictRequest stand-in: fields + images count + documents.

    model_copy(update={"fields": ...}) mirrors the pydantic call site the
    reference prepare uses (image_identifier.py:147)."""

    def __init__(self, fields: dict, images_count: int = 1,
                 documents: list | None = None):
        self.fields = fields
        self.images = [None] * images_count
        self.documents = documents or []

    def model_copy(self, update: dict) -> "FakeRequest":
        req = FakeRequest(dict(self.fields), len(self.images),
                          list(self.documents))
        req.fields = update.get("fields", self.fields)
        return req


def fake_encode(request: FakeRequest, *, physical_row_view: bool = False,
                identifier_view: bool = False,
                image_views: Callable[[], tuple] | None = None,
                image_view_key: str | None = None, **kw: Any):
    """The deterministic stub the battery replays (header contract).

    The identifier prepare passes identifier_view=True + an image_views
    closure; the stub calls the closure and records one entry per view."""
    STUB_STATE["salts"] += 1
    views = image_views() if image_views is not None else None
    STUB_STATE["calls"].append({
        "fields": json.loads(json.dumps(request.fields)),
        "physical_row_view": physical_row_view,
        "identifier_view": identifier_view,
        "image_view_key": image_view_key,
        "views": None if views is None else [view_entry(v) for v in views],
    })
    child_fields: dict[str, Any] = {}
    child_constraints: dict[str, Any] = {}
    tasks: list = []
    for name in request.fields:
        child_fields[name] = {"stub_field": name}
        child_constraints[name] = {"stub_constraint": name}
        tasks.append([name, [7, 8], {"stub_payload": name}])
    child_record = {
        "fields": child_fields,
        "_ar_constraints": child_constraints,
        "_cache_salt": f"stub-salt-{STUB_STATE['salts']}",
    }
    return (child_record, None, tasks, None, None)


# ---------------------------------------------------------------- sections

def section_fields(itr: Any) -> list:
    cases = []

    def case(name: str, fields: dict) -> None:
        cases.append({
            "name": name,
            "fields": json.loads(json.dumps(fields)),
            "expected": itr.fields(fields),
        })

    # Role hits on the label rewrite (name -> [_-]+ -> " ").
    case("label_invoice_number",
         {"invoice_number": {"type": "text"}})
    case("label_receipt_id",
         {"receipt_id": {"type": "text"}})
    case("label_purchase_order_number",
         {"purchase_order_number": {"type": "text"}})
    case("label_mixed_separators",
         {"a--tracking__reference": {"type": "text"}})
    # "tracking reference": reference is a FIRST-group word but the second
    # group needs number/identifier/id/code -> no match at either position.
    case("label_tracking_reference_no_hit",
         {"tracking_reference": {"type": "text"}})
    # Exclusion in the label prefix (only the text BEFORE the match counts).
    case("label_not_invoice_number",
         {"not_invoice_number": {"type": "text"}})
    case("label_rather_than",
         {"rather_than_invoice_number": {"type": "text"}})
    # Instructions-driven selection.
    case("instr_invoice_number_prefix_clean",
         {"field_1": {"type": "text",
                      "instructions": "Extract the invoice number, not the tracking reference."}})
    case("instr_ignore_excluded",
         {"field_1": {"type": "text",
                      "instructions": "Ignore the invoice number."}})
    case("instr_do_not_excluded",
         {"field_1": {"type": "text",
                      "instructions": "Do not extract the invoice number."}})
    case("instr_exclusion_after_match_does_not_count",
         {"field_1": {"type": "text",
                      "instructions": "The invoice number. Do not include it."}})
    case("instr_first_excluded_second_clean_still_false",
         # "exclude" reaches the SECOND match's prefix too (no . ; : \n in
         # between) -> every match excluded -> any() false.
         {"field_1": {"type": "text",
                      "instructions": "exclude the invoice number and the receipt id"}})
    case("instr_first_clean_any_true",
         {"field_1": {"type": "text",
                      "instructions": "the invoice number, not the receipt id"}})
    case("instr_order_number",
         {"field_1": {"type": "text", "instructions": "the order number"}})
    case("instr_purchase_order_before_order",
         {"field_1": {"type": "text",
                      "instructions": "the purchase order number"}})
    case("instr_case_insensitive",
         {"field_1": {"type": "text", "instructions": "INVOICE   Number"}})
    case("instr_newline_separator",
         {"field_1": {"type": "text", "instructions": "invoice\nnumber"}})
    case("instr_word_boundary_numbers",
         {"field_1": {"type": "text", "instructions": "invoice numbers"}})
    case("instr_no_space_no_match",
         {"field_1": {"type": "text", "instructions": "invoicenumbers"}})
    case("instr_transaction_code",
         {"field_1": {"type": "text", "instructions": "Read the transaction code."}})
    case("instr_account_identifier",
         {"field_1": {"type": "text", "instructions": "account identifier"}})
    case("instr_application_id",
         {"field_1": {"type": "text", "instructions": "application ID"}})
    # Gates: type != text / knowledge truthy / missing type / missing
    # instructions (get default "").
    case("gate_type_number",
         {"invoice_number": {"type": "number"}})
    case("gate_knowledge_true",
         {"invoice_number": {"type": "text", "knowledge": True}})
    case("gate_knowledge_false_falls_through",
         {"invoice_number": {"type": "text", "knowledge": False}})
    case("gate_missing_type",
         {"invoice_number": {}})
    case("gate_label_clean_instructions_missing",
         {"invoice_number": {"type": "text"}})
    # Label clean but instructions excluded -> still selected (any over the
    # two independent _requested_identifier calls is an OR).
    case("or_label_hits_despite_excluded_instructions",
         {"invoice_number": {"type": "text",
                             "instructions": "ignore the tracking reference"}})
    # Multiple fields keep request order.
    case("order_multiple",
         {"receipt_id": {"type": "text"},
          "notes": {"type": "text"},
          "invoice_number": {"type": "text", "knowledge": False},
          "total": {"type": "text"}})
    return cases


def section_detail_view(itr: Any, fx: dict) -> list:
    cases = []

    def case(name: str, img: Image.Image, max_pixels: int = 1600000) -> None:
        cases.append({
            "name": name,
            "image_b64": image_b64(img),
            "max_pixels": max_pixels,
            "expected": view_entry(itr.detail_view(img, max_pixels=max_pixels)),
        })

    case("uniform_white_abort", fx["solid_white"])
    case("uniform_gray_crop_over_half_abort", fx["solid_gray"])
    case("block_small_resize", fx["block_small"])
    case("block_small_max_pixels_small", fx["block_small"], max_pixels=1000)
    case("big_noise_scale_le_one_abort", fx["big_noise_block"])
    return cases


def section_header_view(itr: Any, fx: dict) -> list:
    cases = []

    def case(name: str, img: Image.Image, max_pixels: int = 1600000) -> None:
        cases.append({
            "name": name,
            "image_b64": image_b64(img),
            "max_pixels": max_pixels,
            "expected": opt_entry(itr.header_view(img, max_pixels=max_pixels)),
        })

    case("uniform_white_none", fx["solid_white"])
    case("uniform_gray_none", fx["solid_gray"])
    case("block_header_resize", fx["block_small"])
    case("noise_header", fx["noise_block"])
    # scale = min(3, sqrt(max_pixels/area)): a small max_pixels drives the
    # sqrt branch below 3; a tiny one downscales (no scale<=1 gate) and the
    # max(1, ...) clamp becomes reachable.
    case("header_small_max_pixels_sqrt", fx["block_small"], max_pixels=5000)
    case("header_tiny_max_pixels_downscale_clamp", fx["block_small"],
         max_pixels=4)
    return cases


def section_views(itr: Any, fx: dict) -> list:
    cases = []

    def case(name: str, img: Image.Image, max_pixels: int = 1600000,
             unfocused: str | None = None,
             other: Image.Image | None = None) -> None:
        unfocused_img = None
        if unfocused == "self":
            unfocused_img = img
        elif unfocused == "other":
            unfocused_img = other
        cases.append({
            "name": name,
            "image_b64": image_b64(img),
            "max_pixels": max_pixels,
            "unfocused": unfocused,
            "unfocused_b64": None if unfocused_img is None
                            else image_b64(unfocused_img),
            "expected": [view_entry(v)
                         for v in itr.views(img, max_pixels=max_pixels,
                                            unfocused_image=unfocused_img)],
        })

    # Uniform: focus aborts (identity), header None -> (image,).
    case("solid_white", fx["solid_white"])
    case("solid_gray", fx["solid_gray"])
    # Compact block: focus resizes -> (focused,).
    case("block_small_detail", fx["block_small"])
    # Identity branch: unfocused is the image itself + default max_pixels ->
    # skip detail_view, header path even though focus would have resized.
    case("block_small_unfocused_self", fx["block_small"], unfocused="self")
    # unfocused is a DIFFERENT image -> identity fails -> detail path.
    case("block_small_unfocused_other", fx["block_small"], unfocused="other",
         other=fx["other"])
    # Identity branch requires max_pixels == 1600000: a different budget
    # falls back to detail_view with that budget.
    case("block_small_unfocused_self_other_pixels", fx["block_small"],
         max_pixels=800000, unfocused="self")
    # Noise+block: focus aborts (crop > half), header produced, no content
    # here (views never appends content).
    case("noise_block", fx["noise_block"])
    # Dark canvas: identity abort, header produced.
    case("dark_block", fx["dark_block"])
    return cases


def section_content_view(itr: Any, fx: dict) -> list:
    cases = []

    def case(name: str, img: Image.Image, max_pixels: int = 1600000) -> None:
        cases.append({
            "name": name,
            "image_b64": image_b64(img),
            "max_pixels": max_pixels,
            "expected": opt_entry(itr.content_view(img, max_pixels=max_pixels)),
        })

    case("uniform_white_no_contrast", fx["solid_white"])
    case("uniform_gray_no_contrast", fx["solid_gray"])
    case("dark_bg_below_160", fx["solid_dark"])
    case("block_small_crop_resize", fx["block_small"])
    # The threshold interplay: faint wide noise stays below the >= 32
    # contrast floor while the compact block passes it.
    case("noise_block_mask_sees_block_only", fx["noise_block"])
    case("noise_only_mask_none", fx["noise_only"])
    case("big_noise_block_scale_le_one", fx["big_noise_block"])
    case("block_small_max_pixels_tiny_downscale_none", fx["block_small"],
         max_pixels=100)
    return cases


def section_content_views(itr: Any, fx: dict) -> list:
    cases = []

    def case(name: str, img: Image.Image, max_pixels: int = 1600000,
             unfocused: str | None = None,
             other: Image.Image | None = None) -> None:
        unfocused_img = None
        if unfocused == "self":
            unfocused_img = img
        elif unfocused == "other":
            unfocused_img = other
        cases.append({
            "name": name,
            "image_b64": image_b64(img),
            "max_pixels": max_pixels,
            "unfocused": unfocused,
            "unfocused_b64": None if unfocused_img is None
                            else image_b64(unfocused_img),
            "expected": [view_entry(v) for v in
                         itr.content_views(img, max_pixels=max_pixels,
                                           unfocused_image=unfocused_img)],
        })

    # Detail path: selected[0] is not the image -> no content append.
    case("block_small_detail_no_content", fx["block_small"])
    # Identity path + content: (image, header, content).
    case("noise_block_full_chain", fx["noise_block"])
    # Identity path, header but no content (mask None).
    case("noise_only_header_no_content", fx["noise_only"])
    # Dark canvas: header, content None (median < 160).
    case("dark_block_header_only", fx["dark_block"])
    # Uniform: (image,) only.
    case("solid_white_single", fx["solid_white"])
    # Identity branch through content_views: unfocused self skips detail.
    case("block_small_unfocused_self_full", fx["block_small"],
         unfocused="self")
    return cases


def make_record(fields: dict, annotations: dict) -> dict:
    """The encoded record: fields + annotations + constraints + salts, plus
    the pre-existing keys prepare resets (_ar_prefix/_ar_group_prefixes ->
    []). _original_images is resolved by the caller and stripped."""
    return {
        "fields": json.loads(json.dumps(fields)),
        "_meta": {"extraction_contract": {"fields": json.loads(json.dumps(annotations))}},
        "_ar_constraints": {name: {"c": name} for name in fields},
        "_ar_task_salts": {"pre_existing": "old-salt"},
        "_ar_prefix": [1, 2],
        "_ar_group_prefixes": [{"g": 1}],
    }


def section_prepare(itr: Any, fx: dict) -> list:
    cases = []

    def case(name: str, request_fields: dict, img: Image.Image | None,
             unfocused: str | None = None, images_count: int = 1,
             documents: list | None = None, extra_tasks: list | None = None,
             other: Image.Image | None = None) -> None:
        annotations = {n: {} for n in request_fields}
        record = make_record(request_fields, annotations)
        tasks = [[n, [7, 8], {"stub_payload": n}] for n in request_fields]
        tasks.extend(extra_tasks or [])
        case_input = {
            "name": name,
            "request_fields": json.loads(json.dumps(request_fields)),
            "record": record,
            "seed_tasks": tasks,
            "image_b64": None if img is None else image_b64(img),
            "image_count": images_count,
            "has_documents": bool(documents),
            "unfocused": unfocused,
        }
        # Replay: prepare mutates the record in place - work on a copy.
        work_record = json.loads(json.dumps(record))
        work_img = img
        if work_img is not None:
            work_record["_original_images"] = [work_img]
        unfocused_img = None
        if unfocused == "self":
            unfocused_img = work_img
        elif unfocused == "other":
            unfocused_img = other if other is not None else fx["other"]
        case_input["unfocused_b64"] = (
            None if unfocused_img is None else image_b64(unfocused_img))
        request = FakeRequest(request_fields, images_count,
                              ["doc"] if documents else None)
        reset_stub()
        encoded = itr.prepare(request,
                              (work_record, None, tasks, None, None),
                              fake_encode, unfocused_image=unfocused_img)
        out_record, _, out_tasks, _, _ = encoded
        out_record.pop("_original_images", None)
        case_input["expected_record"] = out_record
        case_input["expected_tasks"] = out_tasks
        case_input["call_log"] = STUB_STATE["calls"]
        cases.append(case_input)

    clean = {"type": "text"}
    case("passthrough_no_selected",
         {"notes": clean, "total": clean}, fx["block_small"])
    case("passthrough_two_images",
         {"invoice_number": clean}, fx["block_small"], images_count=2)
    case("passthrough_documents",
         {"invoice_number": clean}, fx["block_small"], documents=["d"])
    case("happy_two_selected",
         {"invoice_number": clean,
          "notes": clean,
          "receipt_id": clean},
         fx["noise_block"])
    case("happy_by_name_fallback_keeps_unknown_tasks",
         {"invoice_number": clean},
         fx["noise_block"],
         extra_tasks=[["unrelated", [7, 8], {"stub_payload": "unrelated"}],
                      ["invoice_number_old", [1], {"stub_payload": "old"}]])
    case("unfocused_self_identity_views",
         {"invoice_number": clean}, fx["noise_block"], unfocused="self")
    case("unfocused_other_detail_views",
         {"invoice_number": clean}, fx["noise_block"], unfocused="other",
         other=fx["other"])
    case("passthrough_zero_images",
         {"invoice_number": clean}, None, images_count=0)
    return cases


def section_fuzz_fields(itr: Any) -> list:
    rng = random.Random(FUZZ_SEED)
    first = ["invoice", "receipt", "purchase order", "order", "tracking",
             "reference", "transaction", "account", "application", "widget",
             "not", "exclude", "ignore", "rather than", "the", "total"]
    second = ["number", "identifier", "id", "code", "name", "amount", ""]
    tail = [".", ";", ":", "\n", "", " ok", " field"]
    cases = []
    for i in range(160):
        n_words = rng.randint(1, 5)
        words = [rng.choice(first) for _ in range(n_words)]
        sep = rng.choice([" ", "  ", "\n", "_", "-", "__"])
        value = sep.join(words)
        if rng.random() < 0.4:
            value += rng.choice(second)
        value += rng.choice(tail)
        spec = {"type": rng.choice(["text", "text", "number"]),
                "instructions": value}
        if rng.random() < 0.2:
            spec["knowledge"] = rng.choice([True, False, 0, ""])
        name = rng.choice(["invoice_number", "field_x", "a--b__c",
                           "total", "not_invoice_number"])
        spec_name = rng.choice([name, "invoice_number", "zzz_id"])
        cases.append({
            "name": f"fuzz_fields/{i}",
            "fields": {spec_name: spec},
            "expected": itr.fields({spec_name: spec}),
        })
    return cases


def section_fuzz_views(itr: Any, fx: dict) -> list:
    rng = random.Random(FUZZ_SEED + 1)
    cases = []
    for i in range(48):
        w = rng.randint(30, 140)
        h = rng.randint(24, 110)
        bg_c = rng.randint(90, 255)
        bg = (bg_c, bg_c, bg_c)
        img = faint_noise(w, h, bg, rng.randint(0, 40), seed=FUZZ_SEED + 2 + i)
        if rng.random() < 0.7:
            bw = rng.randint(4, max(5, w // 3))
            bh = rng.randint(4, max(5, h // 3))
            bx = rng.randint(0, max(0, w - bw))
            by = rng.randint(0, max(0, h - bh))
            dark = rng.randint(0, 80)
            img = with_block(img, (bx, by, bx + bw, by + bh),
                             (dark, dark, dark))
        unfocused = rng.choice([None, None, "self"])
        unfocused_img = img if unfocused == "self" else None
        cases.append({
            "name": f"fuzz_views/{i}",
            "image_b64": image_b64(img),
            "unfocused": unfocused,
            "unfocused_b64": None if unfocused_img is None
                            else image_b64(unfocused_img),
            "expected": [view_entry(v) for v in
                         itr.content_views(img, unfocused_image=unfocused_img)],
        })
    return cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime")
    ap.add_argument("--out", default=str(GOLDENS / "image-identifier.json"))
    args = ap.parse_args()
    ref_dir = Path(args.ref)
    if not ref_dir.is_dir():
        print(f"ref dir missing: {ref_dir}", file=sys.stderr)
        return 2
    itr = load_ref(ref_dir)
    fx = fixture_identity()
    golden = {
        "meta": {
            "module": "clairic_runtime/image_identifier.py",
            "ref_sha256": sha256_file(ref_dir / "image_identifier.py"),
            "focus_sha256": sha256_file(ref_dir / "image_focus.py"),
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
        "fields": section_fields(itr),
        "detail_view": section_detail_view(itr, fx),
        "header_view": section_header_view(itr, fx),
        "views": section_views(itr, fx),
        "content_view": section_content_view(itr, fx),
        "content_views": section_content_views(itr, fx),
        "prepare": section_prepare(itr, fx),
        "fuzz_fields": section_fuzz_fields(itr),
        "fuzz_views": section_fuzz_views(itr, fx),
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
