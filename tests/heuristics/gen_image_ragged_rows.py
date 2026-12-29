#!/usr/bin/env python3
"""D7 ph2 S11f Cluster B goldens for the paladin image_ragged_rows port.

The reference module (clairic_runtime/image_ragged_rows.py) is the golden
oracle: this generator imports it (numpy 2.2.6 / PIL 12.3.0 on local
python3.10 - the modules' runtime imports are schema-only; api/backend sit
behind TYPE_CHECKING) and records outputs for a fixed battery.
tests/test-image-ragged-rows.cpp replays the same battery in C++ against
tools/server/server-image-ragged-rows.{h,cpp} and deep-compares type-strictly
(int-vs-float distinctions are part of the contract: p_null/log_probability
products and sums stay int when all operands are int).

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_ragged_rows.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/image-ragged-rows.json]

Battery sections:
  - detect: the ragged geometry matrix. Fixtures are built so image_table_rows
    detect MISSES (the mutual-exclusion gate at image_ragged_rows.py:48-49):
    3-band canvases fail the table >= 4-candidate gate, 5-band uniform-sep
    canvases fail the header-distance gate, and the table fixture itself hits
    table detect -> ragged None. Dimension/ink-mean gates, candidate gates
    (short bands, adjacency, separator width, ink past last separator,
    contiguity, uniform separator counts, height/spacing variance).
  - views: the per-row crops (0, max(0, top-3), width, min(height, bottom+3))
    including both clamps.
  - eligible: the _eligible spec gate (billed/financial scopes, Exclude-tail
    negation/financial/include rules, wrapped descriptions, child typing).
  - row_fields: the {gate, row} child field pair (wrapped membership/readout
    clauses + the wrapped-negative override).
  - prepare: the encode-time orchestration replayed with the deterministic
    stub encode documented in server-image-table-rows.h (passthrough gates,
    eligibility filter, max_items skip, partial-view retained pops,
    multi-parent, gate-name collision, call log).
  - assemble: the answer builder (selection/complete/valid/p_excluded
    int-float/log_probability/failure_reason matrices).
  - fuzz_runs / fuzz_eligible / fuzz_assemble: seeded differential fuzz.

Image fixtures are synthetic PNGs recorded as base64 in the golden; the C++
battery decodes them through the library's own stb PNG path (lossless) and
compares sha256 of the raw RGB bytes.

Known port approximations (documented in the module header, not gated):
- image.mode != "RGB" gate: rgb_bitmap is RGB by construction;
- scale: the reference annotates float but the backend pins int 2 (the
  view-key interpolation renders "2", never "2.0");
- gate-name sha256 collision loops beyond the "_" suffix (the multi_parent_
  shared-children fixture pins one collision round);
- numpy bignum/exact-rational domain beyond int64; non-finite
  log_probability values cannot travel through JSON goldens;
- prepare's image resolution (record["_original_images"][0] vs
  request.images[0].to_pil()) is the caller's job in the port; the goldens
  strip _original_images from the recorded record and pass the decoded
  image beside it.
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
from typing import Any, Callable

import numpy as np
import PIL
from PIL import Image

HERE = Path(__file__).resolve().parent
GOLDENS = HERE.parent / "goldens"
FUZZ_SEED = 20261218

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.image_ragged_rows with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.image_ragged_rows")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_image(img: Image.Image) -> str:
    return hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest()


def image_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- stub encode

STUB_STATE: dict[str, Any] = {"salts": 0, "calls": []}


def reset_stub() -> None:
    STUB_STATE["salts"] = 0
    STUB_STATE["calls"] = []


class FakeRequest:
    """Minimal PredictRequest stand-in: fields + images count + documents.

    model_copy(update={"fields": ...}) mirrors the pydantic call site the
    reference prepare uses (image_ragged_rows.py:208)."""

    def __init__(self, fields: dict, images_count: int = 1, documents: list | None = None):
        self.fields = fields
        self.images = [None] * images_count
        self.documents = documents or []

    def model_copy(self, update: dict) -> "FakeRequest":
        req = FakeRequest(dict(self.fields), len(self.images), list(self.documents))
        req.fields = update.get("fields", self.fields)
        return req


def fake_encode(request: FakeRequest, *, physical_row_view: bool = False,
                identifier_view: bool = False,
                image_views: Callable[[], tuple] | None = None,
                image_view_key: str | None = None, **kw: Any):
    """The deterministic stub both batteries replay (header contract).

    The ragged prepare passes image_views=lambda: (image, view) - TWO entries
    (the full source image + the possibly upscaled row crop)."""
    STUB_STATE["salts"] += 1
    views = image_views() if image_views is not None else None
    STUB_STATE["calls"].append({
        "fields": json.loads(json.dumps(request.fields)),
        "physical_row_view": physical_row_view,
        "identifier_view": identifier_view,
        "image_view_key": image_view_key,
        "views": None if views is None else [
            {"width": v.width, "height": v.height, "sha256": sha256_image(v)} for v in views
        ],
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


# ---------------------------------------------------------------- fixtures

def draw_table(width: int = 400, heights: list | None = None, gaps: list | None = None,
               top: int = 10, seps: tuple = (100, 200, 300),
               header_first_sep: int = 70, blobs: tuple = (30, 140, 240, 340),
               blob_h: int = 6) -> Image.Image:
    """The table-battery fixture (copied from gen_image_table_rows.py): a
    clean 5-band table image_table_rows.detect ACCEPTS - used to pin the
    ragged mutual-exclusion gate (image_ragged_rows.py:48-49)."""
    n = len(heights) if heights else 5
    heights = heights or [12] * n
    gaps = gaps if gaps is not None else [6] * (n - 1)
    total = top + sum(heights) + sum(gaps) + 10
    img = Image.new("RGB", (width, total), "white")
    px = img.load()
    y = top
    for i, band_h in enumerate(heights):
        for j, x in enumerate(seps):
            col = header_first_sep if (i == 0 and j == 0) else x
            if not (0 <= col < width):
                continue
            for dy in range(band_h):
                px[col, y + dy] = (0, 0, 0)
        for bx in blobs:
            for dy in range(3, min(3 + blob_h, band_h)):
                for dx in range(4):
                    if bx + dx < width:
                        px[bx + dx, y + dy] = (30, 30, 30)
        y += band_h + (gaps[i] if i < len(gaps) else 6)
    return img


def draw_ragged(width: int = 400, heights: list | None = None, gaps: list | None = None,
                top: int = 10, bottom_margin: int = 10, seps: tuple = (100, 200, 300),
                blobs: tuple = (30, 140, 240), blob_h: int = 6) -> Image.Image:
    """White canvas; per band: 1px full-height separator columns + short text
    blobs strictly left of the last separator (ink-past-separator gate).

    Geometry notes (every threshold probed against the reference):
    - 3 bands -> table detect needs >= 4 candidates -> mutual exclusion off;
      5 uniform-sep bands fail the table header-distance gate instead
      (|header_sep0 - middle0| = 0 < 2*height).
    - separators at x in (100, 200, 300): 1px runs (width 1 <= max(3, 0.18h)),
      left >= 3, right <= width-3, no ink in the +/- 3 guard columns.
    - blobs (30, 140, 240) x 4px x 6 rows: col sums 6 < 0.9*12 = 10.8, so blob
      columns are never separators; all blob ink ends at 243 < 300 + 3.
    - uniform 12px heights, 6px gaps -> tops 10/28/46, spacing 18 (the 1.2/
      1.3 variance gates stay clear by design)."""
    n = len(heights) if heights else 3
    heights = heights or [12] * n
    gaps = gaps if gaps is not None else [6] * (n - 1)
    total = top + sum(heights) + sum(gaps) + bottom_margin
    img = Image.new("RGB", (width, total), "white")
    px = img.load()
    y = top
    for i, band_h in enumerate(heights):
        for x in seps:
            if not (0 <= x < width):
                continue
            for dy in range(band_h):
                px[x, y + dy] = (0, 0, 0)
        for bx in blobs:
            for dy in range(3, min(3 + blob_h, band_h)):
                for dx in range(4):
                    if bx + dx < width:
                        px[bx + dx, y + dy] = (30, 30, 30)
        y += band_h + (gaps[i] if i < len(gaps) else 6)
    return img


def draw_ragged_split(width: int = 400) -> Image.Image:
    """Two candidate groups split by a separator-free short text band (4 rows
    < 10 -> never a candidate) -> band indices 0,1,2 then 4,5 -> the pairwise
    contiguity gate (image_ragged_rows.py:79-80) rejects."""
    img = Image.new("RGB", (width, 140), "white")
    px = img.load()

    def band(top: int) -> None:
        for x in (100, 200, 300):
            for dy in range(12):
                px[x, top + dy] = (0, 0, 0)
        for bx in (30, 140, 240):
            for dy in range(3, 9):
                for dx in range(4):
                    px[bx + dx, top + dy] = (30, 30, 30)

    for top in (10, 28, 46):
        band(top)
    for dy in range(4):  # text-only band, rows 64-67
        for dx in range(20):
            px[50 + dx, 64 + dy] = (0, 0, 0)
    for top in (76, 94):
        band(top)
    return img


PROPS3 = {"description": {"type": "text"}, "amount": {"type": "number"},
          "qty": {"type": "number"}}


def ragged_spec(instructions: str = "List every billed line item.",
                properties: dict | None = None, **kw: Any) -> dict:
    return {
        "type": "list",
        "nullable": False,
        "items": {"type": "object",
                  "properties": json.loads(json.dumps(properties or PROPS3))},
        "instructions": instructions,
        **kw,
    }


def make_record(fields: dict, annotations: dict, children: dict | None = None) -> dict:
    """The encoded record: fields (parents + child stubs), annotations,
    constraints and salts, plus the pre-existing keys prepare resets/pops
    (_ar_prefix/_ar_group_prefixes -> [], _ar_media_groups -> popped).
    _original_images is resolved by the caller and stripped from the golden."""
    record_fields = json.loads(json.dumps(fields))
    constraints = {name: {"c": name} for name in fields}
    for parent, child_list in (children or {}).items():
        for child in child_list:
            record_fields[child] = {"stub_child": child}
            constraints[child] = {"c": child}
    return {
        "fields": record_fields,
        "_meta": {"extraction_contract": {"fields": json.loads(json.dumps(annotations))}},
        "_ar_constraints": constraints,
        "_ar_task_salts": {"pre_existing": "old-salt"},
        "_ar_prefix": [1, 2],
        "_ar_group_prefixes": [{"g": 1}],
        "_ar_media_groups": [{"m": 1}],
    }


def prepare_input(name: str, fields: dict, annotations: dict, img: Image.Image | None,
                  images_count: int = 1, documents: list | None = None,
                  scale: int = 2, extra_tasks: list | None = None) -> dict:
    children = {p: annotations[p]["image_row_fields"]
                for p in annotations if annotations[p].get("image_row_fields")}
    record = make_record(fields, annotations, children)
    # the encoded tuple's initial tasks: parent + child tasks + one unrelated
    # survivor (pinned by the filter order)
    tasks = []
    for parent, child_list in children.items():
        tasks.append([parent, [7, 8], {"stub_payload": parent}])
        for child in child_list:
            tasks.append([child, [7, 8], {"stub_payload": child}])
    tasks.extend(extra_tasks or [])
    return {
        "name": name,
        "request_fields": json.loads(json.dumps(fields)),
        "record": record,
        "seed_tasks": tasks,
        "image_b64": None if img is None else image_b64(img),
        "image_count": images_count,
        "has_documents": bool(documents),
        "scale": scale,
    }


def run_prepare(itr: Any, case: dict) -> dict:
    img = None if case["image_b64"] is None else Image.open(io.BytesIO(
        base64.b64decode(case["image_b64"]))).convert("RGB")
    # prepare mutates the record in place: the golden input must be the
    # pre-prepare state, so work on a JSON round-trip copy and leave
    # case["record"] (the recorded input) untouched.
    record = json.loads(json.dumps(case["record"]))
    if img is not None:
        record["_original_images"] = [img]
    request = FakeRequest(case["request_fields"], case["image_count"],
                          ["doc"] if case["has_documents"] else None)
    reset_stub()
    encoded = itr.prepare(request, (record, None, case["seed_tasks"], None, None),
                          fake_encode, scale=case["scale"])
    out_record, _, out_tasks, _, _ = encoded
    out_record.pop("_original_images", None)  # PIL objects do not serialize
    return {
        "expected_record": out_record,
        "expected_tasks": out_tasks,
        "call_log": STUB_STATE["calls"],
    }


# ---------------------------------------------------------------- sections

def section_detect(itr: Any) -> list:
    out = []

    def case(name: str, img: Image.Image) -> None:
        plan = itr.detect(img)
        expected = None if plan is None else {
            "rows": [list(r) for r in plan.rows],
        }
        out.append({
            "name": name,
            "input_b64": image_b64(img),
            "input_sha256": sha256_image(img),
            "width": img.width,
            "height": img.height,
            "expected": expected,
        })

    case("happy_3_band", draw_ragged())
    case("happy_2_band", draw_ragged(heights=[12] * 2))
    case("happy_5_band", draw_ragged(heights=[12] * 5))
    # 4px separator block at x=100 in every band: run width 4 > max(3, 2.16)
    # -> rejected -> every band keeps 2 separators (uniform -> still a hit).
    wide = draw_ragged()
    wpx = wide.load()
    for i in range(3):
        y = 10 + i * 18
        for dy in range(12):
            for dx in range(4):
                wpx[100 + dx, y + dy] = (0, 0, 0)
    case("wide_separator_all_bands", wide)
    # 6px separator block in band 2 only -> that band keeps 2 separators while
    # the others keep 3 -> uniform-separator-count gate rejects.
    mixed = draw_ragged()
    mpx = mixed.load()
    for dy in range(12):
        for dx in range(6):
            mpx[198 + dx, 28 + dy] = (0, 0, 0)
    case("mixed_sep_counts", mixed)
    case("too_narrow", draw_ragged(width=99))
    case("too_short", draw_ragged().crop((0, 0, 400, 59)))
    case("uniform_white", Image.new("RGB", (400, 200), "white"))
    heavy = Image.new("RGB", (400, 200), "white")
    hpx = heavy.load()
    for y in range(200):
        for x in range(400):
            if (x // 4 + y // 4) % 2 == 0:  # ~50% coverage, well over 0.22
                hpx[x, y] = (10, 10, 10)
    case("heavy_ink", heavy)
    case("one_band", draw_ragged(heights=[12]))
    case("groups_split", draw_ragged_split())
    # height variance only: alternating band heights with inverse gaps keep
    # the top spacing uniform (12+12 = 24) while heights span 12/18
    # (max > 1.2*min).
    case("height_variance", draw_ragged(heights=[12, 18, 12], gaps=[12, 6]))
    # spacing variance only: uniform heights, gaps alternate 6/18 -> top diffs
    # alternate 18/30 (max > 1.3*min).
    case("spacing_variance", draw_ragged(gaps=[6, 18]))
    # ink past the last separator + 3: a blob column at 340-343 > 300+3.
    past = draw_ragged()
    ppx = past.load()
    for i in range(3):
        y = 10 + i * 18
        for dy in range(3, 9):
            for dx in range(4):
                ppx[340 + dx, y + dy] = (30, 30, 30)
    case("ink_past_last_sep", past)
    # adjacency rejection: a blob touching columns[101:103] in band 0 kills
    # its x=100 separator run -> band 0 keeps 2 separators vs 3 (mixed).
    adjacent = draw_ragged(blobs=())
    apx = adjacent.load()
    for i in range(3):
        y = 10 + i * 18
        for bx in (30, 140, 240):
            for dy in range(3, 9):
                for dx in range(4):
                    apx[bx + dx, y + dy] = (30, 30, 30)
    for dy in range(3, 9):
        for dx in range(4):
            apx[101 + dx, 10 + dy] = (0, 0, 0)
    case("separator_adjacency", adjacent)
    # bands too short: 9-row bands are skipped -> zero candidates.
    case("short_bands", draw_ragged(heights=[9] * 3))
    # mutual exclusion: the clean table fixture hits image_table_rows.detect
    # -> ragged detect returns None (image_ragged_rows.py:48-49).
    case("table_image_excluded", draw_table())
    return out


def section_views(itr: Any) -> list:
    out = []
    for name, img in (
        ("happy", draw_ragged()),
        # top clamp: band 0 top 2 -> max(0, 2-3) = 0
        ("top_clamp", draw_ragged(top=2)),
        # bottom clamp: bottom_margin 2 -> last band bottom 58 + 3 > height 60
        ("bottom_clamp", draw_ragged(bottom_margin=2)),
    ):
        plan = itr.detect(img)
        views = plan.views(img)
        out.append({
            "name": name,
            "input_b64": image_b64(img),
            "input_sha256": sha256_image(img),
            "rows": [list(r) for r in plan.rows],
            "expected": [
                {"width": v.width, "height": v.height, "sha256": sha256_image(v)}
                for v in views
            ],
        })
    return out


def section_eligible(itr: Any) -> list:
    out = []

    def case(name: str, spec: dict) -> None:
        out.append({"name": name, "spec": spec, "expected": itr._eligible(spec)})

    case("basic", ragged_spec())
    case("billed_product", ragged_spec("List every billed product."))
    case("billed_services", ragged_spec("List every billed services."))
    case("billed_items_plural", ragged_spec("List every billed items."))
    case("billed_goods", ragged_spec("List every billed goods."))
    case("line_item_hyphen", ragged_spec("List every line-item."))
    case("line_item_underscore", ragged_spec("List every line_item."))
    case("line_items_plural", ragged_spec("List every line items."))
    case("ci_upper", ragged_spec("LIST EVERY BILLED LINE ITEM."))
    case("newline_billed", ragged_spec("List every\nbilled line item."))
    # financial / no billed hit
    case("financial_no_billed", ragged_spec("List tax and fee rows."))
    case("financial_in_scope", ragged_spec("List every billed line item. Tax rows included."))
    case("no_billed_hit", ragged_spec("List everything."))
    case("billed_no_space", ragged_spec("List every billedproducts."))
    case("billed_after_exclude", ragged_spec("Exclude rows. List every billed line item."))
    # Exclude-tail rules
    case("exclude_clean", ragged_spec("List every billed line item. Exclude rows without description."))
    case("exclude_later_financial", ragged_spec("List every billed line item. Exclude rows. Keep tax rows."))
    case("exclude_financial_include", ragged_spec("List every billed line item. Exclude tax rows but keep them."))
    case("exclude_financial_none_word", ragged_spec("List every billed line item. Exclude fee rows, none kept."))
    case("negation_tail", ragged_spec("List every billed line item. These are not Exclude tax rows."))
    case("never_exclude", ragged_spec("List every billed line item. Never Exclude rows."))
    case("dont_exclude", ragged_spec("List every billed line item. don't Exclude rows."))
    # structural gates
    case("two_props", ragged_spec(properties={"a": {"type": "text"}, "b": {"type": "number"}}))
    case("knowledge", ragged_spec(knowledge=True))
    case("wrong_type", ragged_spec(type="object"))
    case("child_knowledge", ragged_spec(properties={
        "a": {"type": "text"}, "b": {"type": "number", "knowledge": True},
        "c": {"type": "number"}}))
    case("child_boolean", ragged_spec(properties={
        "a": {"type": "text"}, "b": {"type": "boolean"}, "c": {"type": "number"}}))
    case("child_missing_type", ragged_spec(properties={
        "a": {"type": "text"}, "b": {}, "c": {"type": "number"}}))
    case("wrapped", ragged_spec("List every billed line item. Join wrapped descriptions."))
    case("wrapped_negative", ragged_spec("List every billed line item. Do not join wrapped descriptions."))
    return out


def section_row_fields(itr: Any) -> list:
    out = []

    def case(name: str, spec: dict) -> None:
        out.append({"name": name, "spec": spec, "expected": itr.row_fields(spec)})

    case("basic", ragged_spec())
    case("wrapped", ragged_spec("List every billed line item. Join wrapped descriptions."))
    case("wrapped_negative", ragged_spec("List every billed line item. Do not join wrapped descriptions."))
    case("multi_props", ragged_spec(properties={
        "description": {"type": "text"}, "amount": {"type": "number"},
        "qty": {"type": "number"}, "unit": {"type": "text"},
        "note": {"type": "text"}}))
    return out


def section_assemble(itr: Any) -> list:
    out = []

    def case(name: str, record: dict, predictions: dict) -> None:
        out.append({"name": name, "record": record, "predictions": predictions,
                    "expected": itr.assemble(record, predictions)})

    def rec(pairs, max_items=32, fields=None):
        annotations = {"items": {"ragged_row_fields": pairs, "ragged_row_max_items": max_items}}
        return make_record(fields or {"items": ragged_spec()}, annotations)

    both = [["g1", "c1"], ["g2", "c2"]]

    def preds(g1_val=True, g2_val=True, g1_pe=0.25, g2_pe=0.5,
              g1_lp=-1.5, g2_lp=-0.75, c1_lp=-0.5, c2_lp=-0.25,
              g1_complete=True, g2_complete=True, c1_complete=True, c2_complete=True,
              g1_valid=True, g2_valid=True, c1_valid=True, c2_valid=True,
              c1_value=None, c2_value=None):
        return {
            "g1": {"value": g1_val, "valid": g1_valid, "complete": g1_complete,
                   "p_excluded": g1_pe, "log_probability": g1_lp},
            "c1": {"value": c1_value if c1_value is not None else {"description": "Widget", "amount": 1.5},
                   "valid": c1_valid, "complete": c1_complete, "log_probability": c1_lp},
            "g2": {"value": g2_val, "valid": g2_valid, "complete": g2_complete,
                   "p_excluded": g2_pe, "log_probability": g2_lp},
            "c2": {"value": c2_value if c2_value is not None else {"description": "Gadget", "amount": 2.5},
                   "valid": c2_valid, "complete": c2_complete, "log_probability": c2_lp},
        }

    case("happy_float", rec(both), preds())
    # gate value False -> pair unselected; p_null still spans ALL rows.
    case("gate_false", rec(both), preds(g2_val=False))
    # gate value 1 (int) -> `is True` identity fails AND type(1) is not bool
    # -> unselected + valid False.
    case("gate_value_int", rec(both), preds(g1_val=1))
    # incomplete copy -> complete False -> valid False -> read_incomplete.
    case("incomplete", rec(both), preds(c1_complete=False))
    # invalid copy -> valid False.
    case("invalid", rec(both), preds(c1_valid=False))
    # missing complete key -> default False -> complete False.
    case("missing_complete", rec(both),
         {**preds(), "g1": {k: v for k, v in preds()["g1"].items() if k != "complete"}})
    # int p_excluded/log_probability -> int-typed probability/p_null.
    case("int_scores", rec(both), preds(
        g1_pe=1, g2_pe=0, g1_lp=-2, g2_lp=0, c1_lp=0, c2_lp=-1))
    # positive gate log_probability -> unscored -> confidence 0.0, no
    # log_probability key, failure_reason unscored.
    case("unscored", rec(both), preds(g1_lp=3.0))
    # p_excluded out of [0, 1] -> exclusion_scored False -> p_null 0.0 +
    # unavailable method + p_nulls all 0.0.
    case("p_excluded_range", rec(both), preds(g1_pe=1.5))
    # selected count > max_items -> exceed_max_items failure.
    case("exceed_max_items", rec(both, max_items=1), preds())
    # annotation without ragged_row_fields / empty list -> skipped.
    case("skip_annotations",
         make_record({"items": ragged_spec()},
                     {"items": {}, "other": {"ragged_row_fields": []}}),
         preds())
    # multiple annotated fields, insertion order preserved.
    case("multi_field",
         make_record({"items": ragged_spec(), "fees": ragged_spec()},
                     {"items": {"ragged_row_fields": both, "ragged_row_max_items": 32},
                      "fees": {"ragged_row_fields": [["g1", "c1"]], "ragged_row_max_items": 32}}),
         preds())
    # non-bool truthy complete/valid (1 / "yes") -> all() truthiness.
    case("truthy_flags", rec(both), preds(g1_complete=1, c1_valid="yes"))
    return out


def section_prepare(itr: Any) -> list:
    out = []
    img = draw_ragged()
    queries = ["item_1", "item_2", "item_3"]  # 3 bands -> 3 views

    def case(name: str, case_input: dict) -> None:
        entry = dict(case_input)
        entry.update(run_prepare(itr, case_input))
        out.append(entry)

    # passthrough: no parents (annotation without image_row_fields)
    case("no_parents", prepare_input(
        "no_parents", {"items": ragged_spec()}, {"items": {}}, img))
    # passthrough: the field is not eligible (financial scope)
    case("ineligible_financial", prepare_input(
        "ineligible_financial", {"items": ragged_spec("List tax and fee rows.")},
        {"items": {"image_row_fields": queries}}, img))
    # passthrough: the field fails the Exclude-tail negation gate
    case("negation_tail_exclusion", prepare_input(
        "negation_tail_exclusion",
        {"items": ragged_spec("List every billed line item. These are not Exclude tax rows.")},
        {"items": {"image_row_fields": queries}}, img))
    # passthrough: two images
    case("two_images", prepare_input(
        "two_images", {"items": ragged_spec()},
        {"items": {"image_row_fields": queries}}, img, images_count=2))
    # passthrough: documents present
    case("documents", prepare_input(
        "documents", {"items": ragged_spec()},
        {"items": {"image_row_fields": queries}}, img, documents=["x"]))
    # passthrough: detect None (uniform white image)
    case("detect_none", prepare_input(
        "detect_none", {"items": ragged_spec()},
        {"items": {"image_row_fields": queries}},
        Image.new("RGB", (400, 200), "white")))
    # happy: 3 views replace 3 children (+ unrelated survivor task)
    case("happy", prepare_input(
        "happy", {"items": ragged_spec()},
        {"items": {"image_row_fields": queries}}, img,
        extra_tasks=[["unrelated", [7, 8], {"stub_payload": "unrelated"}]]))
    # max_items skip: views (3) > max_items (2) -> field untouched
    fields_lim = {"items": ragged_spec()}
    fields_lim["items"]["max_items"] = 2
    case("max_items_skip", prepare_input("max_items_skip", fields_lim,
                                         {"items": {"image_row_fields": queries}}, img,
                                         extra_tasks=[["unrelated", [7, 8], {"stub_payload": "unrelated"}]]))
    # partial views: previous has 5 children, views 3 -> retained pops 2
    case("partial_views", prepare_input(
        "partial_views", {"items": ragged_spec()},
        {"items": {"image_row_fields": queries + ["item_4", "item_5"]}}, img))
    # multi-parent: two eligible fields, distinct children
    case("multi_parent", prepare_input(
        "multi_parent",
        {"items": ragged_spec(), "fees": ragged_spec("List every billed services.")},
        {"items": {"image_row_fields": queries},
         "fees": {"image_row_fields": ["fee_1", "fee_2", "fee_3"]}},
        img))
    # multi-parent sharing child names: the second parent's gate digests
    # collide -> "_" suffix loop (image_ragged_rows.py:207).
    case("multi_parent_shared", prepare_input(
        "multi_parent_shared",
        {"items": ragged_spec(), "fees": ragged_spec("List every billed services.")},
        {"items": {"image_row_fields": queries},
         "fees": {"image_row_fields": queries}},
        img))
    # _image_row_inventory pop on the parent field
    fields_inv = {"items": ragged_spec()}
    fields_inv["items"]["_image_row_inventory"] = True
    case("inventory_pop", prepare_input("inventory_pop", fields_inv,
                                        {"items": {"image_row_fields": queries}}, img))
    # scale 3 (view keys + resize factor change; resize sha256 pins the path)
    case("scale_3", prepare_input("scale_3", {"items": ragged_spec()},
                                  {"items": {"image_row_fields": queries}}, img, scale=3))
    return out


# ---------------------------------------------------------------- fuzz

def section_fuzz_runs() -> list:
    rng = random.Random(FUZZ_SEED)
    out = []
    for i in range(120):
        n = rng.randrange(0, 40)
        values = [rng.randrange(2) for _ in range(n)]
        out.append({"input": values, "index": i})
    return out


INSTR_FRAGMENTS = [
    "List every billed line item.",
    "List every line item.",
    "List every billed product.",
    "List every billed services.",
    "List every billed items.",
    "List every billed goods.",
    "List every line-items.",
    "List every line_item.",
    "List every lineitems.",
    "List tax and fee rows.",
    "List payments.",
    "List surcharges.",
    "List everything.",
    "Describe the document.",
    "List every billed line item. Exclude rows.",
    "List every billed line item. Exclude tax rows.",
    "List every billed line item. Exclude tax rows but keep them.",
    "List every billed line item. Exclude rows. Keep tax rows.",
    "List every billed line item. These are not Exclude tax rows.",
    "List every billed line item. never Exclude rows.",
    "List every billed line item. don't Exclude rows.",
    "List every billed line item. Include all rows.",
    "List every billed line item. Keep tax rows.",
    "Join wrapped descriptions.",
    "List every billed line item. Join wrapped descriptions.",
]


def section_fuzz_eligible(itr: Any) -> list:
    rng = random.Random(FUZZ_SEED + 2)
    out = []
    for i in range(120):
        instructions = rng.choice(INSTR_FRAGMENTS)
        n_props = rng.randrange(1, 5)
        props: dict[str, Any] = {}
        for j in range(n_props):
            child: dict[str, Any] = {"type": rng.choice(["text", "number", "boolean", "object"])}
            if rng.random() < 0.2:
                child["knowledge"] = rng.choice([True, False, "k"])
            props[f"p{j}"] = child
        spec: dict[str, Any] = {
            "type": rng.choice(["list", "list", "list", "object"]),
            "items": {"type": rng.choice(["object", "object", "array"]),
                      "properties": props},
            "instructions": instructions,
        }
        if rng.random() < 0.15:
            spec["knowledge"] = rng.choice([True, False, "k", 0])
        out.append({"index": i, "spec": spec, "expected": itr._eligible(spec)})
    return out


def section_fuzz_assemble(itr: Any) -> list:
    rng = random.Random(FUZZ_SEED + 3)
    out = []
    for i in range(80):
        n_pairs = rng.randrange(1, 4)
        pairs: list = []
        predictions: dict[str, Any] = {}
        for j in range(n_pairs):
            gate, copy = f"g{j}", f"c{j}"
            pairs.append([gate, copy])
            grow: dict[str, Any] = {}
            if rng.random() < 0.85:
                grow["value"] = rng.choice([True, False, 1, 0, None, "yes"])
            if rng.random() < 0.8:
                grow["valid"] = rng.choice([True, False, 1, 0, "yes", ""])
            if rng.random() < 0.8:
                grow["complete"] = rng.choice([True, False])
            grow["p_excluded"] = rng.choice([0.5, 0.25, 1, 0, 0.125, 1.5, -0.2])
            if rng.random() < 0.75:
                grow["log_probability"] = rng.choice(
                    [-1, -2, 0, -round(rng.random() * 4, 3), round(rng.random() * 2, 3)])
            predictions[gate] = grow
            crow: dict[str, Any] = {}
            # the reference indexes copy["value"] for selected copies: the
            # fuzz always sets it (the contract layer guarantees it).
            crow["value"] = None if rng.random() < 0.3 else {"k": rng.randrange(3)}
            if rng.random() < 0.8:
                crow["valid"] = rng.choice([True, False, 1, 0, "yes", ""])
            if rng.random() < 0.8:
                crow["complete"] = rng.choice([True, False])
            if rng.random() < 0.75:
                crow["log_probability"] = rng.choice(
                    [-1, -2, 0, -round(rng.random() * 4, 3), round(rng.random() * 2, 3)])
            predictions[copy] = crow
        record = {
            "fields": {},
            "_meta": {"extraction_contract": {"fields": {"items": {
                "ragged_row_fields": pairs,
                "ragged_row_max_items": rng.choice([32, 1, 2]),
            }}}},
        }
        out.append({"index": i, "record": record, "predictions": predictions,
                    "expected": itr.assemble(record, predictions)})
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--out", default=GOLDENS / "image-ragged-rows.json", type=Path)
    args = parser.parse_args()

    ref_dir = args.ref.resolve()
    irr = load_ref(ref_dir)

    meta = {
        "generator": "gen_image_ragged_rows.py",
        "seed": FUZZ_SEED,
        "reference": {
            "image_ragged_rows.py": sha256_file(ref_dir / "image_ragged_rows.py"),
            "image_table_rows.py": sha256_file(ref_dir / "image_table_rows.py"),
            "table_rows.py": sha256_file(ref_dir / "table_rows.py"),
            "schema.py": sha256_file(ref_dir / "schema.py"),
            "__init__.py": sha256_file(ref_dir / "__init__.py"),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
    }

    goldens: dict[str, Any] = {"meta": meta}
    goldens["detect"] = section_detect(irr)
    goldens["views"] = section_views(irr)
    goldens["eligible"] = section_eligible(irr)
    goldens["row_fields"] = section_row_fields(irr)
    goldens["prepare"] = section_prepare(irr)
    goldens["assemble"] = section_assemble(irr)

    goldens["fuzz_runs"] = [
        {"input": c["input"], "expected": [list(r) for r in irr.image_table_rows._runs(c["input"])]}
        for c in section_fuzz_runs()
    ]
    goldens["fuzz_eligible"] = section_fuzz_eligible(irr)
    goldens["fuzz_assemble"] = section_fuzz_assemble(irr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(goldens, indent=1) + "\n")
    counts = {k: (len(v) if isinstance(v, list) else "-") for k, v in goldens.items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
