#!/usr/bin/env python3
"""D7 ph2 S11f Cluster B goldens for the paladin image_table_rows port.

The reference module (clairic_runtime/image_table_rows.py) is the golden
oracle: this generator imports it (numpy 2.2.6 / PIL 12.3.0 on local
python3.10 - the modules' runtime imports are schema-only; api/backend sit
behind TYPE_CHECKING) and records outputs for a fixed battery.
tests/test-image-table-rows.cpp replays the same battery in C++ against
tools/server/server-image-table-rows.{h,cpp} and deep-compares type-strictly
(int-vs-float distinctions are part of the contract).

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_table_rows.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/image-table-rows.json]

Battery sections:
  - runs: _runs on 0/1 vectors (the shared band primitive);
  - detect: the row-table geometry matrix (dimension gates, ink-fraction
    gate, candidate/group/uniformity gates, height/spacing/deviation/
    header-distance gates, separator rejection rules);
  - views: the per-row canvas compositing (dims + sha256 of raw RGB);
  - assemble: the answer builder (selection/complete/valid/p_null int-float/
    log_probability matrices);
  - prepare: the encode-time orchestration replayed with the deterministic
    stub encode documented in server-image-table-rows.h (passthrough gates,
    max_items skip, partial-view retained pops, multi-parent, call log);
  - fuzz_runs / fuzz_assemble: seeded differential fuzz.

Image fixtures are synthetic PNGs recorded as base64 in the golden; the C++
battery decodes them through the library's own stb PNG path (lossless) and
compares sha256 of the raw RGB bytes.

Known port approximations (documented in the module header, not gated):
- image.mode != "RGB" gate: rgb_bitmap is RGB by construction;
- numpy bignum/exact-rational domain beyond int64 (p_null/log_probability
  products and sums);
- non-finite log_probability values cannot travel through JSON goldens
  (the isfinite gate branch stays unpinned);
- prepare's image resolution (record["_original_images"][0] vs
  request.images[0].to_pil()) is the caller's job in the port; the goldens
  strip _original_images from the recorded record (PIL objects do not
  serialize) and pass the decoded image beside it.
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
FUZZ_SEED = 20261216

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.image_table_rows with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.image_table_rows")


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

    model_copy(update={"fields": ...}) mirrors the pydantic call sites the
    reference prepare uses (image_table_rows.py:160)."""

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
    """The deterministic stub both batteries replay (header contract)."""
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
    """White canvas; per band: 1px full-height separator columns + short text
    blobs. Band tops accumulate heights + gaps (independent height/spacing
    variance fixtures). The header band's first separator sits at
    header_first_sep so |header_sep0 - middle0| clears 2*height by design."""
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


def draw_table_with_extra_band(width: int = 400) -> Image.Image:
    """Two candidate groups split by a separator-free ink band (groups != 1).

    Standalone tall canvas: group 1 = 4 bands (tops 10/28/46/64), a
    text-only 4-row band at rows 80-83 (no separators, height < 10 -> never
    a candidate, breaks index contiguity), group 2 = 4 bands from row 88."""
    img = Image.new("RGB", (width, 170), "white")
    px = img.load()

    def band(top: int, header: bool) -> None:
        for j, x in enumerate((100, 200, 300)):
            col = 70 if (header and j == 0) else x
            for dy in range(12):
                px[col, top + dy] = (0, 0, 0)
        for bx in (30, 140, 240, 340):
            for dy in range(3, 9):
                for dx in range(4):
                    px[bx + dx, top + dy] = (30, 30, 30)

    for i, top in enumerate((10, 28, 46, 64)):
        band(top, header=(i == 0))
    for dy in range(4):
        for dx in range(20):
            px[50 + dx, 80 + dy] = (0, 0, 0)
    for i, top in enumerate((88, 106, 124, 142)):
        band(top, header=(i == 0))
    return img


def row_spec(properties: dict, instructions: str = "List every billed line item.") -> dict:
    return {
        "type": "list",
        "nullable": False,
        "items": {"type": "object", "properties": json.loads(json.dumps(properties))},
        "instructions": instructions,
    }


PROPS = {"description": {"type": "text"}, "amount": {"type": "number", "decimals": 2}}


def make_record(fields: dict, annotations: dict, children: dict | None = None) -> dict:
    """The encoded record: fields (parents + child stubs), annotations,
    constraints and salts. _original_images is resolved by the caller and
    stripped from the golden (documented above)."""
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
    case = {
        "name": name,
        "request_fields": json.loads(json.dumps(fields)),
        "record": record,
        "seed_tasks": tasks,
        "image_b64": None if img is None else image_b64(img),
        "image_count": images_count,
        "has_documents": bool(documents),
        "scale": scale,
    }
    return case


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

def section_runs(itr: Any) -> list:
    cases = [
        [],
        [0],
        [1],
        [0, 0, 1, 1, 0, 1, 1, 1, 1, 0],
        [1, 1, 1],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1, 1],
    ]
    out = []
    for values in cases:
        runs = itr._runs(values)
        out.append({"input": values, "expected": [list(r) for r in runs]})
    return out


def section_detect(itr: Any) -> list:
    out = []

    def case(name: str, img: Image.Image) -> None:
        table = itr.detect(img)
        expected = None if table is None else {
            "header": list(table.header),
            "rows": [list(r) for r in table.rows],
        }
        out.append({
            "name": name,
            "input_b64": image_b64(img),
            "input_sha256": sha256_image(img),
            "width": img.width,
            "height": img.height,
            "expected": expected,
        })

    case("happy_5_band", draw_table())
    case("happy_2_sep", draw_table(seps=(100, 200)))
    case("happy_4_sep", draw_table(seps=(60, 120, 200, 280, 340), header_first_sep=30, blobs=(90, 150, 240, 340)))
    case("too_narrow", draw_table(width=99))
    case("too_short", draw_table(heights=[12] * 4).crop((0, 0, 400, 59)))
    case("uniform_white", Image.new("RGB", (400, 200), "white"))
    heavy = Image.new("RGB", (400, 200), "white")
    hpx = heavy.load()
    for y in range(200):
        for x in range(400):
            if (x // 4 + y // 4) % 2 == 0:  # ~50% coverage, well over 0.22
                hpx[x, y] = (10, 10, 10)
    case("heavy_ink", heavy)
    case("three_bands", draw_table(heights=[12] * 3))
    case("header_sep_too_close", draw_table(header_first_sep=80))  # |80.5-100.5| = 20 < 24
    case("groups_split", draw_table_with_extra_band())
    # non-uniform separator counts: band 2's x=200 separator widens into a
    # 6px block -> its run is rejected -> that band keeps 2 separators.
    mixed = draw_table()
    mpx = mixed.load()
    y = 28  # second band top
    for dy in range(12):
        for dx in range(6):
            mpx[198 + dx, y + dy] = (0, 0, 0)
    case("mixed_sep_counts", mixed)
    # height variance only: alternating band heights with inverse gaps keep
    # the top spacing uniform (18+6 = 24 = ... tops diff 24) while heights
    # span 12/18 (max > 1.2*min).
    case("height_variance", draw_table(heights=[12, 18, 12, 18, 12],
                                       gaps=[12, 6, 12, 6]))
    # spacing variance only: uniform heights, gaps alternate 6/12 -> top
    # diffs alternate 18/24 (max > 1.3*min).
    case("spacing_variance", draw_table(gaps=[6, 12, 6, 12]))
    # deviation: one body band's separators shifted +30 (deviation > 1.2*12)
    deviated = draw_table()
    dpx = deviated.load()
    y3 = 46  # third band top
    for x in (100, 200, 300):
        for dy in range(12):
            dpx[x, y3 + dy] = (255, 255, 255)  # erase
    for x in (130, 230, 330):  # redraw shifted +30
        for dy in range(12):
            dpx[x, y3 + dy] = (0, 0, 0)
    case("position_deviation", deviated)
    # adjacency rejection: a blob 1px right of every separator kills the runs
    adjacent = draw_table(heights=[12] * 5, blobs=())
    apx = adjacent.load()
    for i in range(5):
        y = 10 + i * 18
        seps = (70, 200, 300) if i == 0 else (100, 200, 300)
        for x in seps:
            for dy in range(3, 9):
                for dx in range(4):
                    apx[x + 1 + dx, y + dy] = (0, 0, 0)  # touches columns[x+1..x+4]
    case("separator_adjacency", adjacent)
    # band too short: 9-row bands are skipped -> only ... all bands short ->
    # zero candidates; and a mixed image where the short band splits groups.
    case("short_bands", draw_table(heights=[9] * 5))
    return out


def section_views(itr: Any) -> list:
    img = draw_table()
    table = itr.detect(img)
    views = table.views(img)
    return [{
        "input_b64": image_b64(img),
        "header": list(table.header),
        "rows": [list(r) for r in table.rows],
        "expected": [
            {"width": v.width, "height": v.height, "sha256": sha256_image(v)} for v in views
        ],
    }]


def section_assemble(itr: Any) -> list:
    out = []

    def case(name: str, record: dict, predictions: dict) -> None:
        result = itr.assemble(record, predictions)
        out.append({"name": name, "record": record, "predictions": predictions,
                    "expected": result})

    queries = ["item_1", "item_2"]
    base_annotations = {"items": {"geometric_row_fields": queries}}

    # happy: both rows valid+complete, float logprobs, float p_nulls
    predictions = {
        "item_1": {"value": {"description": "Widget", "amount": 1.5}, "valid": True,
                   "complete": True, "confidence": 0.9, "p_null": 0.25,
                   "log_probability": -1.5},
        "item_2": {"value": {"description": "Gadget", "amount": 2.5}, "valid": True,
                   "complete": True, "confidence": 0.8, "p_null": 0.5,
                   "log_probability": -0.5},
    }
    case("happy_float", make_record({"items": row_spec(PROPS)}, base_annotations), predictions)

    # null row: item_2 value None -> excluded from selected, kept in rows
    predictions_null = json.loads(json.dumps(predictions))
    predictions_null["item_2"]["value"] = None
    case("null_row", make_record({"items": row_spec(PROPS)}, base_annotations), predictions_null)

    # incomplete row -> complete False, valid False, no log_probability update
    predictions_incomplete = json.loads(json.dumps(predictions))
    predictions_incomplete["item_1"]["complete"] = False
    case("incomplete", make_record({"items": row_spec(PROPS)}, base_annotations), predictions_incomplete)

    # invalid row -> valid False
    predictions_invalid = json.loads(json.dumps(predictions))
    predictions_invalid["item_2"]["valid"] = False
    case("invalid", make_record({"items": row_spec(PROPS)}, base_annotations), predictions_invalid)

    # missing log_probability key -> no update branch
    predictions_nolp = json.loads(json.dumps(predictions))
    del predictions_nolp["item_1"]["log_probability"]
    case("missing_logprob", make_record({"items": row_spec(PROPS)}, base_annotations), predictions_nolp)

    # int p_nulls + int logprobs -> int-typed outputs
    predictions_int = {
        "item_1": {"value": {"description": "A", "amount": 1}, "valid": True,
                   "complete": True, "confidence": 0.5, "p_null": 1,
                   "log_probability": -2},
        "item_2": {"value": None, "valid": True, "complete": True, "confidence": 0.5,
                   "p_null": 0, "log_probability": 0},
    }
    case("int_scores", make_record({"items": row_spec(PROPS)}, base_annotations), predictions_int)

    # positive log_probability -> min(0.0, p) clamp on confidence
    predictions_pos = json.loads(json.dumps(predictions))
    predictions_pos["item_1"]["log_probability"] = 3.0
    predictions_pos["item_2"]["log_probability"] = 1.0
    case("positive_logprob", make_record({"items": row_spec(PROPS)}, base_annotations), predictions_pos)

    # annotation without geometric_row_fields -> skipped; empty list -> skipped
    record_skip = make_record({"items": row_spec(PROPS)},
                              {"items": {}, "other": {"geometric_row_fields": []}})
    case("skip_annotations", record_skip, predictions)

    # non-bool truthy complete/valid (1 / "yes") -> all() truthiness
    predictions_truthy = json.loads(json.dumps(predictions))
    predictions_truthy["item_1"]["complete"] = 1
    predictions_truthy["item_2"]["valid"] = "yes"
    case("truthy_flags", make_record({"items": row_spec(PROPS)}, base_annotations), predictions_truthy)

    # multiple annotated fields, insertion order preserved
    record_multi = make_record(
        {"items": row_spec(PROPS), "fees": row_spec(PROPS, "List tax and fee rows.")},
        {"items": {"geometric_row_fields": queries},
         "fees": {"geometric_row_fields": queries}},
    )
    case("multi_field", record_multi, predictions)
    return out


def section_prepare(itr: Any) -> list:
    out = []
    img = draw_table()
    queries = ["item_1", "item_2", "item_3", "item_4"]  # 4 body rows -> 4 views

    def case(name: str, case_input: dict) -> None:
        entry = dict(case_input)
        entry.update(run_prepare(itr, case_input))
        out.append(entry)

    # passthrough: no parents (annotation without image_row_fields)
    case("no_parents", prepare_input(
        "no_parents", {"items": row_spec(PROPS)}, {"items": {}}, img))
    # passthrough: two images
    case("two_images", prepare_input(
        "two_images", {"items": row_spec(PROPS)},
        {"items": {"image_row_fields": queries}}, img, images_count=2))
    # passthrough: documents present
    case("documents", prepare_input(
        "documents", {"items": row_spec(PROPS)},
        {"items": {"image_row_fields": queries}}, img, documents=["x"]))
    # passthrough: detect None (uniform white image)
    case("detect_none", prepare_input(
        "detect_none", {"items": row_spec(PROPS)},
        {"items": {"image_row_fields": queries}},
        Image.new("RGB", (400, 200), "white")))
    # happy: 4 views replace 4 children (+ unrelated survivor task)
    case("happy", prepare_input(
        "happy", {"items": row_spec(PROPS)},
        {"items": {"image_row_fields": queries}}, img,
        extra_tasks=[["unrelated", [7, 8], {"stub_payload": "unrelated"}]]))
    # max_items skip: views (4) > max_items (2) -> field untouched
    fields_lim = {"items": row_spec(PROPS)}
    fields_lim["items"]["max_items"] = 2
    case("max_items_skip", prepare_input("max_items_skip", fields_lim,
                                         {"items": {"image_row_fields": queries}}, img,
                                         extra_tasks=[["unrelated", [7, 8], {"stub_payload": "unrelated"}]]))
    # partial views: previous has 6 children, views 4 -> retained pops 2
    case("partial_views", prepare_input(
        "partial_views", {"items": row_spec(PROPS)},
        {"items": {"image_row_fields": queries + ["item_5", "item_6"]}}, img))
    # multi-parent: two annotated fields, distinct children
    case("multi_parent", prepare_input(
        "multi_parent",
        {"items": row_spec(PROPS), "fees": row_spec(PROPS, "List tax and fee rows.")},
        {"items": {"image_row_fields": queries},
         "fees": {"image_row_fields": ["fee_1", "fee_2", "fee_3", "fee_4"]}},
        img))
    # _image_row_inventory pop on the parent field
    fields_inv = {"items": row_spec(PROPS)}
    fields_inv["items"]["_image_row_inventory"] = True
    case("inventory_pop", prepare_input("inventory_pop", fields_inv,
                                        {"items": {"image_row_fields": queries}}, img))
    # scale 3 (view keys + resize factor change; resize sha256 pins the path)
    case("scale_3", prepare_input("scale_3", {"items": row_spec(PROPS)},
                                  {"items": {"image_row_fields": queries}}, img, scale=3))
    return out


def section_fuzz_runs() -> list:
    rng = random.Random(FUZZ_SEED)
    out = []
    for i in range(120):
        n = rng.randrange(0, 40)
        values = [rng.randrange(2) for _ in range(n)]
        out.append({"input": values, "index": i})
    return out


def section_fuzz_assemble(itr: Any) -> list:
    rng = random.Random(FUZZ_SEED + 1)
    out = []
    queries = ["q1", "q2", "q3"]
    for i in range(80):
        predictions = {}
        for q in queries:
            row: dict = {}
            if rng.random() < 0.8:
                row["value"] = None if rng.random() < 0.3 else {"k": rng.randrange(3)}
            if rng.random() < 0.8:
                row["valid"] = rng.choice([True, False, 1, 0, "yes", ""])
            if rng.random() < 0.8:
                row["complete"] = rng.choice([True, False])
            if rng.random() < 0.7:
                row["confidence"] = round(rng.random(), 3)
            row["p_null"] = rng.choice([0.5, 0.25, 1, 0, 0.125])
            if rng.random() < 0.7:
                row["log_probability"] = -round(rng.random() * 4, 3)
            predictions[q] = row
        record = make_record({"items": row_spec(PROPS)},
                             {"items": {"geometric_row_fields": queries}})
        out.append({"index": i, "record": record, "predictions": predictions})
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--out", default=GOLDENS / "image-table-rows.json", type=Path)
    args = parser.parse_args()

    ref_dir = args.ref.resolve()
    itr = load_ref(ref_dir)

    meta = {
        "generator": "gen_image_table_rows.py",
        "seed": FUZZ_SEED,
        "reference": {
            "image_table_rows.py": sha256_file(ref_dir / "image_table_rows.py"),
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
    goldens["runs"] = section_runs(itr)
    goldens["detect"] = section_detect(itr)
    goldens["views"] = section_views(itr)
    goldens["assemble"] = section_assemble(itr)
    goldens["prepare"] = section_prepare(itr)

    # fuzz: reference outputs recorded per case; the C++ battery replays.
    goldens["fuzz_runs"] = [
        {"input": c["input"], "expected": [list(r) for r in itr._runs(c["input"])]}
        for c in section_fuzz_runs()
    ]
    goldens["fuzz_assemble"] = [
        {"index": c["index"], "record": c["record"], "predictions": c["predictions"],
         "expected": itr.assemble(c["record"], c["predictions"])}
        for c in section_fuzz_assemble(itr)
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(goldens, indent=1) + "\n")
    counts = {k: (len(v) if isinstance(v, list) else "-") for k, v in goldens.items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
