#!/usr/bin/env python3
"""D7 ph2 S11f Cluster B segment 3 goldens for the paladin image_financial_lines
port.

The reference module (clairic_runtime/image_financial_lines.py) is the golden
oracle: this generator imports it (numpy 2.2.6 / PIL 12.3.0 on local
python3.10 - the module's runtime imports are ar / image_ragged_rows /
image_table_rows / printed_numbers / schema; api/backend sit behind
TYPE_CHECKING) and records outputs for a fixed battery.
tests/test-image-financial-lines.cpp replays the same battery in C++ against
tools/server/server-image-financial-lines.{h,cpp} and deep-compares
type-strictly (Python int-vs-float distinctions are part of the contract:
p_null/log_probability products and sums stay int when all operands are int).

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_financial_lines.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/image-financial-lines.json]

Battery sections:
  - role: the label classifier matrix (summary/payment/tax/fee/charge,
    whitespace normalization, rstrip, the _PAYMENT anchored + trailing
    alternatives, precedence).
  - scope: the financial-scope spec classifier (type/knowledge/items gates,
    properties shape, child typing, decimals/unit/integer, transform words,
    scope words, child keys/instructions, the tax/fee/charge positive
    fullmatches, the Exclude-token triple, the not/never negation).
  - parse: the printed-line parser (pattern A pipe/colon separators, pattern
    B dollar fallback, cell decorations, label gates, normalize pass-through,
    the non-str TypeError).
  - bands: the row-band gate over RGB images (width/corner/ink-mean gates,
    run-count and band-height gates; fixtures probed so the mutual-exclusion
    detects behave as intended - see prepare).
  - prepare: the encode-time orchestration replayed with the deterministic
    stub encode documented in server-image-table-rows.h (passthrough gates,
    per-band views + image_view_key log, the presence gate per selected
    field, query_fields cleanup, gate-name collision, charge mutual
    exclusion via table/ragged detect, the missing-child KeyError).
  - assemble: the answer builder (queries gate, role selection, parse-valid
    propagation, complete/valid gates, max_items, the score gate raises,
    event/probability arithmetic incl. the int-vs-float promotion, the
    answer dict shape).
  - fuzz_role / fuzz_scope / fuzz_parse / fuzz_assemble: seeded differential
    fuzz.

Image fixtures are synthetic PNGs recorded as base64 in the golden; the C++
battery decodes them through the library's own stb PNG path (lossless) and
compares sha256 of the raw RGB bytes. Three fixture geometries pin the
mutual-exclusion paths (probe-verified against the reference):
  - draw_blobs: separator-free text blobs -> bands passes, BOTH detects miss
    -> a charge selection SURVIVES;
  - draw_ragged (ragged-battery geometry): bands passes, ragged detect HITS
    -> charge excluded via image_ragged_rows.detect;
  - draw_table (table-battery geometry): bands passes, table detect HITS
    -> charge excluded via image_table_rows.detect.

Known port approximations (documented in the module header, not gated):
- image.mode != "RGB" gate: rgb_bitmap is RGB by construction;
- prepare's image resolution (record["_original_images"][0] vs
  request.images[0].to_pil()) is the caller's job in the port; the goldens
  strip _original_images from the recorded record and pass the decoded image
  beside it;
- the assemble validation branch (Draft202012Validator over ar.schema(items))
  cannot fail for parse-produced values in domain (label str, amount number,
  both keys present, additionalProperties false matches the two-key row);
  the StopIteration crash equivalent is pinned via a hand-broken plan spec;
- non-finite p_null/log_probability cannot travel through JSON goldens; the
  isfinite gate branches stay unpinned;
- full Unicode case folding beyond the kit's ASCII + U+017F precedent is
  out of domain (fixture-pinned); the probed lower() mappers (U+0130,
  U+212A) are pinned in the scope section.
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
FUZZ_SEED = 20261218

# Reference exception name -> the port's crash-equivalent token (the battery
# compares expected_error_port; identity for the KeyError/ValueError/
# TypeError families - the port re-raises those verbatim).
PORT_ERROR_MAP = {"StopIteration": "logic_error", "IndexError": "logic_error"}


def port_error_token(name: str) -> str:
    return PORT_ERROR_MAP.get(name, name)

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.image_financial_lines with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.image_financial_lines")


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
    reference prepare uses (image_financial_lines.py:270,289)."""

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

    The financial-line prepare passes image_views=lambda: (view,) - ONE entry
    (the 2x bicubic row crop); the gate call passes no views (None)."""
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

def draw_blobs(width: int = 400, tops: tuple = (10, 28, 46), band_h: int = 12,
               blobs: tuple = (30, 140, 240), blob_w: int = 4) -> Image.Image:
    """Separator-free text blobs: bands() passes (runs of band_h >= 8), both
    detects miss -> charge selections survive the mutual exclusion."""
    img = Image.new("RGB", (width, max(t + band_h for t in tops) + 10), "white")
    px = img.load()
    for top in tops:
        for bx in blobs:
            for dy in range(band_h):
                for dx in range(blob_w):
                    if bx + dx < width:
                        px[bx + dx, top + dy] = (30, 30, 30)
    return img


def draw_ragged(width: int = 400, heights: list | None = None, gaps: list | None = None,
                top: int = 10, bottom_margin: int = 10, seps: tuple = (100, 200, 300),
                blobs: tuple = (30, 140, 240), blob_h: int = 6) -> Image.Image:
    """The ragged-battery geometry: bands() passes, ragged detect HITS
    (the mutual-exclusion drop via image_ragged_rows.detect)."""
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


def draw_table(width: int = 400, heights: list | None = None, gaps: list | None = None,
               top: int = 10, seps: tuple = (100, 200, 300),
               header_first_sep: int = 70, blobs: tuple = (30, 140, 240, 340),
               blob_h: int = 6) -> Image.Image:
    """The table-battery geometry: bands() passes (5 bands of 12), table
    detect HITS (the mutual-exclusion drop via image_table_rows.detect)."""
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


def fin_spec(instructions: str, text: str = "label", number: str = "amount",
             text_kw: dict | None = None, num_kw: dict | None = None,
             **spec_kw: Any) -> dict:
    """A scope-passing financial-line list spec by default; the battery
    mutates it per gate."""
    return {
        "type": "list",
        "items": {"type": "object", "properties": {
            text: dict({"type": "text"}, **(text_kw or {})),
            number: dict({"type": "number", "decimals": 2}, **(num_kw or {})),
        }},
        "instructions": instructions,
        **spec_kw,
    }


TAX_SPEC = "Only tax rows"
FEE_SPEC = "Only fee rows"
CHARGE_SPEC = ("Only billed goods rows. Exclude tax. Exclude fees. "
               "Exclude payments.")


def plan_rec(queries, plans, fields=None):
    return {"_financial_line_queries": queries, "_financial_line_plans": plans,
            "fields": fields or {}}


def make_record(fields: dict, annotations: dict, children: dict | None = None,
               extra_fields: dict | None = None) -> dict:
    """The encoded record: fields (parents + child stubs + extras),
    annotations, constraints and salts, plus the pre-existing keys prepare
    resets/pops (_ar_prefix/_ar_group_prefixes -> []; _ar_media_groups
    survives - the module never touches it). _original_images is resolved by
    the caller and stripped from the golden."""
    record_fields = json.loads(json.dumps(fields))
    for name, value in (extra_fields or {}).items():
        record_fields[name] = json.loads(json.dumps(value))
    constraints = {name: {"c": name} for name in fields}
    for name, value in (extra_fields or {}).items():
        constraints[name] = {"c": name}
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
                  extra_tasks: list | None = None, extra_fields: dict | None = None,
                  strip_fields: list | None = None) -> dict:
    children = {p: annotations[p]["query_fields"]
                for p in annotations if annotations[p].get("query_fields")}
    record = make_record(fields, annotations, children, extra_fields)
    # strip_fields: query_fields names absent from record["fields"] (the
    # reference's pop() with NO default -> KeyError domain).
    for field_name in (strip_fields or []):
        record["fields"].pop(field_name, None)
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
    }


def run_prepare(ifl: Any, case: dict) -> dict:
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
    try:
        encoded = ifl.prepare(request, (record, None, case["seed_tasks"], None, None),
                              fake_encode)
    except Exception as err:  # the pinned crash domains (KeyError ...)
        return {"expected_error": type(err).__name__,
                "expected_error_port": port_error_token(type(err).__name__)}
    out_record, _, out_tasks, _, _ = encoded
    out_record.pop("_original_images", None)  # PIL objects do not serialize
    return {
        "expected_record": out_record,
        "expected_tasks": out_tasks,
        "call_log": STUB_STATE["calls"],
    }


# ---------------------------------------------------------------- sections

def section_role(ifl: Any) -> list:
    out = []

    def case(label: str) -> None:
        out.append({"input": label, "expected": ifl.role(label)})

    # summary alternatives
    for label in ["subtotal", "Sub Total", "sub-total", "SUBTOTAL", "grand total",
                  "total", "Total", "amount due", "balance", "balance due",
                  "balance forward", "Balance  Forward", "tax total", "fee total"]:
        case(label)
    # payment: anchored A1 + trailing A2
    for label in ["payment", "payments", "Payment due", "payments received",
                  "payment instructions", "PAYMENT METHOD", "payment status",
                  "received payment", "posted payments", "applied payment",
                  "invoice payments", "not a payment", "payments.", "payment due now"]:
        case(label)
    # tax / fee
    for label in ["tax", "taxes", "Tax refund", "TAXES", "sales tax",
                  "tax adjustment", "fee", "fees", "service fee", "surcharge",
                  "surcharges", "fee refund", "surcharge credit", "tax fees"]:
        case(label)
    # charge + normalization + rstrip
    for label in ["charge", "service charge", "other", "", "   ", "  Total  ",
                  "Total:", "Fee Total : ", "Tax:", "\tsubtotal\t", "total\n"]:
        case(label)
    return out


def section_scope(ifl: Any) -> list:
    out = []

    def case(name: str, spec: dict) -> None:
        out.append({"name": name, "input": spec, "expected": ifl.scope(spec)})

    case("tax_basic", fin_spec(TAX_SPEC))
    case("tax_printed", fin_spec("Only printed tax rows"))
    case("tax_explicit", fin_spec("Only explicit tax rows"))
    case("tax_separately", fin_spec("Only separately printed taxes rows"))
    case("tax_ci", fin_spec("ONLY TAX ROWS"))
    case("tax_exclude_tail", fin_spec("Only tax rows. Exclude fees and payments."))
    case("tax_newline_split", fin_spec("Only tax rows\nExclude fees."))
    case("fee_basic", fin_spec(FEE_SPEC))
    case("fee_fees", fin_spec("Only fees rows"))
    case("fee_separately", fin_spec("Only separately printed fee rows"))
    case("charge_basic", fin_spec(CHARGE_SPEC))
    case("charge_and_or", fin_spec(
        "Only billed goods and products rows. Exclude tax. Exclude fees. Exclude payments."))
    case("charge_or", fin_spec(
        "Only billed services or goods rows. Exclude taxes. Exclude fees. Exclude payments."))
    case("charge_keyword", fin_spec(
        "Only billed goods charge rows. Exclude tax. Exclude fees. Exclude payments."))
    case("charge_multi_nouns", fin_spec(
        "Only billed goods products services rows. Exclude tax. Exclude fees. Exclude payments."))
    case("charge_negation_not", fin_spec(
        "Only billed goods rows. Do not exclude tax. Exclude fees. Exclude payments."))
    case("charge_negation_never", fin_spec(
        "Only billed goods rows. Never exclude tax. Exclude fees. Exclude payments."))
    case("charge_missing_token", fin_spec(
        "Only billed goods rows. Exclude tax. Exclude fees."))
    case("charge_dot_blocks_gap", fin_spec(
        "Only billed goods rows. Exclude tax. Exclude fees. Exclude pay ments."))
    case("transform_combined", fin_spec("Only tax rows combined"))
    case("transform_group", fin_spec("Group the tax rows"))
    case("transform_summarize", fin_spec("Summarize tax rows"))
    case("transform_calculate", fin_spec("Calculate tax rows"))
    case("transform_except", fin_spec("Only tax rows except fees"))
    case("transform_knowledge", fin_spec("Use knowledge of tax rows"))
    case("scope_word_apple", fin_spec("Only tax rows for apples"))
    case("scope_word_ok", fin_spec("Only tax rows if no fees"))
    case("child_extra_key", fin_spec(TAX_SPEC, text_kw={"foo": 1}))
    case("child_transform", fin_spec(TAX_SPEC, text_kw={"instructions": "Summarize the labels"}))
    case("child_instructions_ok", fin_spec(TAX_SPEC, text_kw={"instructions": "The printed label."}))
    case("decimals_3", fin_spec(TAX_SPEC, num_kw={"decimals": 3}))
    case("decimals_missing", fin_spec(TAX_SPEC, num_kw={"decimals": None}))
    case("unit_truthy", fin_spec(TAX_SPEC, num_kw={"unit": "USD"}))
    case("integer_truthy", fin_spec(TAX_SPEC, num_kw={"integer": True}))
    case("type_not_list", {"type": "string", "items": {}})
    case("knowledge_truthy", fin_spec(TAX_SPEC, knowledge="x"))
    case("items_non_dict", {"type": "list", "items": "x", "instructions": TAX_SPEC})
    case("items_missing", {"type": "list", "instructions": TAX_SPEC})
    case("item_type_str", {"type": "list", "items": {"type": "string"},
                           "instructions": TAX_SPEC})
    case("props_len_1", {"type": "list", "items": {"type": "object", "properties": {
        "a": {"type": "text"}}}, "instructions": TAX_SPEC})
    case("props_len_3", {"type": "list", "items": {"type": "object", "properties": {
        "a": {"type": "text"}, "b": {"type": "number", "decimals": 2},
        "c": {"type": "text"}}}, "instructions": TAX_SPEC})
    case("types_text_text", {"type": "list", "items": {"type": "object", "properties": {
        "a": {"type": "text"}, "b": {"type": "text"}}}, "instructions": TAX_SPEC})
    case("child_knowledge", {"type": "list", "items": {"type": "object", "properties": {
        "a": {"type": "text", "knowledge": "x"}, "b": {"type": "number", "decimals": 2}}},
        "instructions": TAX_SPEC})
    case("no_instructions", {"type": "list", "items": {"type": "object", "properties": {
        "a": {"type": "text"}, "b": {"type": "number", "decimals": 2}}}})
    case("instructions_non_str", fin_spec(5))
    case("positive_no_match", fin_spec("List tax rows"))
    case("kelvin_mapper", fin_spec("Only tax rows. \u0130f no."))
    case("kelvin_sign", fin_spec("Only tax rows. \u212a no."))
    return out


def section_parse(ifl: Any) -> list:
    out = []

    def case(line: Any) -> None:
        try:
            result = ifl.parse(line)
            out.append({"input": line,
                        "expected": None if result is None else [result[0], result[1]]})
        except Exception as err:
            out.append({"input": line, "expected_error": type(err).__name__,
                        "expected_error_port": port_error_token(type(err).__name__)})

    # pattern A (pipe/colon separators)
    for line in ["Subtotal | $1,234.56", "Total: 42.00", "Tax | (12.50)",
                 "Fee: $1,234.56 |", "label | $0.00", "x | $1.00 |", "Name : $5.00",
                 "L|$1.00", "L: $1.00", "Long Label With Words | $9.99",
                 "Tax refund | (1,234.56)", "a | b | $1.00", " | $1.00",
                 "L | +$5.00", "L | -$5.00", "L | 12.50", "L | $1,234,567.89"]:
        case(line)
    # pattern B (dollar fallback, no separator)
    for line in ["Subtotal $1,234.56", "Total $42.00", "Total 42.00",
                 "Weird $(5.00)", "Tax   $7.50"]:
        case(line)
    # failures
    for line in ["no separator here", "", "L | $1.0", "L | $.00", "L | $",
                 "   ", "|", ":"]:
        case(line)
    # normalize pass-through of odd cell shapes
    for line in ["L | " + "9" * 30 + ".00", "L | " + "9" * 400 + ".00",
                 "L | 1,2,3.45"]:
        case(line)
    # the non-str TypeError domain
    case(5)
    case(None)
    return out


def section_bands(ifl: Any) -> list:
    out = []

    def case(name: str, img: Image.Image) -> None:
        rows = ifl.bands(img)
        out.append({"name": name, "input_b64": image_b64(img),
                    "input_sha256": sha256_image(img),
                    "width": img.width, "height": img.height,
                    "expected": None if rows is None else [list(r) for r in rows]})

    case("blobs_3_bands", draw_blobs())
    case("ragged_style_3_bands", draw_ragged())
    case("table_style_5_bands", draw_table())
    case("width_80", draw_blobs(width=80))
    corner = draw_blobs()
    corner.load()[0, 0] = (0, 0, 0)
    case("corner_black", corner)
    rng = random.Random(FUZZ_SEED)
    dense = Image.new("RGB", (400, 100), "white")
    px = dense.load()
    for y in range(100):
        for x in range(400):
            if rng.random() < 0.35:
                px[x, y] = (0, 0, 0)
    case("ink_dense", dense)
    case("one_band", draw_blobs(tops=(10,)))
    tall = Image.new("RGB", (400, 400), "white")
    px = tall.load()
    for bx in (30, 140, 240):
        for dy in range(40):
            for dx in range(4):
                px[bx + dx, 10 + dy] = (30, 30, 30)
    case("tall_band_40", tall)
    short = Image.new("RGB", (400, 60), "white")
    px = short.load()
    for bx in (30, 140, 240):
        for dy in range(6):
            for dx in range(4):
                px[bx + dx, 10 + dy] = (30, 30, 30)
    case("short_band_6", short)
    many = Image.new("RGB", (400, 10 + 33 * 10), "white")
    px = many.load()
    for i in range(33):
        top = 10 + i * 10
        for bx in (30, 140, 240):
            for dy in range(8):
                for dx in range(4):
                    px[bx + dx, top + dy] = (30, 30, 30)
    case("many_bands_33", many)
    return out


def section_prepare(ifl: Any) -> list:
    out = []
    blobs = draw_blobs()
    ragged = draw_ragged()
    table = draw_table()
    white = Image.new("RGB", (400, 200), "white")

    def case(name: str, case_input: dict) -> None:
        entry = dict(case_input)
        entry.update(run_prepare(ifl, case_input))
        out.append(entry)

    # passthrough: nothing selected (out-of-scope spec)
    case("no_selection", prepare_input(
        "no_selection", {"items": fin_spec("List tax rows.")},
        {"items": {"query_fields": ["item_1"]}}, blobs))
    # passthrough: annotation without query_fields / falsy query_fields
    case("annotation_missing", prepare_input(
        "annotation_missing", {"items": fin_spec(TAX_SPEC)},
        {"items": {}}, blobs))
    case("query_fields_empty", prepare_input(
        "query_fields_empty", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": []}}, blobs))
    # passthrough: two images / documents
    case("two_images", prepare_input(
        "two_images", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": ["item_1"]}}, blobs, images_count=2))
    case("documents", prepare_input(
        "documents", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": ["item_1"]}}, blobs, documents=["x"]))
    # passthrough: bands None (uniform white)
    case("bands_none", prepare_input(
        "bands_none", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": ["item_1"]}}, white))
    # happy: 3 bands -> 3 row views + 1 gate; children popped; survivor kept
    case("happy", prepare_input(
        "happy", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": ["item_1", "item_2"]}}, blobs,
        extra_tasks=[["unrelated", [7, 8], {"stub_payload": "unrelated"}]]))
    # happy with the ragged geometry (irr detect hits, no charge selected)
    case("happy_ragged_image", prepare_input(
        "happy_ragged_image", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": ["item_1"]}}, ragged))
    # multi-field: tax + fee + charge, blobs image (charge survives)
    case("multi_field", prepare_input(
        "multi_field",
        {"items": fin_spec(TAX_SPEC), "fees": fin_spec(FEE_SPEC),
         "charges": fin_spec(CHARGE_SPEC)},
        {"items": {"query_fields": ["item_1"]}, "fees": {"query_fields": ["fee_1"]},
         "charges": {"query_fields": ["charge_1"]}}, blobs))
    # charge dropped by the ragged detect hit -> only tax remains
    case("charge_dropped_ragged", prepare_input(
        "charge_dropped_ragged",
        {"items": fin_spec(TAX_SPEC), "charges": fin_spec(CHARGE_SPEC)},
        {"items": {"query_fields": ["item_1"]}, "charges": {"query_fields": ["charge_1"]}},
        ragged))
    # charge-only + ragged detect hit -> passthrough after the drop
    case("charge_only_dropped_ragged", prepare_input(
        "charge_only_dropped_ragged", {"charges": fin_spec(CHARGE_SPEC)},
        {"charges": {"query_fields": ["charge_1"]}}, ragged))
    # charge-only + table detect hit -> passthrough (itr short-circuits first)
    case("charge_only_dropped_table", prepare_input(
        "charge_only_dropped_table", {"charges": fin_spec(CHARGE_SPEC)},
        {"charges": {"query_fields": ["charge_1"]}}, table))
    # charge survives on the blobs image (both detects miss)
    case("charge_survives_blobs", prepare_input(
        "charge_survives_blobs", {"charges": fin_spec(CHARGE_SPEC)},
        {"charges": {"query_fields": ["charge_1"]}}, blobs))
    # gate-name collision: a pre-seeded financial_line_3 forces the "_" loop
    case("collision", prepare_input(
        "collision", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": ["item_1"]}}, blobs,
        extra_fields={"financial_line_3": {"stub_child": "financial_line_3"}}))
    # missing child: query_fields entry absent from record["fields"] -> KeyError
    case("missing_child", prepare_input(
        "missing_child", {"items": fin_spec(TAX_SPEC)},
        {"items": {"query_fields": ["ghost"]}}, blobs, strip_fields=["ghost"]))
    return out


def section_assemble(ifl: Any) -> list:
    out = []

    def case(name: str, record: dict, predictions: dict) -> None:
        try:
            expected = ifl.assemble(record, predictions)
            out.append({"name": name, "record": record, "predictions": predictions,
                        "expected": expected})
        except Exception as err:
            out.append({"name": name, "record": record, "predictions": predictions,
                        "expected_error": type(err).__name__,
                        "expected_error_port": port_error_token(type(err).__name__)})

    def fin_plan(kind, gate, instructions=TAX_SPEC, max_items=None):
        spec = fin_spec(instructions)
        if max_items is not None:
            spec["max_items"] = max_items
        return {"kind": kind, "presence": gate, "spec": spec}

    def row(value, lp=-0.5, complete=True, valid=True, confidence=0.9, p_null=0.1):
        answer = {"value": value, "valid": valid, "complete": complete,
                  "confidence": confidence, "p_null": p_null, "log_probability": lp}
        return answer

    # queries gate
    case("queries_missing", {"fields": {}}, {})
    case("queries_empty", plan_rec([], {}), {})
    # happy: 3 rows, tax plan selects 2 (the fee row is skipped)
    case("happy", plan_rec(
        ["q1", "q2", "q3"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $12.00"), "q2": row("Fee | $3.00", lp=-0.25),
         "q3": row("Tax | $7.50", lp=-1.0),
         "gate": row(True, lp=-0.1, confidence=0.95, p_null=0.2)})
    # presence value False: complete/valid still span the presence copy
    case("presence_invalid", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00"), "gate": row(False, valid=False, lp=-0.1)})
    # non-str value -> row None, parse_valid stays True
    case("non_str_value", plan_rec(
        ["q1", "q2"], {"items": fin_plan("tax", "gate")}),
        {"q1": row(42), "q2": row("Tax | $2.00"),
         "gate": row(True, lp=-0.1)})
    # unparseable str -> row None, parse_valid stays True
    case("unparseable_value", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("no separator"), "gate": row(True, lp=-0.1)})
    # normalize ValueError -> parse_valid False -> valid False
    case("parse_error_value", plan_rec(
        ["q1", "q2"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("L | " + "9" * 400 + ".00"), "q2": row("Tax | $1.00"),
         "gate": row(True, lp=-0.1)})
    case("parse_error_comma", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("L | 1,2,3.45"), "gate": row(True, lp=-0.1)})
    # complete/valid defaults + truthiness
    case("missing_complete", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": {"value": "Tax | $1.00", "valid": True, "confidence": 0.9,
                "p_null": 0.1, "log_probability": -0.5},
         "gate": row(True, lp=-0.1)})
    case("truthy_flags", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00", complete=1, valid="yes"),
         "gate": row(True, complete=1, valid=1, lp=-0.1)})
    # max_items gate
    case("max_items_exceeded", plan_rec(
        ["q1", "q2"], {"items": fin_plan("tax", "gate", max_items=1)}),
        {"q1": row("Tax | $1.00"), "q2": row("Tax | $2.00"),
         "gate": row(True, lp=-0.1)})
    # score gate raises
    case("lp_positive", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00", lp=0.5), "gate": row(True, lp=-0.1)})
    case("lp_missing", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": {"value": "Tax | $1.00", "valid": True, "complete": True,
                "confidence": 0.9, "p_null": 0.1},
         "gate": row(True, lp=-0.1)})
    case("p_null_out_of_range", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00"), "gate": row(True, p_null=1.5, lp=-0.1)})
    case("p_null_bool", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00"), "gate": row(True, p_null=True, lp=-0.1)})
    case("p_null_str", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00"), "gate": row(True, p_null="0.5", lp=-0.1)})
    case("presence_missing", plan_rec(
        ["q1"], {"items": fin_plan("tax", "nope")}),
        {"q1": row("Tax | $1.00")})
    # event/p_null arithmetic
    case("p_null_zero_no_values", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Fee | $1.00"), "gate": row(True, p_null=0.0, lp=-0.1)})
    case("p_null_one_with_values", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00"), "gate": row(True, p_null=1, lp=-0.1)})
    case("int_scores", plan_rec(
        ["q1", "q2"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Tax | $1.00", lp=-2), "q2": row("Tax | $2.00", lp=0),
         "gate": row(True, lp=0, p_null=0)})
    # no selected rows -> values empty, event = p_null
    case("no_selection_empty_values", plan_rec(
        ["q1"], {"items": fin_plan("tax", "gate")}),
        {"q1": row("Fee | $1.00"), "gate": row(True, p_null=0.5, lp=-0.25)})
    # multi-plan insertion order
    case("multi_plan", plan_rec(
        ["q1", "q2", "q3"],
        {"fees": fin_plan("fee", "gate_f", FEE_SPEC),
         "items": fin_plan("tax", "gate_t")}),
        {"q1": row("Tax | $1.00"), "q2": row("Fee | $2.00", lp=-0.75),
         "q3": row("Tax | $3.00", lp=-1.5),
         "gate_f": row(True, lp=-0.1, p_null=0.3),
         "gate_t": row(True, lp=-0.2, p_null=0.4)})
    # broken plan spec: next() StopIteration -> the crash equivalent
    broken = {"kind": "tax", "presence": "gate",
              "spec": {"type": "list", "items": {"type": "object", "properties": {
                  "a": {"type": "text"}, "b": {"type": "string"}}},
                  "instructions": TAX_SPEC}}
    case("broken_spec_stop_iteration", plan_rec(["q1"], {"items": broken}),
         {"q1": row("Tax | $1.00"), "gate": row(True, lp=-0.1)})
    return out


# ---------------------------------------------------------------- fuzz

FUZZ_ROLE_TOKENS = ["tax", "taxes", "fee", "fees", "payment", "payments",
                    "total", "subtotal", "charge", "refund", "billed", "goods",
                    "rows", "due", "balance", "surcharge", "adjustment",
                    "credit", "instructions", "received", "posted", "applied",
                    "method", "status", "apple", "zebra", "grand"]
FUZZ_ROLE_SEPS = [" ", "  ", "\t", "|", ":", "-", ".", "\n"]


def fuzz_role_case(rng: random.Random) -> str:
    n = rng.randint(1, 4)
    parts = []
    for _ in range(n):
        token = rng.choice(FUZZ_ROLE_TOKENS)
        if rng.random() < 0.3:
            token = token.upper() if rng.random() < 0.5 else token.capitalize()
        parts.append(token)
    label = rng.choice(FUZZ_ROLE_SEPS).join(parts)
    if rng.random() < 0.3:
        label = rng.choice(FUZZ_ROLE_SEPS) + label
    if rng.random() < 0.3:
        label = label + rng.choice([":", " |", " ", ": "])
    return label


def fuzz_scope_case(rng: random.Random) -> dict:
    instructions = rng.choice([
        "Only tax rows", "Only fees rows", "Only billed goods rows",
        "Only tax rows. Exclude fees.", "List everything",
        "Only billed goods and products rows. Exclude tax. Exclude fees. Exclude payments.",
        "Only separately printed tax rows", "Group the tax rows",
        "Only tax rows for apples", "",
    ])
    spec = fin_spec(instructions)
    roll = rng.random()
    if roll < 0.15:
        spec["type"] = rng.choice(["string", "list", "object"])
    elif roll < 0.3:
        spec["items"]["properties"]["amount"]["decimals"] = rng.choice([0, 2, 3])
    elif roll < 0.4:
        spec["items"]["properties"]["amount"]["unit"] = "USD"
    elif roll < 0.5:
        spec["items"]["properties"]["label"]["type"] = rng.choice(["text", "string", "number"])
    elif roll < 0.55:
        spec["knowledge"] = rng.choice(["x", "", None])
    return spec


FUZZ_PARSE_LABELS = ["Tax", "Fee", "Subtotal", "a", "Long Label", "L", "",
                     "a | b", "Tax refund", "x:y"]
FUZZ_PARSE_SEPS = [" | ", ":", "|", ": ", " "]
FUZZ_PARSE_CELLS = ["$1.00", "12.50", "(3.00)", "$0.00", "-$2.50", "$1,234.56",
                    "1.0", "$.00", "$(5.00)", "$", "x", "$5.00 ", "1,2,3.45"]


def fuzz_parse_case(rng: random.Random) -> Any:
    roll = rng.random()
    if roll < 0.1:
        return rng.choice([5, None, True, 1.5])
    label = rng.choice(FUZZ_PARSE_LABELS)
    sep = rng.choice(FUZZ_PARSE_SEPS)
    cell = rng.choice(FUZZ_PARSE_CELLS)
    line = label + sep + cell
    if rng.random() < 0.2:
        line += " |"
    if rng.random() < 0.15:
        line = line + rng.choice([" x", ""])
    return line


def fuzz_assemble_case(rng: random.Random) -> dict:
    n = rng.randint(1, 3)
    queries = [f"q{i}" for i in range(n)]
    predictions = {}
    for q in queries:
        value = rng.choice(FUZZ_PARSE_LABELS)
        if rng.random() < 0.7:
            value = value + rng.choice([" | ", ": "]) + rng.choice(FUZZ_PARSE_CELLS)
        elif rng.random() < 0.3:
            value = rng.choice([42, None, True])
        predictions[q] = {
            "value": value,
            "valid": rng.choice([True, True, True, False]),
            "complete": rng.choice([True, True, True, False]),
            "confidence": round(rng.uniform(0.1, 0.99), 4),
            "p_null": round(rng.uniform(0.0, 1.0), 4),
            "log_probability": -round(rng.uniform(0.0, 3.0), 4),
        }
    kind = rng.choice(["tax", "fee", "charge"])
    instructions = {"tax": TAX_SPEC, "fee": FEE_SPEC, "charge": CHARGE_SPEC}[kind]
    plans = {"field": {"kind": kind, "presence": "gate", "spec": fin_spec(instructions)}}
    predictions["gate"] = {
        "value": rng.choice([True, True, False]),
        "valid": True, "complete": True, "confidence": 0.9,
        "p_null": round(rng.uniform(0.0, 1.0), 4),
        "log_probability": -round(rng.uniform(0.0, 1.0), 4),
    }
    return {"record": plan_rec(queries, plans), "predictions": predictions}


def section_fuzz_role(ifl: Any) -> list:
    rng = random.Random(FUZZ_SEED)
    out = []
    for _ in range(120):
        label = fuzz_role_case(rng)
        out.append({"input": label, "expected": ifl.role(label)})
    return out


def section_fuzz_scope(ifl: Any) -> list:
    rng = random.Random(FUZZ_SEED + 1)
    out = []
    for _ in range(100):
        spec = fuzz_scope_case(rng)
        out.append({"input": spec, "expected": ifl.scope(spec)})
    return out


def section_fuzz_parse(ifl: Any) -> list:
    rng = random.Random(FUZZ_SEED + 2)
    out = []
    for _ in range(150):
        line = fuzz_parse_case(rng)
        try:
            result = ifl.parse(line)
            out.append({"input": line,
                        "expected": None if result is None else [result[0], result[1]]})
        except Exception as err:
            out.append({"input": line, "expected_error": type(err).__name__,
                        "expected_error_port": port_error_token(type(err).__name__)})
    return out


def section_fuzz_assemble(ifl: Any) -> list:
    rng = random.Random(FUZZ_SEED + 3)
    out = []
    for _ in range(40):
        case = fuzz_assemble_case(rng)
        try:
            expected = ifl.assemble(case["record"], case["predictions"])
            out.append({"input": case, "expected": expected})
        except Exception as err:
            out.append({"input": case, "expected_error": type(err).__name__,
                        "expected_error_port": port_error_token(type(err).__name__)})
    return out


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--out", default=GOLDENS / "image-financial-lines.json", type=Path)
    args = parser.parse_args()

    ref_dir = args.ref.resolve()
    ifl = load_ref(ref_dir)

    meta = {
        "generator": "gen_image_financial_lines.py",
        "seed": FUZZ_SEED,
        "reference": {
            "image_financial_lines.py": sha256_file(ref_dir / "image_financial_lines.py"),
            "image_table_rows.py": sha256_file(ref_dir / "image_table_rows.py"),
            "image_ragged_rows.py": sha256_file(ref_dir / "image_ragged_rows.py"),
            "printed_numbers.py": sha256_file(ref_dir / "printed_numbers.py"),
            "ar.py": sha256_file(ref_dir / "ar.py"),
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
    goldens["role"] = section_role(ifl)
    goldens["scope"] = section_scope(ifl)
    goldens["parse"] = section_parse(ifl)
    goldens["bands"] = section_bands(ifl)
    goldens["prepare"] = section_prepare(ifl)
    goldens["assemble"] = section_assemble(ifl)
    goldens["fuzz_role"] = section_fuzz_role(ifl)
    goldens["fuzz_scope"] = section_fuzz_scope(ifl)
    goldens["fuzz_parse"] = section_fuzz_parse(ifl)
    goldens["fuzz_assemble"] = section_fuzz_assemble(ifl)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(goldens, indent=1) + "\n")
    counts = {k: (len(v) if isinstance(v, list) else "-") for k, v in goldens.items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())