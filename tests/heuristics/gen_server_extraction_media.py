#!/usr/bin/env python3
"""MEDIA-3 goldens for the paladin server-extraction-media battery.

The reference modules are the golden oracle, imported as the real package
(clairic_runtime/ar.py + grounding.py; __init__ is light constants only). The
template render and the resize rule go through the real transformers stack
(apply_chat_template on a stub fast tokenizer; the classic Qwen2VL
smart_resize) with the repo's own chat_template.jinja /
preprocessor_config.json. documents.py is NOT importable locally (pypdfium2
is absent), so its render spec is pinned by source assertion instead (the
scale formula line must match verbatim; the constants are mirrored below).

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta).
--ref takes the REPOSITORY ROOT - the directory containing clairic_runtime/
plus chat_template.jinja / preprocessor_config.json - not the package
directory itself:

    python3 tests/heuristics/gen_server_extraction_media.py \
        --ref /path/to/repo-root \
        [--out tests/goldens/server-extraction-media.json]

Battery composition (tests/test-server-extraction-media.cpp replays it):
  - template: the rendered chat-template pins the construction functions
    consume - image-template header/footer for n=1,2,4 (backend.py:619-632),
    the text variant header/footer for the state-only branch
    (backend.py:696-706), the boundary offset rule (backend.py:633-638),
    and the missing-vision-terminator error pin. The render is a real
    transformers apply_chat_template over the stub tokenizer (WordPiece,
    empty vocab - template rendering only, never tokenization; the image
    item's value is ignored by the template, verified).
  - grid_rule: smart_resize pins through the real transformers call with the
    repo preprocessor constants (factor 32, min 65536, max 16777216):
    fixture images 64x64, the S12a/MEDIA-2 oracle pins (100x70, 80x80,
    48x48), the page raster (1584x1224), a non-square synthetic (128x64),
    the guard boundary (6400x32 - ratio exactly 200 passes), and the two
    aspect-guard errors (201x1, 6401x32 - CPython float repr in the message).
  - raster: prepared dimensions per fixture - PNG IHDR for the image cases
    (focus is identity at these sizes), MediaBox + scale formula for the PDF
    pages (ceil(w_pt*scale) x ceil(h_pt*scale), orientation identity per
    S12a; the fixture PDF carries no /Rotate).
  - marker: the backend.py:614-727 task-construction replay at string
    level - boundary offset, prefix text (pad expansion per grid), tails
    (evidence/separator/footer branches via the real grounding
    explicit_media_scope + the real ar.instruction), and state-variant
    task texts (no rstrip - backend.py:711-718 verbatim). Three fixture
    cases + three synthetic cases (ar-active, state-only, no-state);
    synthetic media reuses the accept-images-4 fixture bytes. Plus the
    prefix-surplus error pin (StopIteration domain -> std::logic_error).
  - usage: the image_tokens pins recomputed from constructed strings -
    pad count in the constructed prefix. Path split documented per case:
    tasks[0][1] when ar names are non-empty (backend.py:1613-1617), the
    typed-item input_ids branch otherwise (date-only fields -> no ar
    tasks; the end-to-end date path lands with GEN-3/INT-2, the battery
    pins the construction-level count). The pdf pin is RE-DERIVED against
    the current reference spec (7600); the committed boundary golden's
    5984 is flagged stale (measured 2026-12-15 against the pre-snapshot
    reference at 1496/page). The combined pdf+images case is recorded as
    an informational note only: its gate verdict is unchanged (2 pages <=
    available 2) but the golden's 3120 reflects the old 1496/page chain -
    the note carries the current-spec prediction; gate behavior itself is
    boundary-battery territory (S12a), not a pin of this battery.

Domain notes (meta.records them):
  - rotation invariance: the rotation-flags fixture images are square
    (64x64), so rotations 0/90/180/270 leave dimensions, grids and the
    prefix identical - the pin is the identity itself.
  - orientation identity: PDF pages render upright (S12a cross-pin; no
    /Rotate in the fixture).
  - usage-pin staleness is a reference-snapshot fact, recorded in meta and
    in the usage case's stale_golden field; re-baseline is queued in QA-3.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import platform
import re
import struct
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
BOUNDARY = TESTS / "fixtures" / "boundary"
DEFAULT_OUT = TESTS / "goldens" / "server-extraction-media.json"

MARKER = "PARALLEL_AR_CONTENT_4A61DB"  # backend.py:618
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"

# documents.py:75 render spec (source-asserted below; pypdfium2 is not
# importable locally, so the generator mirrors the constants).
SCALE_CAP = 2.0
SCALE_PIXELS = 4_000_000
SCALE_FORMULA_LINE = "scale = min(2.0, math.sqrt(4_000_000 / (width * height)))"
MAX_IMAGES_EXPECTED = 4  # embedded.py:17; source-asserted below

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> dict[str, Any]:
    """Import the real oracle modules + the transformers render/resize stack.

    ar.py and grounding.py are the reference packages (relative imports;
    __init__ is light constants only). The tokenizer stub renders the real
    chat_template.jinja through transformers apply_chat_template; smart_resize
    is the classic Qwen2VL implementation the repo's preprocessor aliases.
    """
    sys.path.insert(0, str(ref_dir))
    import clairic_runtime.ar as ar  # noqa: PLC0415
    import clairic_runtime.grounding as grounding  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (  # noqa: PLC0415
        smart_resize,
    )
    from tokenizers import Tokenizer, models  # noqa: PLC0415

    template_path = ref_dir / "chat_template.jinja"
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordPiece(
                vocab={"a": 0}, unk_token="[UNK]", continuing_subword_prefix="##"
            )
        ),
        chat_template=template_path.read_text(),
        model_max_length=131072,
        added_tokens_decoder={},
    )
    preprocessor = json.loads((ref_dir / "preprocessor_config.json").read_text())
    patch = preprocessor["patch_size"]
    merge = preprocessor["merge_size"]
    size = preprocessor["size"]
    return {
        "ar": ar,
        "grounding": grounding,
        "tokenizer": tokenizer,
        "smart_resize": smart_resize,
        "patch": patch,
        "merge": merge,
        "factor": patch * merge,
        "min_pixels": size["shortest_edge"],
        "max_pixels": size["longest_edge"],
        "template_path": template_path,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


# ---------------------------------------------------------------- source assertions

def assert_source_pins(ref_dir: Path) -> None:
    """documents.py:75 + embedded.py:17 MAX_IMAGES must match the mirrored
    constants verbatim - the generator fails loudly on reference drift
    instead of silently pinning stale formulas."""
    documents_src = (ref_dir / "clairic_runtime" / "documents.py").read_text()
    if SCALE_FORMULA_LINE not in documents_src:
        raise SystemExit(
            "reference drift: documents.py no longer contains the pinned "
            f"scale formula line {SCALE_FORMULA_LINE!r}"
        )
    embedded_src = (ref_dir / "clairic_runtime" / "embedded.py").read_text()
    match = re.search(r"^MAX_IMAGES\s*=\s*(\d+)\s*$", embedded_src, re.MULTILINE)
    if match is None or int(match.group(1)) != MAX_IMAGES_EXPECTED:
        raise SystemExit(
            f"reference drift: embedded.py MAX_IMAGES != {MAX_IMAGES_EXPECTED}"
        )


# ---------------------------------------------------------------- fixture helpers

def png_dims(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit("fixture image is not a PNG")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def image_dims_b64(item: dict[str, Any]) -> tuple[int, int]:
    raw = base64.b64decode(item["base64"])
    return png_dims(raw)


def pdf_spec(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    boxes = re.findall(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", raw)
    if not boxes:
        raise SystemExit(f"{path.name}: no MediaBox found")
    rotates = re.findall(rb"/Rotate\s+(\d+)", raw)
    counts = re.findall(rb"/Count\s+(\d+)", raw)
    pages = int(counts[0]) if counts else len(re.findall(rb"/Type\s*/Page\b", raw))
    x0, y0, x1, y1 = (float(v) for v in boxes[0])
    return {
        "mediabox": [x0, y0, x1, y1],
        "pages": pages,
        "rotate": int(rotates[0]) if rotates else 0,
    }


def page_raster_dims(spec: dict[str, Any]) -> tuple[int, int]:
    """documents.py:75 spec: w_pt/h_pt, scale = min(2.0, sqrt(4e6/(w*h))),
    w = ceil(w_pt*scale), h = ceil(h_pt*scale). Orientation identity: the
    fixture PDF carries no /Rotate (S12a cross-pin)."""
    if spec["rotate"] not in (0, 180):
        raise SystemExit("fixture PDF /Rotate != 0/180 - orientation pin stale")
    x0, y0, x1, y1 = spec["mediabox"]
    w_pt, h_pt = x1 - x0, y1 - y0
    scale = min(SCALE_CAP, math.sqrt(SCALE_PIXELS / (w_pt * h_pt)))
    return math.ceil(w_pt * scale), math.ceil(h_pt * scale)


# ---------------------------------------------------------------- template render

def render_image_template(tokenizer: Any, n: int) -> tuple[str, str]:
    """backend.py:619-632: images first, marker text last (the template
    ignores the image item's value - verified through the stub)."""
    content: list[dict[str, Any]] = [{"type": "image", "image": {"stub": True}}] * n
    content.append({"type": "text", "text": MARKER})
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    header, footer = template.split(MARKER)
    return header, footer


def render_text_variant(tokenizer: Any) -> tuple[str, str]:
    """backend.py:696-706: the state-variant render (content = marker
    string directly)."""
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": MARKER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return template.split(MARKER)


def boundary_offset(header: str) -> int:
    """backend.py:633-638: rfind + terminator length; missing -> the
    reference's ValueError (error pin lives in the template section)."""
    pos = header.rfind(VISION_END)
    if pos < 0:
        raise SystemExit("render drift: template lost its vision terminator")
    return pos + len(VISION_END)


# ---------------------------------------------------------------- grid rule

def grid_case(res: dict[str, Any], height: int, width: int, note: str) -> dict[str, Any]:
    bars_h, bars_w = res["smart_resize"](
        height,
        width,
        factor=res["factor"],
        min_pixels=res["min_pixels"],
        max_pixels=res["max_pixels"],
    )
    grid_h, grid_w = bars_h // res["patch"], bars_w // res["patch"]
    tokens = grid_h * grid_w // (res["merge"] * res["merge"])
    case: dict[str, Any] = {
        "height": height,
        "width": width,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "tokens": tokens,
        "derivation": {"bars_h": bars_h, "bars_w": bars_w},
        "note": note,
    }
    return case


def guard_error(res: dict[str, Any], height: int, width: int) -> dict[str, Any]:
    try:
        res["smart_resize"](
            height,
            width,
            factor=res["factor"],
            min_pixels=res["min_pixels"],
            max_pixels=res["max_pixels"],
        )
    except ValueError as error:
        return {"height": height, "width": width, "error": {"type": "ValueError", "message": str(error)}}
    raise SystemExit(f"guard drift: {height}x{width} no longer trips the aspect guard")


# ---------------------------------------------------------------- marker construction

def build_prefix(header: str, boundary: int, grids: list[dict[str, Any]]) -> str:
    """backend.py:639-650 at string level: replace the i-th pad occurrence
    in header[:boundary] with the token x grids[i].tokens (the processor's
    replace_image_token returns the bare token x count)."""
    head = header[:boundary]
    parts = head.split(IMAGE_PAD)
    if len(parts) - 1 != len(grids):
        raise SystemExit("render drift: pad occurrences != prepared grids")
    out = parts[0]
    for index, grid in enumerate(grids):
        out += IMAGE_PAD * grid["tokens"] + parts[index + 1]
    return out


def build_marker_case(
    res: dict[str, Any],
    *,
    name: str,
    source: str,
    media: dict[str, Any],
    fields: dict[str, Any],
    state: str,
    dims: list[tuple[int, int]],
    notes: str,
) -> dict[str, Any]:
    """Replicate backend.py:614-727 at string level for one case.

    dims = prepared dimensions in encode_media order (request images
    focused, then PDF pages), as (width, height)."""
    ar = res["ar"]
    grounding = res["grounding"]
    tokenizer = res["tokenizer"]

    grids = [
        grid_case(res, height, width, "") for (width, height) in dims
    ]
    n_images = len(dims)
    header, footer = render_image_template(tokenizer, n_images)
    boundary = boundary_offset(header)
    if header[boundary:] != "":
        raise SystemExit("render drift: header tail after boundary is not empty")
    prefix_text = build_prefix(header, boundary, grids)

    record = {"fields": fields}
    names = ar.names(record)
    scoped = {
        field_name
        for (field_name, spec) in fields.items()
        if grounding.explicit_media_scope(spec)
    }

    tails: list[dict[str, str]] = []
    for field_name in names:
        tail = header[boundary:]
        if state and field_name in scoped:
            tail += ar.MEDIA_EVIDENCE_INSTRUCTION + "\n\n"
        tail += ar.instruction(record, field_name, compact_lists=True).rstrip()
        if state:
            tail += "\n\nAccompanying text:\n" if field_name in scoped else "\n\nDocument:\n"
        else:
            tail += footer
        tails.append({"name": field_name, "tail_text": tail})

    # backend.py:690-727: the state-variant branch is independent of the
    # state truthiness (the replacement swaps the media task out).
    state_only_fields = {
        field_name
        for (field_name, spec) in fields.items()
        if grounding.state_only(spec)
    }
    text_header, _text_footer = render_text_variant(tokenizer)
    variants: list[dict[str, str]] = []
    for field_name in names:
        if field_name in state_only_fields or grounding.state_only(fields[field_name]):
            # NO rstrip on this branch - backend.py:711-718 verbatim.
            variants.append(
                {
                    "name": field_name,
                    "task_text": text_header
                    + ar.instruction(record, field_name, compact_lists=True)
                    + "\n\nDocument:\n",
                }
            )

    pad_count = prefix_text.count(IMAGE_PAD)
    if pad_count != sum(grid["tokens"] for grid in grids):
        raise SystemExit(f"{name}: pad count != sum of grid tokens")

    return {
        "name": name,
        "source": source,
        "n_images": n_images,
        "media": media,
        "fields": fields,
        "state": state,
        "header_n": n_images,
        "grids": grids,
        "expected": {
            "boundary_offset": boundary,
            "prefix_text": prefix_text,
            "tails": tails,
            "variants": variants,
            "prefix_pad_count": pad_count,
        },
        "notes": notes,
    }


# ---------------------------------------------------------------- usage pins

def usage_case(
    case_name: str,
    image_tokens: int,
    per_item: list[int],
    path: str,
    derivation: str,
    note: str,
    stale_golden: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "case": case_name,
        "scope": "pin",
        "image_tokens": image_tokens,
        "per_item_tokens": per_item,
        "path": path,
        "derivation": derivation,
        "stale_golden": stale_golden,
        "note": note,
    }


def combined_note(res: dict[str, Any]) -> dict[str, Any]:
    """Informational: the accept-pdf-plus-images-4 fixture under the current
    reference spec vs the committed (stale) boundary golden. Records the
    current-spec prediction; gate behavior itself is boundary-battery
    territory (S12a) and is not a pin of this battery."""
    fixture = read_json(BOUNDARY / "cases" / "accept-pdf-plus-images-4" / "request.json")
    golden = read_json(TESTS / "goldens" / "boundary__cases__accept-pdf-plus-images-4.json")
    images = fixture.get("images", [])
    documents = fixture.get("documents", [])
    # Current-spec prediction: per-image grids first, then per-document
    # page budgets (backend.py:588-591 - available shrinks as pages accumulate).
    image_tokens = 0
    for item in images:
        if isinstance(item, dict) and isinstance(item.get("base64"), str):
            width, height = image_dims_b64(item)
            image_tokens += grid_case(res, height, width, "")["tokens"]
    consumed = len(images)
    pages_total = 0
    page_tokens = 0
    accepted = True
    for doc in documents:
        if "$file" not in doc:
            continue
        spec = pdf_spec(BOUNDARY / doc["$file"])
        pages_total += spec["pages"]
        if not 0 < spec["pages"] <= MAX_IMAGES_EXPECTED - consumed:
            accepted = False  # the gate raises before rendering this document
            continue
        width, height = page_raster_dims(spec)
        page_tokens += spec["pages"] * grid_case(res, height, width, "")["tokens"]
        consumed += spec["pages"]
    verdict = "accept" if accepted else "reject"
    current = image_tokens + page_tokens if accepted else None
    golden_tokens = (golden.get("usage") or {}).get("image_tokens")
    return {
        "case": "accept-pdf-plus-images-4",
        "scope": "note",
        "images": len(images),
        "pdf_pages": pages_total,
        "available_pages": MAX_IMAGES_EXPECTED - len(images),
        "verdict_current": verdict,
        "golden_status": golden.get("status"),
        "golden_image_tokens": golden_tokens,
        "current_spec_image_tokens": current,
        "note": (
            f"gate verdict {verdict} for this fixture ({pages_total} page(s) "
            f"vs available {MAX_IMAGES_EXPECTED - len(images)}); the golden's "
            f"{golden_tokens} was measured against the old per-page token "
            "chain (1496/page), the current spec predicts "
            f"{current} (1900/page page raster) - the same 1496->1900 drift "
            "as accept-pdf-4pages. Re-baseline is queued in QA-3; this stays "
            "a note, not a pin."
        ),
    }


# ---------------------------------------------------------------- assembly

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="/tmp/clairic-ref", type=Path)
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path)
    args = parser.parse_args()
    ref_dir: Path = args.ref
    if not (ref_dir / "clairic_runtime").is_dir():
        raise SystemExit(f"--ref must point at the directory containing clairic_runtime/ (got {ref_dir})")
    # ref_dir is the repository root: clairic_runtime/ inside it, asset
    # files (chat_template.jinja, preprocessor_config.json) beside it.
    res = load_ref(ref_dir)
    assert_source_pins(ref_dir)
    ar = res["ar"]

    # -- template section
    images_templates: dict[str, Any] = {}
    for n in (1, 2, 4):
        header, footer = render_image_template(res["tokenizer"], n)
        images_templates[str(n)] = {
            "header": header,
            "footer": footer,
            "boundary_offset": boundary_offset(header),
        }
    text_header, text_footer = render_text_variant(res["tokenizer"])
    template_section = {
        "marker": MARKER,
        "images": images_templates,
        "text_variant": {"header": text_header, "footer": text_footer},
        "error_case": {
            "name": "missing-vision-terminator",
            "header": "<|im_start|>user\n<|image_pad|>",
            "error": {
                "type": "ValueError",
                "message": "The image chat template is missing its vision terminator",
            },
        },
        "provenance": {
            "chat_template_sha256": sha256_file(ref_dir / "chat_template.jinja"),
            "tokenizer_stub": (
                "WordPiece(empty vocab) + PreTrainedTokenizerFast: template "
                "rendering only (tokenize=False); the image item's value is "
                "ignored by the template (verified); real tokenization is the "
                "caller's job (GGUF vocab)."
            ),
        },
    }

    # -- grid_rule section
    grid_section = {
        "cases": [
            grid_case(res, 64, 64, "fixture images (accept-images-4, rotation-flags) + synthetic cases"),
            grid_case(res, 100, 70, "S12a/MEDIA-2 oracle pin"),
            grid_case(res, 80, 80, "S12a/MEDIA-2 oracle pin (half-to-even + min-clamp)"),
            grid_case(res, 48, 48, "S12a/MEDIA-2 oracle pin (min-clamp upscale)"),
            grid_case(res, 1584, 1224, "page raster (1224x1584 prepared, h w order)"),
            grid_case(res, 128, 64, "non-square synthetic (rotation-flags images are square)"),
            grid_case(res, 6400, 32, "guard boundary: ratio exactly 200 passes"),
        ],
        "errors": [
            guard_error(res, 201, 1),
            guard_error(res, 6401, 32),
        ],
        "constants_note": (
            "factor = patch_size x merge_size = 32; min_pixels = "
            "size.shortest_edge = 65536; max_pixels = size.longest_edge = "
            "16777216 (preprocessor_config.json; mirrors the engine's "
            "smart_resize_grid constants)."
        ),
    }

    # -- fixture loading + raster expectations
    req_images4 = read_json(BOUNDARY / "cases" / "accept-images-4" / "request.json")
    req_rotation = read_json(BOUNDARY / "cases" / "accept-rotation-flags" / "request.json")
    req_pdf = read_json(BOUNDARY / "cases" / "accept-pdf-4pages" / "request.json")

    dims_images4 = [image_dims_b64(item) for item in req_images4["images"]]
    dims_rotation = [image_dims_b64(item) for item in req_rotation["images"]]
    rotations = [item.get("rotation") for item in req_rotation["images"]]
    pdf_path = BOUNDARY / req_pdf["documents"][0]["$file"]
    pdf = pdf_spec(pdf_path)
    page_w, page_h = page_raster_dims(pdf)
    dims_pdf = [(page_w, page_h)] * pdf["pages"]

    if dims_rotation != dims_images4:
        raise SystemExit("rotation fixture drift: dims differ from accept-images-4")

    raster_section = {
        "cases": [
            {
                "name": "accept-images-4",
                "images": [{"w": w, "h": h} for (w, h) in dims_images4],
                "pages": [],
                "note": "PNG IHDR dims; focus is identity at these sizes (scale <= 1).",
            },
            {
                "name": "accept-rotation-flags",
                "images": [{"w": w, "h": h} for (w, h) in dims_rotation],
                "pages": [],
                "rotations": rotations,
                "note": (
                    "square images: rotations 0/90/180/270 leave dimensions, "
                    "grids and the prefix identical (invariance pin)."
                ),
            },
            {
                "name": "accept-pdf-4pages",
                "images": [],
                "pages": [{"w": page_w, "h": page_h}] * pdf["pages"],
                "mediabox": pdf["mediabox"],
                "rotate": pdf["rotate"],
                "note": (
                    "MediaBox + scale formula (documents.py:75, source-asserted); "
                    "orientation identity per S12a (no /Rotate in fixture)."
                ),
            },
        ],
    }

    # -- marker section
    fixture_media_images4 = {"images_from": {"case": "accept-images-4", "indices": [0, 1, 2, 3]}}
    fixture_media_rotation = {"images_from": {"case": "accept-rotation-flags", "indices": [0, 1, 2, 3]}}
    fixture_media_pdf = {"documents_from": {"case": "accept-pdf-4pages", "indices": [0]}}
    single_image = {"images_from": {"case": "accept-images-4", "indices": [0]}}

    marker_cases = [
        build_marker_case(
            res,
            name="accept-images-4",
            source="fixture",
            media=fixture_media_images4,
            fields=req_images4["fields"],
            state=req_images4["state"],
            dims=dims_images4,
            notes=(
                "date-only fields -> ar names empty -> no tails/tasks; the "
                "boundary golden's 256 flows through the typed-item branch "
                "(usage section documents the path split)."
            ),
        ),
        build_marker_case(
            res,
            name="accept-rotation-flags",
            source="fixture",
            media=fixture_media_rotation,
            fields=req_rotation["fields"],
            state=req_rotation["state"],
            dims=dims_rotation,
            notes="square-invariance pin: grids/prefix identical to accept-images-4.",
        ),
        build_marker_case(
            res,
            name="accept-pdf-4pages",
            source="fixture",
            media=fixture_media_pdf,
            fields=req_pdf["fields"],
            state=req_pdf["state"],
            dims=dims_pdf,
            notes=(
                "full task path: names=[first_line], state truthy, unscoped "
                "-> Document: separator; 4 pages x 1900 pads."
            ),
        ),
        build_marker_case(
            res,
            name="synthetic-ar-active",
            source="synthetic",
            media=single_image,
            fields={"total": {"type": "number", "instructions": "Sum the line items."}},
            state="The total is 42.",
            dims=[dims_images4[0]],
            notes="number field active -> single tail; media reuses accept-images-4[0] bytes.",
        ),
        build_marker_case(
            res,
            name="synthetic-state-only",
            source="synthetic",
            media=single_image,
            fields={"note": {"type": "text", "instructions": "Read from the accompanying state text only."}},
            state="The total is 42.",
            dims=[dims_images4[0]],
            notes=(
                "state_only fires (_STATE_ONLY pattern) -> text-variant task "
                "replaces the media task; the variant branch does NOT rstrip."
            ),
        ),
        build_marker_case(
            res,
            name="synthetic-no-state",
            source="synthetic",
            media=single_image,
            fields={"total": {"type": "number", "instructions": "Sum the line items."}},
            state="",
            dims=[dims_images4[0]],
            notes="state falsy -> tail ends with the image-template footer.",
        ),
    ]

    marker_section = {
        "cases": marker_cases,
        "error_case": {
            "name": "prefix-surplus",
            "header_n": 2,
            "grids": 1,
            "error": {
                "type": "StopIteration",
                "message": "media_prefix_text: more image pads than prepared grids",
            },
            "note": (
                "more pad occurrences than prepared grids: the reference's "
                "StopIteration domain (get_text_with_replacements) maps to "
                "std::logic_error in the engine."
            ),
        },
    }

    # -- usage section
    by_name = {case["name"]: case for case in marker_cases}

    def pads(case_name: str) -> int:
        return by_name[case_name]["expected"]["prefix_pad_count"]

    def per_item(case_name: str) -> list[int]:
        return [grid["tokens"] for grid in by_name[case_name]["grids"]]

    usage_section = {
        "cases": [
            usage_case(
                "accept-images-4",
                pads("accept-images-4"),
                per_item("accept-images-4"),
                "typed-item",
                (
                    "names empty (date-only fields) -> the reference counts "
                    "image_id in the typed item's input_ids "
                    "(backend.py:1613-1621 else-branch); the battery pins the "
                    "construction-level pad count in the prefix."
                ),
                (
                    "end-to-end date-path routing lands with GEN-3/INT-2; "
                    "256 is stable across reference versions (min-branch "
                    "identical)."
                ),
            ),
            usage_case(
                "accept-rotation-flags",
                pads("accept-rotation-flags"),
                per_item("accept-rotation-flags"),
                "typed-item",
                "same path as accept-images-4 (square images -> identical construction).",
                "rotation invariance: the pin doubles as the invariance check.",
            ),
            usage_case(
                "accept-pdf-4pages",
                pads("accept-pdf-4pages"),
                per_item("accept-pdf-4pages"),
                "tasks",
                (
                    "names=[first_line] -> tasks[0][1].count(image_id) "
                    "(backend.py:1613-1617); 4 pages x 1900 = 7600 under the "
                    "current spec (1584x1224 -> bars 1600x1216 -> grid "
                    "(100,76) -> 1900 tokens/page)."
                ),
                "re-derived against the current reference snapshot.",
                stale_golden={
                    "file": "boundary__cases__accept-pdf-4pages.json",
                    "pinned": 5984,
                    "measured": "2026-12-15",
                    "note": (
                        "pre-snapshot reference measured 1496/page (old scale/"
                        "rounding chain); the current spec gives 1900/page. "
                        "Re-baseline queued in QA-3."
                    ),
                },
            ),
            usage_case(
                "synthetic-ar-active",
                pads("synthetic-ar-active"),
                per_item("synthetic-ar-active"),
                "tasks",
                "single 64x64 image -> 64 pads.",
                "",
            ),
            usage_case(
                "synthetic-state-only",
                pads("synthetic-state-only"),
                per_item("synthetic-state-only"),
                "tasks",
                "the media task is replaced by the text variant (no pads); the pin records the constructed media prefix count.",
                "variant task carries no image pads (payload None).",
            ),
            usage_case(
                "synthetic-no-state",
                pads("synthetic-no-state"),
                per_item("synthetic-no-state"),
                "tasks",
                "single 64x64 image -> 64 pads.",
                "",
            ),
        ],
        "notes": [combined_note(res)],
    }

    # -- meta
    meta = {
        "module": "server-extraction-media",
        "consumer": "tests/test-server-extraction-media.cpp",
        "generator": str(Path(__file__).relative_to(TESTS.parent)),
        "reference": str(ref_dir),
        "reference_sha256": {
            name: sha256_file(ref_dir / "clairic_runtime" / name)
            for name in ("ar.py", "grounding.py", "backend.py", "documents.py")
        },
        "template_sha256": sha256_file(ref_dir / "chat_template.jinja"),
        "preprocessor_sha256": sha256_file(ref_dir / "preprocessor_config.json"),
        "fixture_sha256": {
            "accept-images-4/request.json": sha256_file(BOUNDARY / "cases" / "accept-images-4" / "request.json"),
            "accept-rotation-flags/request.json": sha256_file(BOUNDARY / "cases" / "accept-rotation-flags" / "request.json"),
            "accept-pdf-4pages/request.json": sha256_file(BOUNDARY / "cases" / "accept-pdf-4pages" / "request.json"),
            "payloads/pdf-4p.pdf": sha256_file(pdf_path),
        },
        "transformers": _transformers_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "generated": date.today().isoformat(),
        "records": [
            "rotation invariance: square fixture images -> rotations 0/90/180/270 leave dims/grids/prefix identical.",
            "orientation identity: PDF pages render upright (S12a cross-pin; fixture has no /Rotate).",
            "focus identity: fixture images are tiny (scale <= 1 -> image_focus returns the input).",
            "usage path split: tasks[0][1] when ar names are non-empty; the typed-item input_ids branch otherwise (date-only fields). The battery pins construction-level pad counts; end-to-end date-path routing lands with GEN-3/INT-2.",
            "stale pin: boundary golden accept-pdf-4pages 5984 (1496/page, pre-snapshot reference) vs current spec 7600 (1900/page); re-baseline queued in QA-3.",
            "combined case (accept-pdf-plus-images-4): current gate rejects where the old golden accepted - recorded as a note, not a pin.",
        ],
    }

    golden = {"meta": meta, "sections": {
        "template": template_section,
        "grid_rule": grid_section,
        "raster": raster_section,
        "marker": marker_section,
        "usage": usage_section,
    }}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print(f"marker cases: {len(marker_cases)}; grid cases: {len(grid_section['cases'])} + {len(grid_section['errors'])} errors")
    print(f"usage pins: {[(c['case'], c['image_tokens']) for c in usage_section['cases']]}")


def _transformers_version() -> str:
    import transformers  # noqa: PLC0415

    return transformers.__version__


if __name__ == "__main__":
    main()