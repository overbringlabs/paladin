"""Builds the boundary-case corpus under fixtures/boundary/.

Payloads (fixtures/boundary/payloads/):
  pad-4mib.png        case-01 receipt padded with a tEXt chunk to exactly
                      4,194,304 decoded bytes (== MAX_IMAGE_BYTES)
  pad-4mib-plus.png   same, 4,194,307 bytes (> MAX_IMAGE_BYTES)
  tiny.png            64x64 solid grey, a few hundred bytes
  pixels-ok.png       4000x4000 = 16,000,000 px (== MAX_PIXELS)
  pixels-over.png     4000x4001 = 16,004,000 px (> MAX_PIXELS)
  pdf-*.pdf           from gen_pdfs.py

Cases (fixtures/boundary/cases/<id>/): request.json + expected.json.
request.json may reference payload files with {"$file": "<path rel. to
fixtures root>"} in place of inline base64; the harness loader expands such
objects into {content_type, base64} (or a data URI) before sending.

Contract sources: HF Cloudflare/clairic-flash clairic_runtime/{embedded,
documents,api,contracts,clair_schema}.py; llama.cpp PR #33729
tests/test-server-component.cpp + tools/server/server-extraction.cpp.

Run: python3 generators/gen_boundaries.py   (from the fixtures/ root)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from common import (
    FIXTURES,
    MAX_IMAGE_BYTES,
    MAX_IMAGES_BYTES,
    MAX_PIXELS,
    pad_png_to,
    solid_png,
    to_inline_image,
    write_json,
)

CASES = FIXTURES / "boundary" / "cases"
PAYLOADS = FIXTURES / "boundary" / "payloads"

TINY = "payloads/tiny.png"
PAD4 = "payloads/pad-4mib.png"
PAD4P = "payloads/pad-4mib-plus.png"
PIX_OK = "payloads/pixels-ok.png"
PIX_OVER = "payloads/pixels-over.png"
PDF = lambda n: f"payloads/pdf-{n}.pdf"  # noqa: E731

RECEIPT_FIELDS = {
    "merchant": {"type": "text", "instructions": "The merchant name."},
    "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
}
RECEIPT_TRUTH = {"merchant": "Fresh & Co Grocers", "total": 7.45}

EMB = "clairic_runtime/embedded.py"
DOC = "clairic_runtime/documents.py"
API = "clairic_runtime/api.py"
CON = "clairic_runtime/contracts.py"
SCH = "clairic_runtime/clair_schema.py"
PR = "llama.cpp PR #33729 tools/server/server-extraction.cpp"

def img_file(rel: str, mime: str = "image/png", rotation: int | None = None) -> dict:
    obj = {"content_type": mime, "$file": rel}
    if rotation is not None:
        obj["rotation"] = rotation
    return obj


def img_inline(data: bytes, mime: str = "image/png", rotation: int | None = None) -> dict:
    obj = to_inline_image(mime, data)
    if rotation is not None:
        obj["rotation"] = rotation
    return obj


def doc_file(rel: str) -> dict:
    return {"content_type": "application/pdf", "$file": rel}


def reject(code: str, message: str, sources: list[str], note: str = "") -> dict:
    exp = {
        "expect": {"request": "reject", "http_status": 400, "error_code": code, "error_message": message},
        "contract_sources": sources,
    }
    if note:
        exp["note"] = note
    return exp


def accept(sources: list[str], truth: dict | None = None, basis: str = "", note: str = "") -> dict:
    exp = {"expect": {"request": "accept", "answers": "golden pending oracle"}, "contract_sources": sources}
    if truth is not None:
        exp["ground_truth"] = truth
        exp["basis"] = basis
    if note:
        exp["note"] = note
    return exp


# (id, request, expectation)
CASES_DEF: list[tuple[str, dict, dict]] = []


def case(cid: str, request: dict, expect: dict) -> None:
    CASES_DEF.append((cid, request, expect))


# ------------------------------------------------------------- accept: media


case(
    "accept-images-4",
    {
        "state": "text",
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)))] * 4,
        "fields": {"when": {"type": "date"}},
    },
    accept([EMB, API], note="Four images is exactly MAX_IMAGES; the count limit rejects only > 4."),
)

case(
    "accept-image-exact-4mib",
    {
        "state": "Read the attached receipt image.",
        "images": [img_file(PAD4)],
        "fields": RECEIPT_FIELDS,
    },
    accept(
        [EMB],
        truth=dict(RECEIPT_TRUTH),
        basis=(
            "pad-4mib.png is the case-01-grocery receipt padded with an invisible "
            "tEXt chunk to exactly 4,194,304 decoded bytes; the visible pixels are "
            "unchanged, so the ground truth is the case-01 render."
        ),
        note="Decoded size == MAX_IMAGE_BYTES passes: the per-image limit rejects only > 4 MiB.",
    ),
)

case(
    "accept-combined-exact-8mib",
    {
        "state": "Read the attached receipt image.",
        "images": [img_file(PAD4), img_file(PAD4)],
        "fields": RECEIPT_FIELDS,
    },
    accept(
        [EMB],
        truth=dict(RECEIPT_TRUTH),
        basis="Both images are the case-01 receipt padded to 4 MiB; visible content unchanged.",
        note="Combined decoded size == 2 x 4 MiB == MAX_IMAGES_BYTES passes: the aggregate limit rejects only > 8 MiB.",
    ),
)

case(
    "accept-pixels-16m",
    {"state": "text", "images": [img_file(PIX_OK)], "fields": {"when": {"type": "date"}}},
    accept(
        [EMB],
        note=(
            f"4000x4000 = {4000 * 4000:,} pixels == MAX_PIXELS; the strict raster "
            "check rejects only width*height > 16,000,000."
        ),
    ),
)

case(
    "accept-pdf-4pages",
    {
        "state": "Read the attached document.",
        "documents": [doc_file(PDF("4p"))],
        "fields": {"first_line": {"type": "text", "instructions": "The text printed on the first page."}},
    },
    accept(
        [DOC],
        truth={"first_line": "Fixture PDF page 1 of 4"},
        basis="gen_pdfs.py draws exactly this string on page 1 of pdf-4p.pdf.",
        note="Four rendered pages is exactly MAX_IMAGES; pages and images share the limit.",
    ),
)

case(
    "accept-pdf-plus-images-4",
    {
        "state": "Read the attached document.",
        "documents": [doc_file(PDF("2p"))],
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)))] * 2,
        "fields": {"first_line": {"type": "text", "instructions": "The text printed on the first page."}},
    },
    accept(
        [DOC],
        truth={"first_line": "Fixture PDF page 1 of 2"},
        basis="gen_pdfs.py draws exactly this string on page 1 of pdf-2p.pdf.",
        note="2 rendered pages + 2 images == 4: the shared limit counts pages and images together.",
    ),
)

case(
    "accept-data-uri-string",
    {
        "state": "text",
        "images": ["data:image/png;base64," + base64.b64encode(solid_png(64, 64, (230, 230, 230))).decode()],
        "fields": {"when": {"type": "date"}},
    },
    accept([EMB], note="ClairImage accepts the strict data-URI string form as well as the object form."),
)

# ------------------------------------------------------------- accept: flags


case(
    "accept-rotation-flags",
    {
        "state": "text",
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)), rotation=r) for r in (0, 90, 180, 270)],
        "fields": {"when": {"type": "date"}},
    },
    accept(
        [API],
        note="rotation accepts exactly 0, 90, 180, 270 (clockwise degrees after EXIF orientation).",
    ),
)

case(
    "accept-reference-date",
    {
        "state": "The contract was signed three days before the reference date.",
        "reference_date": "2026-12-15",
        "fields": {"signed": {"type": "date", "instructions": "The day the contract was signed."}},
    },
    accept(
        [API, SCH],
        truth={"signed": "2026-12-12"},
        basis="2026-12-15 minus three days is 2026-12-12; reference_date is the ISO anchor for relative date instructions.",
    ),
)

case(
    "accept-source-only",
    {
        "state": (
            "Invoice 2026-1183 issued 2026-11-28 at 14:05. "
            "Amount due 404.60 EUR. Payments received: 200.00, 204.60."
        ),
        "fields": {
            "amount": {"type": "number", "source_only": True, "decimals": 2, "instructions": "The amount due."},
            "issued": {"type": "date", "source_only": True, "instructions": "The issue date."},
            "issued_time": {"type": "time", "source_only": True, "instructions": "The printed time."},
            "payments": {"type": "list", "items": "number", "source_only": True, "max_items": 4, "instructions": "Every payment received, in printed order."},
        },
    },
    accept(
        [CON],
        truth={"amount": 404.60, "issued": "2026-11-28", "issued_time": "14:05:00", "payments": [200.00, 204.60]},
        basis=(
            "source_only selects literal printed values (README: 'source_only: true "
            "selects literal printed numbers, dates, times, datetimes, or number/date "
            "lists'), so every expected value is verbatim in the state."
        ),
        note="contracts.py allows source_only on number, date, time, datetime and number/date lists.",
    ),
)

case(
    "accept-knowledge",
    {
        "state": "A short note about European capitals.",
        "fields": {
            "capital": {"type": "text", "knowledge": True, "instructions": "The capital of France."},
            "population": {"type": "number", "knowledge": True, "instructions": "The population of Paris, in millions."},
            "neighbors": {"type": "list", "items": "text", "knowledge": True, "max_items": 5, "instructions": "Countries sharing a land border with France."},
        },
    },
    accept(
        [CON],
        truth={"capital": "Paris"},
        basis="Universal geographic knowledge; population and neighbor list stay with the oracle.",
        note="knowledge: true permits knowledge answers for text, numbers, and supported list children (README).",
    ),
)

case(
    "accept-schema-limits",
    {
        "state": "text",
        "fields": {
            "n6": {"type": "number", "decimals": 6},
            "h64": {"type": "forecast", "min": 0, "max": 10, "horizon": 64, "interval": "day"},
            "m32": {"type": "list", "items": "date", "max_items": 32},
            "m0": {"type": "list", "items": "date", "max_items": 0},
            "t1": {"type": "date", "null_threshold": 1.0},
            "logest": {"type": "estimate", "min": 1, "max": 1000000, "scale": "log"},
            "dateest": {"type": "estimate", "min": "2026-01-01", "max": "2027-01-01"},
        },
    },
    accept(
        [SCH, CON],
        note=(
            "Boundary-valid specs: decimals == MAX_DECIMALS (6), horizon == "
            "MAX_FORECAST_HORIZON (64), max_items == MAX_LIST_ITEMS (32), max_items 0, "
            "null_threshold == 1.0 (limit is 0 < t <= 1), log scale with min > 0, "
            "date estimate with ISO bounds."
        ),
    ),
)

# ------------------------------------------------------------- reject: media


case(
    "reject-images-5",
    {
        "state": "text",
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)))] * 5,
        "fields": {"when": {"type": "date"}},
    },
    reject("too_many_images", "request exceeds the image count limit", [EMB, API]),
)

case(
    "reject-image-over-4mib",
    {
        "state": "text",
        "images": [img_file(PAD4P)],
        "fields": {"when": {"type": "date"}},
    },
    reject(
        "image_too_large",
        "image exceeds the decoded byte limit",
        [EMB],
        note="pad-4mib-plus.png decodes to 4,194,307 bytes > MAX_IMAGE_BYTES (4,194,304).",
    ),
)

case(
    "reject-combined-over-8mib",
    {
        "state": "text",
        "images": [img_file(PAD4)] * 3,
        "fields": {"when": {"type": "date"}},
    },
    reject(
        "images_too_large",
        "images exceed the aggregate decoded byte limit",
        [EMB],
        note=(
            "Each image is exactly 4 MiB (per-image check passes) but three of them "
            "sum to 12 MiB > MAX_IMAGES_BYTES (8 MiB)."
        ),
    ),
)

case(
    "reject-pixels-over",
    {"state": "text", "images": [img_file(PIX_OVER)], "fields": {"when": {"type": "date"}}},
    reject(
        "invalid_image",
        "image dimensions are too large",
        [EMB],
        note="4000x4001 = 16,004,000 px > MAX_PIXELS (16,000,000).",
    ),
)

# ------------------------------------------------------------- reject: rotation


case(
    "reject-rotation-45",
    {
        "state": "text",
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)), rotation=45)],
        "fields": {"when": {"type": "date"}},
    },
    reject("invalid_image", "rotation must be 0, 90, 180 or 270 clockwise degrees", [API]),
)

case(
    "reject-rotation-string",
    {
        "state": "text",
        "images": [{"content_type": "image/png", "base64": base64.b64encode(solid_png(64, 64)).decode(), "rotation": "90"}],
        "fields": {"when": {"type": "date"}},
    },
    reject("invalid_image", "rotation must be 0, 90, 180 or 270 clockwise degrees", [API], note="rotation must be an int, not a string."),
)

case(
    "reject-rotation-float",
    {
        "state": "text",
        "images": [{"content_type": "image/png", "base64": base64.b64encode(solid_png(64, 64)).decode(), "rotation": 90.5}],
        "fields": {"when": {"type": "date"}},
    },
    reject("invalid_image", "rotation must be 0, 90, 180 or 270 clockwise degrees", [API], note="rotation must be an int, not a float."),
)

# ------------------------------------------------------------- reject: embedded-only


case(
    "reject-remote-url",
    {
        "state": "text",
        "images": ["https://example.com/receipt.png"],
        "fields": {"when": {"type": "date"}},
    },
    reject(
        "invalid_image",
        "image must be an embedded base64 data URI",
        [EMB, API],
        note="Remote media URLs are not accepted (README); a bare URL string is not a data URI.",
    ),
)

case(
    "reject-data-uri-gif",
    {
        "state": "text",
        "images": ["data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw=="],
        "fields": {"when": {"type": "date"}},
    },
    reject("invalid_image", "image must be an embedded base64 data URI", [EMB], note="The strict data-URI regex admits only image/png, image/jpeg, image/webp."),
)

case(
    "reject-content-type-gif",
    {
        "state": "text",
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)), "image/gif")],
        "fields": {"when": {"type": "date"}},
    },
    reject("invalid_image", "image content type is not supported", [EMB], note="Object form with an unsupported content type."),
)

case(
    "reject-bad-base64",
    {
        "state": "text",
        "images": [{"content_type": "image/png", "base64": "not!!base64"}],
        "fields": {"when": {"type": "date"}},
    },
    reject("invalid_image", "image base64 is malformed", [EMB]),
)

case(
    "reject-empty-payload",
    {
        "state": "text",
        "images": [{"content_type": "image/png", "base64": ""}],
        "fields": {"when": {"type": "date"}},
    },
    reject("invalid_image", "image payload is empty", [EMB]),
)

case(
    "reject-type-mismatch",
    {
        "state": "text",
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)), "image/jpeg")],
        "fields": {"when": {"type": "date"}},
    },
    reject(
        "invalid_image",
        "image payload does not match its content type",
        [EMB],
        note="PNG bytes labelled image/jpeg: strict mode verifies the full raster against the declared format.",
    ),
)

# ------------------------------------------------------------- reject: documents


case(
    "reject-pdf-pages-5",
    {
        "state": "Read the attached document.",
        "documents": [doc_file(PDF("3p")), doc_file(PDF("2p"))],
        "fields": {"first_line": {"type": "text"}},
    },
    reject(
        "validation_error",
        "PDF pages and images together must not exceed 4",
        [DOC],
        note="3 + 2 rendered pages > MAX_IMAGES; enforced at request encoding (documents.render), paladin must answer 400.",
    ),
)

case(
    "reject-pdf-plus-images-5",
    {
        "state": "Read the attached document.",
        "documents": [doc_file(PDF("2p"))],
        "images": [img_inline(solid_png(64, 64, (230, 230, 230)))] * 3,
        "fields": {"first_line": {"type": "text"}},
    },
    reject(
        "validation_error",
        "PDF pages and images together must not exceed 4",
        [DOC],
        note="2 pages + 3 images = 5 > MAX_IMAGES.",
    ),
)

case(
    "reject-pdf-over-4mib",
    {
        "state": "Read the attached document.",
        "documents": [doc_file(PDF("over-4mib"))],
        "fields": {"first_line": {"type": "text"}},
    },
    reject(
        "validation_error",
        "document must be a PDF within the decoded byte limit",
        [DOC],
        note="pdf-over-4mib.pdf decodes to 4,500,613 bytes > MAX_IMAGE_BYTES (4 MiB per document too).",
    ),
)

case(
    "reject-documents-5",
    {
        "state": "text",
        "documents": [doc_file(PDF("1p"))] * 5,
        "fields": {"first_line": {"type": "text"}},
    },
    reject(
        "validation_error",
        "List should have at most 4 items, not 5",
        [API, DOC],
        note="PredictRequest.documents has pydantic max_length=MAX_IMAGES.",
    ),
)

case(
    "reject-document-not-pdf",
    {
        "state": "text",
        "documents": [img_inline(solid_png(64, 64, (230, 230, 230)))],
        "fields": {"first_line": {"type": "text"}},
    },
    reject("validation_error", "document content type must be application/pdf", [DOC]),
)

# ------------------------------------------------------------- reject: flags/specs


case(
    "reject-source-only-threshold",
    {
        "state": "text",
        "fields": {"amount": {"type": "number", "source_only": True, "null_threshold": 0.5}},
    },
    reject("validation_error", "field amount: source_only does not support typed null_threshold", [CON]),
)

case(
    "reject-source-only-knowledge",
    {
        "state": "text",
        "fields": {"amount": {"type": "number", "source_only": True, "knowledge": True}},
    },
    reject("validation_error", "field amount: source_only cannot permit knowledge answers", [CON]),
)

case(
    "reject-source-only-text-list",
    {
        "state": "text",
        "fields": {"names": {"type": "list", "items": "text", "source_only": True}},
    },
    reject("validation_error", "field names: source_only lists require date or number items", [CON]),
)

case(
    "reject-knowledge-on-date",
    {
        "state": "text",
        "fields": {"when": {"type": "date", "knowledge": True}},
    },
    reject("validation_error", "field when: unknown options ['knowledge']", [CON], note="knowledge is allowed on text, number and list specs only."),
)

case(
    "reject-null-threshold-zero",
    {
        "state": "text",
        "fields": {"when": {"type": "date", "null_threshold": 0}},
    },
    reject("validation_error", "field when needs null_threshold in (0, 1]", [SCH]),
)

case(
    "reject-step-larger-than-range",
    {
        "state": "text",
        "fields": {"pick": {"type": "estimate", "min": 0, "max": 1, "step": 2}},
    },
    reject("validation_error", "estimate pick: step 2 is larger than the range 0 to 1", [SCH]),
)

case(
    "reject-grid-steps",
    {
        "state": "text",
        "fields": {"pick": {"type": "estimate", "min": 0, "max": 1000000, "step": 0.5}},
    },
    reject(
        "validation_error",
        "estimate pick: step 0.5 divides 0 to 1000000 into 2,000,000 steps; the limit is 1,000,000. Use a larger step or omit it",
        [SCH],
        note="MAX_GRID_STEPS = 1,000,000 (clair_schema.py).",
    ),
)

case(
    "reject-enum-empty",
    {
        "state": "text",
        "fields": {"pick": {"type": "enum", "enum": []}},
    },
    reject("validation_error", "field pick: enum must be a nonempty array", [CON]),
)

case(
    "reject-object-child-date",
    {
        "state": "text",
        "fields": {"row": {"type": "object", "properties": {"when": {"type": "date"}}}},
    },
    reject("validation_error", "field row: row properties must be text, number, boolean or enum", [CON]),
)

case(
    "reject-unknown-key",
    {
        "state": "text",
        "fields": {"amount": {"type": "number", "decimal": 2}},
    },
    reject(
        "validation_error",
        "field amount has unknown key 'decimal'; did you mean 'decimals'?",
        [SCH],
        note="check_field_keys rejects misspelled options instead of dropping them.",
    ),
)

case(
    "reject-name-too-long",
    {
        "state": "text",
        "fields": {"a" * 65: {"type": "date"}},
    },
    reject(
        "validation_error",
        f"invalid field name {'a' * 65!r}",
        [SCH],
        note="FIELD_NAME caps names at 64 characters.",
    ),
)

case(
    "reject-compute-not-nullable",
    {
        "state": "text",
        "fields": {"total": {"type": "compute", "nullable": False}},
    },
    reject("validation_error", "field total: a compute field is nullable", [PR], note="PR #33729: compute fields must stay nullable."),
)

case(
    "reject-integer-decimals",
    {
        "state": "text",
        "fields": {"count": {"type": "number", "integer": True, "decimals": 2}},
    },
    reject("validation_error", "field count: an integer field has 0 decimals", [SCH, PR]),
)


def main() -> None:
    # payloads
    PAYLOADS.mkdir(parents=True, exist_ok=True)
    receipt_png = (FIXTURES / "receipts" / "case-01-grocery" / "image.png").read_bytes()
    assert MAX_IMAGE_BYTES == 4 * 1024 * 1024 and MAX_IMAGES_BYTES == 8 * 1024 * 1024
    (PAYLOADS / "pad-4mib.png").write_bytes(pad_png_to(receipt_png, MAX_IMAGE_BYTES))
    (PAYLOADS / "pad-4mib-plus.png").write_bytes(pad_png_to(receipt_png, MAX_IMAGE_BYTES + 3))
    (PAYLOADS / "tiny.png").write_bytes(solid_png(64, 64, (230, 230, 230)))
    (PAYLOADS / "pixels-ok.png").write_bytes(solid_png(4000, 4000, (200, 200, 200)))
    (PAYLOADS / "pixels-over.png").write_bytes(solid_png(4000, 4001, (200, 200, 200)))
    for name in ("pdf-1p.pdf", "pdf-2p.pdf", "pdf-3p.pdf", "pdf-4p.pdf", "pdf-over-4mib.pdf"):
        assert (PAYLOADS / name).exists(), f"run gen_pdfs.py first: missing {name}"

    # cases
    for cid, request, expect in CASES_DEF:
        case_dir = CASES / cid
        write_json(case_dir / "request.json", request)
        write_json(case_dir / "expected.json", {"fixture": f"boundary/cases/{cid}", **expect})
        kind = expect["expect"]["request"]
        print(f"{cid}: {kind}")

    # sanity: every $file target exists and payload sizes are as declared
    for cid, request, _ in CASES_DEF:
        for obj in json.loads(json.dumps(request)).get("images", []) + json.loads(json.dumps(request)).get("documents", []):
            if isinstance(obj, dict) and "$file" in obj:
                target = FIXTURES / "boundary" / obj["$file"]
                assert target.exists(), f"{cid}: missing payload {target}"
    pad = (PAYLOADS / "pad-4mib.png").read_bytes()
    assert len(pad) == MAX_IMAGE_BYTES, len(pad)
    assert (PAYLOADS / "pad-4mib-plus.png").read_bytes().__len__() == MAX_IMAGE_BYTES + 3
    print(f"{len(CASES_DEF)} boundary cases written")


if __name__ == "__main__":
    main()