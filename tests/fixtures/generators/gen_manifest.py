"""Assembles fixtures/manifest.json by scanning the fixture tree.

Derives per-fixture field types from request.json field specs, joins in the
doc style / kind / expectation notes, verifies every referenced payload file
exists, and asserts all 13 paladin field types (plan G3) are covered.

Run: python3 generators/gen_manifest.py   (from the fixtures/ root)
"""

from __future__ import annotations

import json
from pathlib import Path

from common import FIXTURES

COVERAGE_TYPES = (
    # head-read
    "date", "time", "datetime", "duration", "compute", "estimate", "forecast", "date-lists",
    # generative
    "text", "number", "boolean", "enum", "object",
)

DOC_STYLES = {
    "invoice-basic": "invoice",
    "invoice-compute": "invoice",
    "receipt-text": "receipt text-state",
    "financial-statement": "financial statement",
    "schedule": "schedule",
    "table-pipe": "table (pipe-delimited)",
    "table-html": "table (HTML)",
    "table-aligned": "table (aligned columns)",
    "all-types-13": "operations report (all 13 types)",
}

RECEIPT_STYLES = {
    "case-01-grocery": "receipt",
    "case-02-invoice": "invoice receipt",
    "case-03-jpeg": "receipt (JPEG)",
    "case-04-fuel": "fuel receipt (WebP)",
    "case-05-rotation": "receipt (rotation flag 90)",
    "case-06-table": "table receipt",
    "case-07-payments": "receipt (split payments, source_only list)",
}

PR = "llama.cpp PR #33729"
HF = "HF Cloudflare/clairic-flash"


def field_types(fields: dict) -> list[str]:
    seen: list[str] = []
    for spec in fields.values():
        t = spec["type"]
        if t == "list":
            items = spec["items"]
            it = items["type"] if isinstance(items, dict) else items
            t = "date-lists" if it == "date" else ("object" if it == "object" else it)
        if t not in seen:
            seen.append(t)
    return seen


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    fixtures: list[dict] = []
    coverage: dict[str, list[str]] = {t: [] for t in COVERAGE_TYPES}

    def add(fid: str, kind: str, doc_style: str, request: dict | None, expected: dict | None, extra: dict | None = None) -> None:
        entry: dict = {"id": fid, "path": fid, "kind": kind, "doc_style": doc_style}
        if request is not None:
            types = field_types(request.get("fields", {}))
            entry["field_types"] = types
            for t in types:
                if t in coverage:
                    coverage[t].append(fid)
        if expected is not None:
            entry["expected"] = expected.get("expect")
            if "ground_truth" in expected:
                entry["expected"] = {"request": expected["expect"].get("request"), "answers": "golden pending oracle", "ground_truth": "derivable"}
            elif expected.get("expect", {}).get("request") == "reject":
                entry["expected"] = "reject expected: " + str(expected["expect"].get("error_code", "validation_error"))
        if extra:
            entry.update(extra)
        fixtures.append(entry)

    # ---- seed cases
    seed = FIXTURES / "seed-pr33729"
    parse_req = load(seed / "case-parse" / "request.json")
    parse_exp = load(seed / "case-parse" / "expected.json")
    add("seed-pr33729/case-parse", "seed", "synthetic (PR test body)", parse_req, parse_exp,
        extra={"expect_kind": "pr-validated structure", "source": PR})
    inv_exp = load(seed / "case-invalid" / "expected.json")
    add("seed-pr33729/case-invalid", "seed", "synthetic (PR test bodies)", None, inv_exp,
        extra={"expect_kind": f"reject expected ({inv_exp['n_cases']} bodies)", "source": PR,
               "cases": "cases.json", "n_cases": inv_exp["n_cases"]})
    ans_req = load(seed / "case-answers" / "request.json")
    ans_exp = load(seed / "case-answers" / "expected.json")
    add("seed-pr33729/case-answers", "seed", "synthetic (PR test body)", ans_req, ans_exp,
        extra={"expect_kind": "pr-validated deterministic answers", "source": PR, "rows": "rows.json"})

    # ---- field fixtures
    for case_dir in sorted((FIXTURES / "fields").iterdir()):
        if not case_dir.is_dir():
            continue
        name = case_dir.name
        request = load(case_dir / "request.json")
        expected = load(case_dir / "expected.json")
        add(f"fields/{name}", "field", DOC_STYLES.get(name, name), request, expected,
            extra={"source": f"{HF} + {PR}"})

    # ---- receipt fixtures
    for case_dir in sorted((FIXTURES / "receipts").iterdir()):
        if not case_dir.is_dir():
            continue
        name = case_dir.name
        request = load(case_dir / "request.json")
        expected = load(case_dir / "expected.json")
        image_files = [i["file"] for i in ([expected.get("image", {})] if expected.get("image") else [])]
        assert image_files and (case_dir / image_files[0]).exists(), f"missing image for {name}"
        add(f"receipts/{name}", "receipt-image", RECEIPT_STYLES.get(name, name), request, expected,
            extra={
                "source": f"{HF} (embedded images) + {PR}",
                "image": expected["image"],
                "rotation_flag": expected.get("rotation_flag", 0),
            })

    # ---- boundary cases
    for case_dir in sorted((FIXTURES / "boundary" / "cases").iterdir()):
        if not case_dir.is_dir():
            continue
        name = case_dir.name
        request = load(case_dir / "request.json")
        expected = load(case_dir / "expected.json")
        for media in list(request.get("images", [])) + list(request.get("documents", [])):
            if isinstance(media, dict) and "$file" in media:
                target = FIXTURES / "boundary" / media["$file"]
                assert target.exists(), f"{name}: missing payload {media['$file']}"
        add(f"boundary/cases/{name}", "boundary", "-", request, expected,
            extra={"source": ", ".join(expected.get("contract_sources", []))})

    # ---- coverage assertions
    gaps = [t for t, ids in coverage.items() if not ids]
    assert not gaps, f"field types without fixtures: {gaps}"

    manifest = {
        "corpus": "paladin golden-fixture inputs",
        "purpose": (
            "Input corpus for the paladin parity harness: request bodies, media payloads and "
            "expected values. Golden model outputs are deferred by the operator; entries marked "
            "'golden pending oracle' carry only deterministically derivable ground truth."
        ),
        "generated": "2026-12-15",
        "tooling": {
            "python": "3.10.13",
            "image_render": "Pillow 12.3.0, DejaVu fonts (/usr/share/fonts/truetype/dejavu)",
            "pdf": "handcrafted writer in generators/gen_pdfs.py (no PDF library available); validated with pdfinfo/pdftotext",
            "generators": [
                "generators/common.py",
                "generators/gen_receipts.py",
                "generators/gen_pdfs.py",
                "generators/gen_boundaries.py",
                "generators/gen_fields.py",
                "generators/gen_manifest.py",
            ],
        },
        "conventions": {
            "$file": (
                "A request image/document object may carry \"$file\": \"<path relative to the "
                "fixtures root>\" instead of inline base64 (used for multi-MiB payloads so the "
                "JSON stays small). The harness loader expands it to {content_type, base64} "
                "(or a data URI) before sending."
            ),
            "golden pending oracle": (
                "Answers that depend on the model are not frozen yet; expected.json ground_truth "
                "lists only values the fixture determines by construction (render parameters, "
                "verbatim state literals, PR-validated rows)."
            ),
            "reject": (
                "expected.json expect.request == 'reject' with error_code/error_message copied "
                "from the reference contract; paladin answers HTTP 400."
            ),
        },
        "contract_sources": [
            f"{HF}: clairic_runtime/{'api, embedded, documents, contracts, clair_schema, lists, backend'}.py, README.md",
            f"{PR}: tests/test-server-component.cpp, tools/server/server-extraction.{{h,cpp}}, src/llama-ext.h",
            "the paladin design notes (read-only)",
        ],
        "constants": {
            "MAX_IMAGES": 4,
            "MAX_IMAGE_BYTES": 4 * 1024 * 1024,
            "MAX_IMAGES_BYTES": 8 * 1024 * 1024,
            "MAX_PIXELS": 16_000_000,
            "MAX_LIST_ITEMS": 32,
            "MAX_DECIMALS": 6,
            "MAX_FORECAST_HORIZON": 64,
            "MAX_GRID_STEPS": 1_000_000,
            "rotation_values": [0, 90, 180, 270],
        },
        "coverage_field_types": coverage,
        "fixtures": fixtures,
    }
    out = FIXTURES / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"manifest.json: {len(fixtures)} fixtures, coverage gaps: {gaps}")
    for t in COVERAGE_TYPES:
        print(f"  {t}: {len(coverage[t])}")


if __name__ == "__main__":
    main()