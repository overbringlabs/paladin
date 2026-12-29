#!/usr/bin/env python3
"""D7 ph3 S11 Cluster C goldens for the documents port.

The reference module (clairic_runtime/documents.py) is the golden oracle for
the parse surface: pydantic 2.14.1 IS available locally, so the
ClairDocument.model_validate corpus runs against the live reference on
python3.10 (the validator never touches pdfium - the pypdfium2 import is
lazy, inside render()).

pypdfium2 is absent locally and the no-download rule forbids installing it:
the render surface (page gate + raster + orient) replays the COMMITTED
oracle record instead - tests/goldens/vision-pdf.json renders/errors/gate
sections, copied verbatim into this golden with their provenance (oracle
venv py3.13.5 / pypdfium2 5.15.2 / PDFium 159.0.8149.0 / libpdfium.so sha256
c76dc0f7...427f9). The generator hard-asserts that the current reference
documents.py sha256 equals the sha the vision-pdf provenance recorded - a
mismatch means the replay sections are stale and must be re-oracled.

Error shape: the reference raises ValueError inside the before-validator;
pydantic v2 wraps it as ValidationError "Value error, <message>" (probed).
The generator records raised=<exception class name> + the BARE message
("Value error, " stripped) - the bare message is what the mtmd validation
surface (DOCUMENT_*) and the serving layer deliver verbatim, and what
tests/test-documents.cpp compares.

Oversized inputs are synthetic-spec driven: {"synthetic": {"total_bytes",
"prefix", "fill_byte"}} - both the generator and the battery build the same
deterministic bytes, so the goldens never carry multi-megabyte strings.
Expected canonical base64 is recorded in full up to 256 chars, else as
length + sha256.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_documents.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/documents.json]

Battery sections:
  - parse: the ClairDocument corpus - valid dict / data-URI (incl.
    IGNORECASE scheme, non-canonical padding re-encode) + every reject
    branch (data-URI miss, dict-exact, ctype, strict b64, magic, size cap,
    boundary accept at exactly MAX_IMAGE_BYTES).
  - render_replay: the vision-pdf.json renders (dims + rgb sha256 per page)
    / errors (message identity) / gate (page-gate arithmetic + messages),
    replayed through the SERVER surface (server_documents::render).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import platform
import string
import sys
from pathlib import Path
from typing import Any

import PIL
import pydantic

HERE = Path(__file__).resolve().parent
GOLDENS = HERE.parent / "goldens"

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.documents (pypdfium2 import is lazy - absent
    locally by design, the parse surface never touches it)."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.documents")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


MINIMAL_PDF = b"%PDF-1.4 minimal\n"

# ---------------------------------------------------------------- synthetic docs

def synthetic_data(spec: dict) -> bytes:
    """The deterministic oversized/boundary fixture: prefix + fill byte to
    total_bytes. Both sides (generator + battery) build these identically."""
    prefix = spec["prefix"].encode()
    return prefix + bytes([spec["fill_byte"]]) * (spec["total_bytes"] - len(prefix))


def resolve_input(case_input: dict) -> Any:
    value = case_input["input"]
    if isinstance(value, dict) and "synthetic" in value:
        return {"content_type": "application/pdf",
                "base64": b64(synthetic_data(value["synthetic"]))}
    return value


# ---------------------------------------------------------------- parse section

def run_parse_case(cd: Any, case_input: dict) -> dict:
    value = resolve_input(case_input)
    try:
        model = cd.ClairDocument.model_validate(value)
    except Exception as error:  # noqa: BLE001 - the reference's raise IS data
        msg = str(error)
        raised = type(error).__name__
        # pydantic v2: "Value error, <message>" inside the ValidationError
        # text; errors()[0]["msg"] carries the same string.
        try:
            msg = error.errors()[0]["msg"]
        except Exception:  # noqa: BLE001
            pass
        bare = msg[len("Value error, "):] if msg.startswith("Value error, ") else msg
        return {"raised": raised, "error": bare}
    dumped = model.model_dump()
    encoded = dumped["base64"]
    expect: dict[str, Any] = {"content_type": dumped["content_type"]}
    if len(encoded) <= 256:
        expect["base64"] = encoded
    else:
        expect["base64_len"] = len(encoded)
        expect["base64_sha256"] = sha256_text(encoded)
    return {"ok": expect}


def section_parse(cd: Any) -> list:
    cases: list[dict] = []

    def case(name: str, value: Any) -> None:
        case_input = {"name": name, "input": value}
        cases.append({**case_input, "expected": run_parse_case(cd, case_input)})

    minimal_b64 = b64(MINIMAL_PDF)
    twelve = b64(b"%PDF-1.4\n%%EOF\n%%EOF")  # 20 bytes -> 28 chars, exact groups

    # ---- valid forms
    case("valid-dict-minimal",
         {"content_type": "application/pdf", "base64": minimal_b64})
    case("valid-data-uri", "data:application/pdf;base64," + minimal_b64)
    case("valid-uri-uppercase-scheme",
         "DATA:APPLICATION/PDF;BASE64," + minimal_b64)
    case("valid-uri-mixed-case-scheme",
         "Data:Application/Pdf;Base64," + minimal_b64)
    case("valid-dict-exact-length",
         {"content_type": "application/pdf", "base64": twelve})
    # Non-canonical padding bits: a 7-byte PDF ("=" padded group) whose last
    # significant char varies only in its 4 padding bits (top 2 bits carry
    # byte data and stay) - decodes to the SAME bytes, re-encodes to the
    # canonical form (48-51) - the re-encode is observable.
    seven = b"%PDF-1."
    can = b64(seven)
    alpha = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"
    last_sig = alpha.index(can[-3])
    variant = next(alpha[i] for i in range(len(alpha))
                   if i != last_sig and (i >> 4) == (last_sig >> 4)
                   and (i & 0x0F) != 0)
    noncanonical = can[:-3] + variant + can[-2:]
    case("valid-canonical-reencode",
         {"content_type": "application/pdf", "base64": noncanonical})
    case("valid-uri-canonical-reencode",
         "data:application/pdf;base64," + noncanonical)

    # ---- data-URI branch rejects
    case("reject-plain-string", "nope")
    case("reject-uri-image-type", "data:image/png;base64,QUJD")
    case("reject-uri-octet-stream",
         "data:application/octet-stream;base64,QUJD")
    case("reject-uri-bad-charset", "data:application/pdf;base64,QU%JD")
    case("reject-uri-trailing-newline", "data:application/pdf;base64,QUJD\n")
    # Empty b64 group: matches the regex, decodes to b"" -> no %PDF- magic.
    case("reject-uri-empty-b64", "data:application/pdf;base64,")

    # ---- dict-exact rejects (36-37)
    case("reject-dict-extra-key",
         {"content_type": "application/pdf", "base64": minimal_b64, "x": 1})
    case("reject-dict-missing-base64", {"content_type": "application/pdf"})
    case("reject-dict-empty", {})
    case("reject-list", [1, 2])
    case("reject-int", 42)
    case("reject-null", None)
    case("reject-bool", True)

    # ---- ctype rejects (38-41)
    case("reject-ctype-png",
         {"content_type": "image/png", "base64": minimal_b64})
    case("reject-ctype-mixed-case",
         {"content_type": "Application/PDF", "base64": minimal_b64})
    case("reject-base64-int",
         {"content_type": "application/pdf", "base64": 5})
    case("reject-both-nonstring",
         {"content_type": 7, "base64": 5})

    # ---- strict b64 rejects (42-45)
    case("reject-b64-charset",
         {"content_type": "application/pdf", "base64": "QU%JD"})
    case("reject-b64-length-mod4",
         {"content_type": "application/pdf", "base64": "QUJDRA"})
    case("reject-b64-empty-dict",
         {"content_type": "application/pdf", "base64": ""})

    # ---- magic / size-cap rejects (46-47)
    case("reject-no-pdf-magic",
         {"content_type": "application/pdf", "base64": b64(b"hello world")})
    case("reject-pdf-magic-lowercase",
         {"content_type": "application/pdf", "base64": b64(b"%pdf-1.4")})
    case("reject-oversize-synthetic",
         {"synthetic": {"total_bytes": 4 * 1024 * 1024 + 1,
                        "prefix": "%PDF-", "fill_byte": 0}})
    # Boundary: exactly MAX_IMAGE_BYTES -> `len(data) > MAX_IMAGE_BYTES` is
    # false -> accepted (canonical re-encode == input, recorded as len+sha).
    case("accept-boundary-exact-limit",
         {"synthetic": {"total_bytes": 4 * 1024 * 1024,
                        "prefix": "%PDF-", "fill_byte": 0}})
    return cases


# ---------------------------------------------------------------- render replay

def section_render_replay(vision_pdf: dict) -> dict:
    provenance = vision_pdf.get("provenance", {})
    return {
        "source": "tests/goldens/vision-pdf.json",
        "source_sha256": sha256_file(GOLDENS / "vision-pdf.json"),
        "oracle": provenance.get("oracle", {}),
        "renders": vision_pdf["renders"],
        "errors": vision_pdf["errors"],
        "gate": vision_pdf["gate"],
    }


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime")
    ap.add_argument("--out", default=str(GOLDENS / "documents.json"))
    args = ap.parse_args()
    ref_dir = Path(args.ref)
    if not ref_dir.is_dir():
        print(f"ref dir missing: {ref_dir}", file=sys.stderr)
        return 2
    cd = load_ref(ref_dir)

    vision_pdf_path = GOLDENS / "vision-pdf.json"
    vision_pdf = json.loads(vision_pdf_path.read_text())
    # The replay sections are only valid against the reference sha the
    # vision-pdf provenance recorded - a mismatch means stale replay.
    recorded_sha = vision_pdf.get("provenance", {}).get(
        "reference_sha256", {}).get("documents.py")
    current_sha = sha256_file(ref_dir / "documents.py")
    if recorded_sha is not None and recorded_sha != current_sha:
        print(f"STALE REPLAY: vision-pdf provenance documents.py sha "
              f"{recorded_sha} != current {current_sha}", file=sys.stderr)
        return 1

    golden = {
        "meta": {
            "module": "clairic_runtime/documents.py",
            "ref_sha256": current_sha,
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "pydantic": pydantic.__version__,
            "notes": "parse: fresh local oracle (pydantic available; the "
                     "validator's pdfium import is lazy and never fires). "
                     "Error shape: the reference raises ValueError inside "
                     "the before-validator; pydantic v2 wraps it as "
                     "ValidationError 'Value error, <message>' - the "
                     "golden records raised=<class> + the bare message "
                     "(what the mtmd validation surface delivers "
                     "verbatim). render_replay: the committed vision-pdf "
                     "oracle record (pypdfium2 absent locally, "
                     "no-download rule), copied verbatim with its "
                     "provenance; the generator hard-asserts the "
                     "documents.py sha match. Oversized inputs are "
                     "synthetic specs (both sides build the same bytes); "
                     "canonical base64 recorded in full <= 256 chars else "
                     "len+sha256. Curated corpus, no fuzz: the validator "
                     "branch enumeration is complete (5 raises + the "
                     "canonical re-encode).",
        },
        "parse": section_parse(cd),
        "render_replay": section_render_replay(vision_pdf),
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