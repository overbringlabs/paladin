#!/usr/bin/env python3
"""D7 ph3 S11 Cluster C goldens for the pdf_number_focus port.

The reference module (clairic_runtime/pdf_number_focus.py) imports stdlib +
the package's own grounding/image_focus (both pure), so the generator runs
it directly on local python3.10 and records the whole surface:

  - page_scope: the _page_scoped corpus - _PAGE_SCOPE matches (page 1..4 /
    one..four, first..fourth page / 1st..4th page, ci) gated on a clean
    prefix (no _EXCLUDED_SCOPE hit before the match, Python $ semantics
    incl. the final-newline rule and the [^.;:\\n] cut), plus the
    isinstance guard on non-str values.
  - prepare: the encode-time orchestration replayed with the
    deterministic stub (the table_rows/identifier contract, EXTENDED for
    this module: the child return carries typed/eos - prepare reads them
    for the scalar AR contract check - plus scenario flags for the two
    ValueError raise paths and the dropped-task set mismatch).

Stub contract (mirrored byte-for-byte in tests/test-pdf-number-focus.cpp):
  FakeRequest(fields, images_count, documents) with model_copy(update=
  {"fields": ...}) - the minimal PredictRequest stand-in (the reference
  prepare touches only .fields / .images / .documents / .model_copy;
  pdf_number_focus imports PredictRequest under TYPE_CHECKING only).
  fake_encode: one task per child field in insertion order with fixed ids
  ([7, 8]) and payload ({"stub_payload": name}); child record fields/
  constraints {"stub_field"/"stub_constraint": name}; _cache_salt
  "stub-salt-<n>" over a per-process call counter; child typed=None;
  child eos echoes the seed eos (STUB_STATE["echo_eos"]) unless the
  scenario flags a violation ("typed" -> child_typed=0, "eos" ->
  child_eos="wrong-eos", "drop_task" -> the last task is omitted).

Fixtures: the pages are RGB PNGs (lossless - the battery decodes them to
bitmaps whose pixels equal the generator's PIL arrays, so the focus
transform gate and the view descriptors agree across languages).
"block" = white 120x90 + a 30x20 dark block (focus crops 78x64 - under
the half-area gate - and BICUBIC-upscales 2x -> a NEW object); "white" =
solid white (bbox None -> identity). The generator hard-asserts both.

Error shape: the reference raises ValueError on the two contract paths;
AttributeError on an active non-object spec (spec.get). The golden
records reference_error=<python class name> + expected_error_port=<the
port token via PORT_ERROR_MAP> + expected_error_message (ValueError only -
messages compare exactly; cross-language exception texts are provenance).

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_pdf_number_focus.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/pdf-number-focus.json]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import io
import json
import platform
import sys
from pathlib import Path
from typing import Any, Callable

import PIL
from PIL import Image

HERE = Path(__file__).resolve().parent
GOLDENS = HERE.parent / "goldens"

PORT_ERROR_MAP = {"AttributeError": "logic_error"}


def port_error_token(name: str) -> str:
    return PORT_ERROR_MAP.get(name, name)


# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.pdf_number_focus with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.pdf_number_focus")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- image tools

def sha256_image(img: Image.Image) -> str:
    import numpy as np
    return hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest()


def image_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def view_entry(img: Image.Image) -> dict:
    return {"width": img.width, "height": img.height,
            "sha256": sha256_image(img)}


# ---------------------------------------------------------------- fixtures

def solid(width: int, height: int, rgb: tuple) -> Image.Image:
    return Image.new("RGB", (width, height), rgb)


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


def make_fixtures() -> dict:
    fx: dict[str, Image.Image] = {}
    # The transformed page: bbox (30,20)-(60,40) -> padded (6,0)-(84,64) =
    # 78x64 = 4992 <= 10800/2 -> scale min(2.0, sqrt(1600000/4992)) = 2.0
    # > 1 -> crop + BICUBIC resize to 156x128 (a NEW object).
    fx["block"] = with_block(solid(120, 90, (255, 255, 255)),
                             (30, 20, 60, 40), (40, 40, 40))
    # The identity page: uniform white -> difference bbox None.
    fx["white"] = solid(120, 90, (255, 255, 255))
    # The image slot (never focused - only pdf pages are).
    fx["image"] = solid(24, 18, (210, 200, 190))
    return fx


# ---------------------------------------------------------------- stub encode

STUB_STATE: dict[str, Any] = {"salts": 0, "calls": [], "echo_eos": None,
                              "violation": None}


def reset_stub(echo_eos: Any = None, violation: str | None = None) -> None:
    STUB_STATE["salts"] = 0
    STUB_STATE["calls"] = []
    STUB_STATE["echo_eos"] = echo_eos
    STUB_STATE["violation"] = violation


class FakeRequest:
    """Minimal PredictRequest stand-in: fields + images count + documents.

    model_copy(update={"fields": ...}) mirrors the pydantic call site the
    reference prepare uses (pdf_number_focus.py:64)."""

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
    """The deterministic stub the battery replays (contract in the docstring).

    The pdf prepare passes identifier_view=True + image_views (ALL
    originals) + image_view_key=VIEW_ID; physical_row_view stays at its
    default. child typed/eos feed the scalar AR contract check (71)."""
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
    if STUB_STATE["violation"] == "drop_task" and tasks:
        tasks = tasks[:-1]
    child_record = {
        "fields": child_fields,
        "_ar_constraints": child_constraints,
        "_cache_salt": f"stub-salt-{STUB_STATE['salts']}",
    }
    child_typed = 0 if STUB_STATE["violation"] == "typed" else None
    child_eos = "wrong-eos" if STUB_STATE["violation"] == "eos" \
        else STUB_STATE["echo_eos"]
    return (child_record, None, tasks, child_typed, child_eos)


# ---------------------------------------------------------------- record tools

def make_record(fields: dict) -> dict:
    """The encoded record: fields + annotations + constraints + salts, plus
    the pre-existing keys prepare resets (_ar_prefix/_ar_group_prefixes ->
    []). _original_images is resolved by the caller and stripped."""
    return {
        "fields": json.loads(json.dumps(fields)),
        "_meta": {"extraction_contract": {"fields": json.loads(json.dumps(fields))}},
        "_ar_constraints": {name: {"c": name} for name in fields},
        "_ar_task_salts": {"pre_existing": "old-salt"},
        "_ar_prefix": [1, 2],
        "_ar_group_prefixes": [{"g": 1}],
    }


SEED_EOS = "seed-eos"
FORECASTS = {"f": "seed"}
TYPED = {"t": "seed"}


def section_prepare(pnf: Any, fx: dict) -> list:
    cases: list[dict] = []

    def case(name: str, fields: dict, pages: list[Image.Image],
             image_count: int = 1, enabled: bool = True,
             documents: bool = True, extra_tasks: list | None = None,
             task_fields: dict | None = None, stub_violation: str | None = None,
             drop_record_keys: list | None = None) -> None:
        record = make_record(fields)
        # The seed tasks come from task_fields (or all fields): a field
        # absent from task_fields is INACTIVE - the selection short-circuit
        # never touches its spec.
        tasks = [[n, [7, 8], {"stub_payload": n}]
                 for n in (task_fields if task_fields is not None else fields)]
        tasks.extend(extra_tasks or [])
        originals = [fx["image"]] * image_count + list(pages)
        case_input = {
            "name": name,
            "request_fields": json.loads(json.dumps(fields)),
            "record": record,
            "seed_tasks": tasks,
            "originals_b64": [image_b64(o) for o in originals],
            "image_count": image_count,
            "has_documents": documents,
            "enabled": enabled,
            "stub_violation": stub_violation,
            "seed_forecasts": json.loads(json.dumps(FORECASTS)),
            "seed_typed": json.loads(json.dumps(TYPED)),
            "seed_eos": SEED_EOS,
        }
        # The reference reads record["_original_images"]; the golden never
        # carries it (caller-resolved per the identifier precedent).
        work_record = json.loads(json.dumps(record))
        work_record["_original_images"] = list(originals)
        for key in drop_record_keys or []:
            work_record.pop(key, None)
        # The golden's input record is exactly what the reference saw:
        # drops applied, _original_images stripped (caller-resolved).
        case_input["record"] = {k: v for k, v in work_record.items()
                                if k != "_original_images"}
        request = FakeRequest(fields, image_count,
                              ["doc"] if documents else None)
        reset_stub(echo_eos=SEED_EOS, violation=stub_violation)
        try:
            encoded = pnf.prepare(request,
                                  (work_record, json.loads(json.dumps(FORECASTS)),
                                   json.loads(json.dumps(tasks)),
                                   json.loads(json.dumps(TYPED)), SEED_EOS),
                                  fake_encode, enabled=enabled)
        except Exception as error:  # noqa: BLE001 - the reference's raise IS data
            ref_name = type(error).__name__
            case_input["reference_error"] = ref_name
            case_input["expected_error_port"] = port_error_token(ref_name)
            if ref_name == "ValueError":
                case_input["expected_error_message"] = str(error)
            cases.append(case_input)
            return
        out_record, forecasts, out_tasks, typed, eos = encoded
        out_record.pop("_original_images", None)
        case_input["expected_record"] = out_record
        case_input["expected_tasks"] = out_tasks
        case_input["expected_forecasts"] = forecasts
        case_input["expected_typed"] = typed
        case_input["expected_eos"] = eos
        case_input["call_log"] = STUB_STATE["calls"]
        cases.append(case_input)

    num = lambda instr: {"type": "number", "source_only": True,   # noqa: E731
                         "instructions": instr}
    white, block = fx["white"], fx["block"]

    # ---- happy paths
    case("happy_single_page",
         {"invoice_number": num("total on page 1")},
         [block], image_count=1)
    case("happy_two_pages_one_transformed",
         {"invoice_number": num("TOTAL ON PAGE 3")},
         [white, block], image_count=1)
    case("happy_multi_selected_task_swap",
         {"invoice_number": num("total on page 1"),
          "notes": {"type": "text", "instructions": "summary on page 1"},
          "total": num("cover figure"),
          "receipt_id": num("id on page 2")},
         [block, white], image_count=1,
         extra_tasks=[["unrelated", [7, 8], {"stub_payload": "unrelated"}]])
    case("happy_knowledge_falsy_zero",
         {"invoice_number": {"type": "number", "source_only": True,
                             "knowledge": 0, "instructions": "page 1 total"}},
         [block])
    case("happy_duplicate_seed_tasks_both_replace",
         {"invoice_number": num("page 1 total")},
         [block],
         extra_tasks=[["invoice_number", [9], {"stub_payload": "dup"}],
                      ["invoice_number", [10], {"stub_payload": "dup2"}]])

    # ---- passthrough gates (record/tasks unchanged, no encode call)
    case("passthrough_disabled",
         {"invoice_number": num("total on page 1")}, [block], enabled=False)
    case("passthrough_no_documents",
         {"invoice_number": num("total on page 1")}, [block], documents=False)
    case("passthrough_no_selected",
         {"invoice_number": {"type": "number", "source_only": True,
                             "instructions": "cover figure"}}, [block])
    case("passthrough_no_pages",
         {"invoice_number": num("total on page 1")}, [], image_count=2)
    case("passthrough_untransformed_pages",
         {"invoice_number": num("total on page 1")}, [white, white])

    # ---- selection gates (each isolates one arm; passthrough shape)
    case("gate_source_only_missing",
         {"invoice_number": {"type": "number",
                             "instructions": "total on page 1"}}, [block])
    case("gate_source_only_int_one",
         {"invoice_number": {"type": "number", "source_only": 1,
                             "instructions": "total on page 1"}}, [block])
    case("gate_source_only_string",
         {"invoice_number": {"type": "number", "source_only": "true",
                             "instructions": "total on page 1"}}, [block])
    case("gate_source_only_false",
         {"invoice_number": {"type": "number", "source_only": False,
                             "instructions": "total on page 1"}}, [block])
    case("gate_type_text",
         {"invoice_number": {"type": "text", "source_only": True,
                             "instructions": "total on page 1"}}, [block])
    case("gate_type_missing",
         {"invoice_number": {"source_only": True,
                             "instructions": "total on page 1"}}, [block])
    case("gate_knowledge_truthy",
         {"invoice_number": {"type": "number", "source_only": True,
                             "knowledge": "gpt", "instructions": "page 1"}},
         [block])
    case("gate_state_only",
         {"invoice_number": num("total from state text only on page 1")},
         [block])
    case("gate_instructions_missing",
         {"invoice_number": {"type": "number", "source_only": True}}, [block])
    case("gate_inactive_name",
         {"invoice_number": num("total on page 1"),
          "absent_field": num("page 2 total")},
         [block], task_fields={"invoice_number": num("total on page 1")})
    case("gate_nonobject_spec_inactive",
         {"invoice_number": num("total on page 1"),
          "absent_field": "not-a-spec"},
         [block], task_fields={"invoice_number": num("total on page 1")})

    # ---- raises
    case("raise_contract_typed",
         {"invoice_number": num("total on page 1")}, [block],
         stub_violation="typed")
    case("raise_contract_eos",
         {"invoice_number": num("total on page 1")}, [block],
         stub_violation="eos")
    case("raise_set_mismatch_dropped_task",
         {"invoice_number": num("total on page 1")}, [block],
         stub_violation="drop_task")
    case("raise_nonobject_spec_active",
         {"invoice_number": "not-a-spec"}, [block])

    # ---- record shapes
    case("record_missing_task_salts",
         {"invoice_number": num("total on page 1")}, [block],
         drop_record_keys=["_ar_task_salts"])
    return cases


def section_page_scope(pnf: Any) -> list:
    cases: list[dict] = []
    corpus: list[Any] = [
        # _PAGE_SCOPE matches
        "page 1", "PAGE 2 TOTAL", "page 3", "page 4", "page one",
        "page four", "the total on page 3 is X", "page  2", "Page 1.",
        "first page", "4TH page", "1st page", "second page", "third page",
        "fourth page", "2nd page", "3rd page",
        # near misses
        "page 5", "page 10", "page five", "page1", "fifth page", "cover",
        "", "pages 1", "page 12",
        # exclusion gates (prefix carries the hit)
        "not page 2", "ignore the first page", "exclude page 3",
        "except page 1", "without page 4", "rather than page 2",
        "NOT PAGE 1", "do not touch page 1", "Ignoring page 1",
        # exclusion AFTER the match does not disqualify
        "page 1 is fine, not blank",
        # multi-match: the first clean match carries any()
        "page 2. do not touch page 1",
        # delimiters cut the exclusion run ([^.;:\n]*$)
        "not; xyz page 1",
        # Python $: end-or-final-newline (the prefix's trailing \n)
        "ignore this\npage 1",
        "page 1\nignore",
        # isinstance guard: non-str is simply false
        42, None, [], True, 3.5,
    ]
    for i, value in enumerate(corpus):
        expected = pnf._page_scoped(value)
        cases.append({"name": f"page-scope/{i:02d}", "value": value,
                      "expected": expected})
    return cases


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime")
    ap.add_argument("--out", default=str(GOLDENS / "pdf-number-focus.json"))
    args = ap.parse_args()
    ref_dir = Path(args.ref)
    if not ref_dir.is_dir():
        print(f"ref dir missing: {ref_dir}", file=sys.stderr)
        return 2
    pnf = load_ref(ref_dir)

    fx = make_fixtures()
    # Fixture intent asserts: the transform gate must see what the
    # scenarios claim (loud failure here beats a silent passthrough).
    if pnf.image_focus.focus_document(fx["block"]) is fx["block"]:
        print("fixture drift: 'block' page does NOT transform under focus",
              file=sys.stderr)
        return 1
    if pnf.image_focus.focus_document(fx["white"]) is not fx["white"]:
        print("fixture drift: 'white' page transformed under focus",
              file=sys.stderr)
        return 1

    golden = {
        "meta": {
            "module": "clairic_runtime/pdf_number_focus.py",
            "ref_sha256": sha256_file(ref_dir / "pdf_number_focus.py"),
            "dependency_sha256": {
                "grounding.py": sha256_file(ref_dir / "grounding.py"),
                "image_focus.py": sha256_file(ref_dir / "image_focus.py"),
            },
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "notes": "prepare replayed with the deterministic stub (contract "
                     "in the generator docstring; EXTENDED with typed/eos + "
                     "violation flags for the two ValueError paths and the "
                     "set mismatch). Fixtures are lossless RGB PNGs - the "
                     "battery decodes them to bitmaps whose pixels equal the "
                     "PIL arrays (focus transform + view descriptors agree "
                     "across languages). Error shape: reference_error=<python "
                     "class> + expected_error_port=<PORT_ERROR_MAP token> + "
                     "expected_error_message (ValueError only; messages "
                     "compare exactly, cross-language texts are provenance). "
                     "Non-str instructions reaching state_only raise in the "
                     "reference (TypeError) - grounding pins throw-parity at "
                     "its layer; the corpus keeps instructions in-domain "
                     "(the contract layer owns instructions typing upstream).",
        },
        "page_scope": section_page_scope(pnf),
        "prepare": section_prepare(pnf, fx),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=1) + "\n")
    counts = {k: len(v) for k, v in golden.items() if isinstance(v, list)}
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print("sections:", json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())