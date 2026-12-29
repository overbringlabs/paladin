#!/usr/bin/env python3
"""S5 view-chain battery generator: plan-assembly parity for the view chains.

Usage (from the paladin repo root):
    python3 tests/heuristics/gen_server_extraction_view_chain.py \
        --ref /tmp/clairic-ref \
        [--out tests/goldens/server-extraction-view-chain.json]

The oracle is the REAL clairic_runtime backend. clairic-flash is the base
ClairicFlashModel (clairic_model.py:13; the 27B variant in large.py is out
of scope), imported under a py3.10 typing.LiteralString shim (api.py:8 uses
the 3.11+ LiteralString; it is annotation-only here, so the shim is
semantically inert - fail-loud if the reference ever needs real semantics).

Only the tensor/token boundaries are faked (everything else is the real
reference code: expand_request, the builders, grounding, identifier_scope,
image_focus, identifier_spelling, image_rows, source_rows, printed_*, ar):
  - model.encode_media / model.encode_record (clairic_runtime.model) ->
    sentinels. The token surface (prefix/tails/ids, the chat template) is
    EXCLUDED - it is pinned by the MEDIA battery
    (tests/goldens/server-extraction-media.json); the encode path only
    needs deterministic ints out of the fakes.
  - ClairicFlashModel.media_payload -> a fresh [{"payload": true}] sentinel
    per call (the reference payload is a list-of-dicts, backend.py:600-606;
    the consumers read truthiness only, backend.py:786-799).
  - ImageCache -> CacheStub keyed by sha256 of the pixel bytes. The
    cache/salt surface is excluded (the salt deviation: the
    warmup consumer has no port; _ar_media_groups is never compared).

The surface under test is the S3c view association: the child's payload-
slot triples carry a "paladin_view" handle into the view table (paladin
tools/server/server-integration.cpp - the adapter stamp.
The oracle mirrors the adapter's stamping in build_oracle_encode() (the
view table holds the FOCUSED rasters the oracle encoded - backend.py:
575-596 - not the pre-focus image_views kwarg, S6 QA F1) and the
rebuild's resolution in project_case(). The cache flag mimics
_encode_request (backend.py:1299-1304, S6 QA F3): production assigns
_share_image_row_description before encode() runs.

EXCLUDED (pinned elsewhere or inert): task ids / prefixes / tails / eos /
item.text (the media battery pins the template + grid + usage surface);
_cache_salt / _ar_task_salts / _ar_media_groups / _ar_prefix /
_ar_group_prefixes (the salt deviation); predictions / forecasts;
record["input"] (the chat-template surface); task_view_grids (the grid rule
is pinned by the media battery; grids derive from the rasters + the rule);
the document branch (no PDF fixtures - the document path lands with the
live probes).

Fixture guards are fail-loud (SystemExit): a builder that stops firing is
a fixture bug, never a silent pass.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import platform
import sys
import types
import zlib
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# House reuse: the module battery's fixture images + helpers (the GEN-4
# media precedent - gen_image_table_rows.py:151 draw_table,
# gen_image_ragged_rows.py:196 draw_ragged, gen_image_financial_lines.py:191
# draw_blobs, gen_image_party_names.py:89 header_image).
from gen_image_table_rows import draw_table            # noqa: E402
from gen_image_ragged_rows import draw_ragged          # noqa: E402
from gen_image_financial_lines import draw_blobs       # noqa: E402
from gen_image_party_names import header_image         # noqa: E402

from PIL import Image                                  # noqa: E402

# py3.10 shim (see the module docstring). BEFORE the backend import.
import typing                                          # noqa: E402
if not hasattr(typing, "LiteralString"):
    typing.LiteralString = str  # type: ignore[attr-defined]

DEFAULT_REF = "/tmp/clairic-ref"
DEFAULT_OUT = HERE.parent / "goldens" / "server-extraction-view-chain.json"

# ---------------------------------------------------------------- pins

# The base-class flag set the oracle runs under (clairic_model.py:13 picks
# ClairicFlashModel for clairic-flash; large.py's Clairic27BModel overrides
# several - out of scope). Pin drift is a fail-loud fixture bug.
PINS = {
    "DATE_ROLE_GUIDANCE": True,                # backend.py:404
    "SOURCE_ROW_ELIGIBILITY": False,           # backend.py:405
    "LOCAL_SOURCE_SCOPE": True,                # backend.py:406
    "FINANCIAL_SERVICE_GUIDANCE": True,        # backend.py:407
    "FINANCIAL_FEE_GUIDANCE": False,           # backend.py:408
    "LITERAL_IMAGE_PAYMENT_ROWS": False,       # backend.py:414
    "PRESERVE_IMAGE_ENTITY_NAMES": False,      # backend.py:416
    "FOCUS_SPARSE_IMAGES": True,               # backend.py:409
    "EXPLICIT_TEMPORAL_READS": True,           # backend.py:411
    "SPELL_VISUAL_PO_REFERENCES": True,        # backend.py:410
    "COMPACT_LIST_PROMPTS": True,              # backend.py:402
}

# The reference's chat-template marker (backend.py:618/713/729) - the fake
# template must carry it verbatim for the header/footer split.
MARKER = "PARALLEL_AR_CONTENT_4A61DB"
EOS_ID = 500  # the stub id domain (the eos surface is excluded)


def pin_flags(model_cls: Any) -> None:
    for name, expected in PINS.items():
        actual = getattr(model_cls, name)
        if actual != expected:
            raise SystemExit(
                f"pin drift: ClairicFlashModel.{name} = {actual!r}, "
                f"expected {expected!r} (the oracle would run under a "
                f"different flag set than paladin pins)"
            )


# ---------------------------------------------------------------- fakes

def stable_ids(text: str) -> list[int]:
    """Deterministic synthetic token ids - one int per text. The token
    surface is excluded (the media battery pins it); the encode path only
    concatenates lists of ints and compares lengths against max_length."""
    return [zlib.crc32(text.encode("utf-8")) % 50000]


class FakeTokenizer:
    """The tokenizer surface encode() touches (backend.py:614-712):
    convert_tokens_to_ids, __call__ (batch + single), encode,
    apply_chat_template."""

    def convert_tokens_to_ids(self, token: str) -> int:
        return EOS_ID

    def __call__(self, texts: Any, add_special_tokens: bool = False,
                 **kw: Any) -> dict:
        if isinstance(texts, str):
            return {"input_ids": [stable_ids(texts)]}
        return {"input_ids": [stable_ids(t) for t in texts]}

    def encode(self, text: str, add_special_tokens: bool = False,
               **kw: Any) -> list[int]:
        return stable_ids(text)

    def apply_chat_template(self, messages: list, tokenize: bool = False,
                            add_generation_prompt: bool = True,
                            enable_thinking: bool = False) -> str:
        # The shape the encode split needs: image entries render pads +
        # the vision terminator; the marker appears exactly once; a
        # footer follows it (backend.py:626-637).
        n_images = 0
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                n_images += sum(
                    1 for part in content if part.get("type") == "image"
                )
        header = ("<|vision_start|>" + "<|image_pad|>" * n_images
                  + "<|vision_end|>")
        return header + MARKER + "\n<|im_start|>assistant\n"


class FakeProcessor:
    """The processor surface encode() touches (backend.py:626-646):
    apply_chat_template, replace_image_token, get_text_with_replacements."""

    def apply_chat_template(self, messages: list, **kw: Any) -> str:
        return FakeTokenizer().apply_chat_template(messages, **kw)

    def replace_image_token(self, media: Any, index: int) -> str:
        return f"<|image_{index}|>"

    def get_text_with_replacements(self, texts: list, replacements: list,
                                   _a: list, _b: list) -> tuple:
        out = []
        for text in texts:
            for rep in replacements:
                text = text.replace("<|image_pad|>", rep, 1)
            out.append(text)
        return (out, [])


# The rasters each cm.encode_media call receives (backend.py:592-596):
# encode() focuses the views before the call (backend.py:575-585), so
# what lands here IS the oracle's encode input - the view table must
# project these, not the pre-focus image_views kwarg (S6 QA F1). One
# list per encode() call; nested child encodes get their own level
# (the builders recurse through model.encode).
_MEDIA_CAPTURE: list[list] = []


class FakeMedia:
    """cm.encode_media's stand-in: the .media attribute the call site
    reads (backend.py:601); the tensor itself is excluded."""
    media = None


class FakeItem:
    """cm.encode_record's stand-in: .text must equal record["input"]
    (backend.py:776) - typed["input"] is request.state (backend.py:195)."""

    def __init__(self, text: str) -> None:
        self.text = text


class CacheStub:
    """The ImageCache stand-in (backend.py:566-607): entries + get + put +
    namespace. The real ImageCache.key runs (backend.py:533): MediaItem
    carries the surface it reads (media_cache.py:43-53: base64,
    content_type, rotation, model_fields_set).
    _share_image_row_description: media_cache.py:28 declares it and
    __init__ never assigns it; production's _encode_request does
    (backend.py:1299-1304), so the main loop assigns it per request
    (S6 QA F3) - the stamp (backend.py:874-876) then reads the
    production value, not the getattr default."""

    def __init__(self) -> None:
        self.entries: dict[str, Any] = {}
        self.namespace = "oracle-view-chain"

    def get(self, key: str) -> Any:
        return self.entries.get(key)

    def put(self, key: str, images: list, media: Any, payload: Any,
            source_images: list | None = None) -> Any:
        entry = types.SimpleNamespace(
            images=images, media=media, payload=payload,
            source_images=list(source_images or []),
            # the salt surface is excluded (the salt deviation, plan
            # :140-142); deterministic so the golden is stable.
            salt=hashlib.sha256(key.encode("utf-8")).hexdigest()[:16],
        )
        self.entries[key] = entry
        return entry


class MediaItem:
    """request.images stand-in: to_pil() == pixels (the surface the
    builders read - image_table_rows.py:127, image_party_names.py,
    image_identifier.py) + the key surface the real ImageCache.key
    reads (media_cache.py:43-53)."""

    def __init__(self, image: Image.Image, base64_value: str,
                 content_type: str = "image/png") -> None:
        self._image = image
        self.base64 = base64_value
        self.content_type = content_type
        self.rotation = 0
        self.model_fields_set: tuple = ()

    def to_pil(self) -> Image.Image:
        return self._image


class OracleRequest:
    """The PredictRequest stand-in: the attribute surface encode() and the
    builders read (state/fields/reference_date/images/documents) +
    model_copy (shallow, pydantic model_copy semantics - the builders'
    update dicts replace fields/images wholesale)."""

    def __init__(self, state: str, fields: dict, images: list,
                 reference_date: Any = None, documents: list | None = None):
        self.state = state
        self.fields = fields
        self.images = images
        self.reference_date = reference_date
        self.documents = documents or []

    def model_copy(self, update: dict | None = None) -> "OracleRequest":
        copy = OracleRequest(
            self.state, self.fields, list(self.images),
            self.reference_date, list(self.documents),
        )
        for key, value in (update or {}).items():
            setattr(copy, key, value)
        return copy


def build_model(backend: Any) -> Any:
    """The fake-self model: object.__new__ bypasses the heavy __init__
    (backend.py:424-442); type(self) is ClairicFlashModel stays true
    (backend.py:565-568). The instance attributes shadow the class
    surface; model.encode is the stamping wrapper so the builders'
    self.encode(...) recursion lands in it (backend.py:821-873)."""
    model = object.__new__(backend.ClairicFlashModel)
    model.tokenizer = FakeTokenizer()
    model.processor = FakeProcessor()
    model._image_cache = CacheStub()
    model.settings = types.SimpleNamespace(max_length=1 << 30)
    model._view_table = []
    # The tensor boundaries (backend.py:592-607): a fresh payload sentinel
    # per call (list-of-dicts, backend.py:600-606).
    model.media_payload = lambda *a, **k: [{"payload": True}]

    def encode_media_spy(tokenizer: Any, images: list,
                         processor: Any) -> FakeMedia:
        _MEDIA_CAPTURE[-1].extend(images)
        return FakeMedia()

    backend.cm.encode_media = encode_media_spy
    backend.cm.encode_record = (
        lambda tokenizer, typed, max_length, media=None, **kw:
        FakeItem(typed["input"])
    )
    return model


def build_oracle_encode(backend: Any, model: Any) -> Callable:
    """encode() with the adapter's view stamping wrapped around it.

    The stamp mirrors the paladin adapter (server-integration.cpp): a
    child encode handed image_views pushes the FOCUSED rasters the
    oracle encoded onto the view table (S6 QA F1) and stamps the handle
    into every non-null payload triple - the payload rides the
    builders' rename/replace paths (the rebuild
    resolves the table). A null payload (state/task variant) stays
    unassociated. The reference carries the association via per-task media
    identity (the triple's third element, backend.py:986); the handle is
    paladin's port of that identity (S3c-2d)."""

    def oracle_encode(request: Any, **kw: Any) -> tuple:
        _MEDIA_CAPTURE.append([])
        try:
            encoded = backend.ClairicFlashModel.encode(model, request, **kw)
        finally:
            captured = _MEDIA_CAPTURE.pop()
        views = kw.get("image_views")
        if views is not None:
            handle = len(model._view_table)
            # the rasters the oracle actually encoded: encode() focuses
            # the views (backend.py:575-585) before cm.encode_media
            # (backend.py:592-596) - the pre-focus kwarg is NOT the
            # encode input (S6 QA F1).
            model._view_table.append(list(captured))
            for triple in encoded[2]:
                payload = triple[2]
                if (isinstance(payload, list) and payload
                        and isinstance(payload[0], dict)):
                    payload[0]["paladin_view"] = handle
        return encoded

    model.encode = oracle_encode  # the builders' self.encode recursion
    return oracle_encode


# ---------------------------------------------------------------- fixtures

def png_b64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_b64_png(value: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")


STATE = ("Invoice 4711 dated 2026-11-30. Supplier: Northwind Traders. "
         "Currency: EUR.")

# The instruction gates, cited:
# - _ROW_REQUEST (image_rows.py:12-15): "one object per ... row" - the
#   image_row_fields annotation the itr/irr parents read.
# - _BILLED_SCOPE (image_ragged_rows.py:22-25): "line items".
# - ifl (image_financial_lines.py:110-140): exactly two properties
#   (number decimals=2 + text), instructions words inside _SCOPE_WORDS
#   (:39-75), no _TRANSFORM (:34-37) - the battery's CHARGE_SPEC shape
#   (gen_image_financial_lines.py:280).
ITR_FIELDS = {
    "line_items": {
        "type": "list",
        "items": {
            "type": "object",
            "properties": {
                "description": {"type": "text"},
                "amount": {"type": "number", "decimals": 2},
            },
        },
        "instructions": ("Extract the line items. Return one object per "
                         "table row with description and amount."),
    },
}
IRR_FIELDS = {
    "line_items": {
        "type": "list",
        "items": {
            "type": "object",
            "properties": {
                "description": {"type": "text"},
                "quantity": {"type": "number"},
                "amount": {"type": "number", "decimals": 2},
            },
        },
        "instructions": ("Extract the billed line items. Return one "
                         "object per table row. Quantity and amount are "
                         "printed per row."),
    },
}
IFL_FIELDS = {
    "charge_rows": {
        "type": "list",
        "items": {
            "type": "object",
            "properties": {
                "description": {"type": "text"},
                "amount": {"type": "number", "decimals": 2},
            },
        },
        "instructions": ("Only billed goods rows. Exclude tax. Exclude "
                         "fees. Exclude payments."),
    },
}
IIR_FIELDS = {
    "invoice_number": {
        "type": "text",
        # _ROLE (image_identifier.py:14-17) needs "invoice number" with
        # whitespace - the underscore in the field name does not match.
        "instructions": ("Extract the invoice number printed on the "
                         "document."),
    },
}
IPN_FIELDS = {
    "seller_name": {
        "type": "text",
        # _ROLE (image_party_names.py:10-13): "seller".
        "instructions": "The seller's name as printed on the document.",
    },
}
STATE_VARIANT_EXTRA = {
    "supplier_name": {
        "type": "text",
        # grounding.state_only (grounding.py:85-99): the _STATE_ONLY phrase
        # (grounding.py:10-13), no negation before the match, no
        # if/unless/compare/combine. Deliberately NOT an _ROLE word
        # ("supplier" is absent from image_party_names.py:10-13) so the
        # party builder stays out of this fixture.
        "instructions": ("The supplier's name, from the accompanying "
                         "state text only."),
    },
}
HEAD_FIELDS = {
    "total_amount": {
        # compute/duration reach the head (server-extraction.cpp:1368);
        # ar.names (ar.py:48-54) gives them no AR task, so typed_record
        # (ar.py:207-227) keeps them for the head readout. A date field
        # would NOT work: EXPLICIT_TEMPORAL_READS routes it through
        # printed_temporal.explicit_fields (backend.py:459-466) and it
        # lands an AR task instead.
        "type": "compute",
        "decimals": 2,
    },
    "invoice_number": {
        "type": "text",
        "instructions": "The invoice reference.",
    },
}


def body_for(fields: dict, image: Image.Image | None,
             state: str = STATE) -> dict:
    body: dict[str, Any] = {"state": state, "fields": fields}
    if image is not None:
        body["images"] = [{
            "content_type": "image/png", "base64": png_b64(image),
        }]
    return body


def request_for(body: dict) -> OracleRequest:
    images = [MediaItem(decode_b64_png(item["base64"]), item["base64"],
                        item.get("content_type", "image/png"))
              for item in body.get("images", [])]
    return OracleRequest(body.get("state", ""), body["fields"], images,
                         body.get("reference_date"))


FIXTURES: list[dict[str, Any]] = [
    # itr (image_table_rows): the regular table geometry; two properties
    # keep ifl's exactly-two gate out (its instruction words are outside
    # _SCOPE_WORDS anyway) and irr's >=3 gate out.
    {
        "name": "table_rows_itr",
        "body": body_for(ITR_FIELDS, draw_table()),
        "flags": {},
    },
    # irr (image_ragged_rows): >=3 properties + the billed scope; the
    # ragged geometry keeps itr's detect() out.
    {
        "name": "ragged_rows_irr",
        "body": body_for(IRR_FIELDS, draw_ragged()),
        "flags": {},
    },
    # ifl (image_financial_lines): the charge-spec instructions over the
    # separator-free blobs (draw_blobs: bands pass, detects miss).
    {
        "name": "financial_lines_ifl",
        "body": body_for(IFL_FIELDS, draw_blobs()),
        "flags": {},
    },
    # iir (image_identifier): the identifier view child (by_name
    # replacement; the association rides the payload handle).
    {
        "name": "identifier_iir",
        "body": body_for(IIR_FIELDS,
                         header_image([(20, 12), (60, 12), (100, 12)],
                                      width=320)),
        "flags": {},
    },
    # ipn (image_party_names): the party-name view child (two content
    # views; the record field instructions gain the view instruction).
    {
        "name": "party_names_ipn",
        "body": body_for(IPN_FIELDS,
                         header_image([(20, 10), (40, 10), (60, 10)],
                                      width=300)),
        "flags": {},
    },
    # The state-variant skip path: the state-only field's task carries a
    # null payload (stays unassociated), the generated row tasks do not.
    {
        "name": "state_variant_skip",
        "body": body_for({**ITR_FIELDS, **STATE_VARIANT_EXTRA},
                         draw_table()),
        "flags": {},
    },
    # The physical-row-view flag plumbing (S3c-2c): the top-level call
    # with the flag stamps _physical_row_scope on every field
    # (backend.py:498-500).
    {
        "name": "physical_row_view_flag",
        "body": body_for(ITR_FIELDS, draw_table()),
        "flags": {"physical_row_view": True},
    },
    # The typed head readout (has_head): the compute field reaches the
    # head (server-extraction.cpp:1368) - no AR task, typed_record keeps
    # it (ar.py:207-227); the text field carries an AR task.
    {
        "name": "head_typed_compute",
        "body": body_for(HEAD_FIELDS, None),
        "flags": {},
    },
    # The text-only baseline: no media surface at all.
    {
        "name": "text_only_baseline",
        "body": body_for(ITR_FIELDS, None),
        "flags": {},
    },
]


# ---------------------------------------------------------------- guards

def guard(name: str, condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"view-chain guard [{name}]: {message}")


def check_guards(name: str, body: dict, encoded: tuple,
                 view_table: list) -> None:
    (record, _forecasts, tasks, item, _eos) = encoded
    annotations = record["_meta"]["extraction_contract"]["fields"]
    task_names = [triple[0] for triple in tasks]
    has_views = any(
        isinstance(triple[2], list) and triple[2]
        and isinstance(triple[2][0], dict)
        and "paladin_view" in triple[2][0]
        for triple in tasks
    )
    if name == "table_rows_itr":
        row_fields = annotations["line_items"].get("geometric_row_fields")
        guard(name, row_fields is not None,
              "the itr builder did not stamp geometric_row_fields (the "
              "image_rows -> detect -> views path missed)")
        guard(name, len(row_fields) >= 2,
              f"expected >=2 row children, got {len(row_fields)}")
        guard(name, task_names != ["line_items"],
              "the itr replacement did not rewrite the task names")
        guard(name, has_views, "no task carries a view handle")
        guard(name, len(view_table) >= 1, "the view table is empty")
    elif name == "ragged_rows_irr":
        guard(name, task_names != ["line_items"],
              "the irr replacement did not rewrite the task names")
        guard(name, has_views, "no task carries a view handle")
    elif name == "financial_lines_ifl":
        guard(name, task_names != ["charge_rows"],
              "the ifl replacement did not rewrite the task names")
        guard(name, has_views, "no task carries a view handle")
    elif name == "identifier_iir":
        # by_name replacement: the task name survives; the association
        # rides the payload handle.
        guard(name, "invoice_number" in task_names,
              "the iir by_name replacement lost the task")
        guard(name, has_views, "no task carries a view handle")
    elif name == "party_names_ipn":
        guard(name, "seller_name" in task_names,
              "the ipn replacement lost the task")
        guard(name, has_views, "no task carries a view handle")
        view_instruction = getattr(
            __import__("clairic_runtime.image_party_names",
                       fromlist=["VIEW_INSTRUCTION"]), "VIEW_INSTRUCTION")
        guard(name, view_instruction in
              record["fields"]["seller_name"]["instructions"],
              "the child record's field instructions did not carry the "
              "view instruction (the by_name replacement did not land)")
    elif name == "state_variant_skip":
        supplier = next(
            (triple for triple in tasks if triple[0] == "supplier_name"),
            None)
        guard(name, supplier is not None,
              "the state-only field's task is missing")
        guard(name, supplier[2] is None,
              "the state task's payload is not null (the skip path "
              "cannot be observed)")
        guard(name, any(
            triple[2] is not None for triple in tasks
            if triple[0] != "supplier_name"),
            "the generated tasks lost their payloads")
    elif name == "physical_row_view_flag":
        # physical_row_view is a child-only flag: at the top level it sets
        # detail_view (backend.py:815-819) and every row/identifier/party
        # builder is skipped - the base expansion stands. The stamp
        # (backend.py:498-500) still lands on every field.
        guard(name,
              annotations["line_items"].get("image_row_fields") is not None,
              "image_rows.prepare did not pop query_fields under the flag")
        guard(name, "geometric_row_fields" not in annotations["line_items"],
              "the itr builder ran under physical_row_view (the "
              "detail_view gate missed)")
        guard(name, task_names and task_names[0] == "line_items",
              "the task list was rewritten under physical_row_view")
        guard(name, not has_views,
              "a view association landed under physical_row_view")
        guard(name, all(
            spec.get("_physical_row_scope") is True
            for spec in record["fields"].values()),
            "_physical_row_scope was not stamped on every field")
    elif name == "head_typed_compute":
        guard(name, item is not None,
              "the typed head readout is None (has_head would be false)")
    elif name == "text_only_baseline":
        guard(name, not has_views, "a text-only task carries a view")
        guard(name, all(triple[2] is None for triple in tasks),
              "a text-only task carries a payload")
    else:
        raise SystemExit(f"view-chain guard: unknown fixture {name}")


# ---------------------------------------------------------------- projection

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def project_case(body: dict, encoded: tuple, view_table: list) -> dict:
    """The comparable surface. The golden stores it; the C++ battery
    (tests/test-server-extraction-view-chain.cpp) projects plan_request's
    chain_plan onto the same shape and deep-compares."""
    (record, _forecasts, tasks, item, _eos) = encoded
    task_view: dict[str, list] = {}
    for triple in tasks:
        payload = triple[2]
        if (isinstance(payload, list) and payload
                and isinstance(payload[0], dict)):
            handle = payload[0].get("paladin_view")
            if handle is not None:
                # duplicate names: last wins (the C++ map semantics)
                task_view[triple[0]] = [
                    {"width": raster.width, "height": raster.height,
                     "sha256": sha256_bytes(raster.tobytes())}
                    for raster in view_table[handle]
                ]
    return {
        "task_names": [triple[0] for triple in tasks],
        "task_has_media": [triple[2] is not None for triple in tasks],
        "has_head": item is not None,
        "answer_fields": [
            [name, spec.get("type")] for name, spec in body["fields"].items()
        ],
        "record": {
            "fields": record["fields"],
            "_meta": record["_meta"],
            "_ar_constraints": record["_ar_constraints"],
            # _ar_source: the reference sets it to None under media and to
            # the Source object (or None, no tasks) text-only; paladin's
            # projection is null / (tasks.empty() ? null : true) -
            # server-integration.cpp:1552-1565. The boolean carries the
            # same fact.
            "_ar_source": (None if record["_ar_source"] is None else True),
            "_ar_sources_keys": sorted(record["_ar_sources"].keys()),
            "_list_source_bounds": record.get("_list_source_bounds"),
            "_source_row_names": record.get("_source_row_names"),
            "_source_row_inputs": record.get("_source_row_inputs"),
            "_source_row_gates": record.get("_source_row_gates"),
            "_first_item_list_gating": record.get("_first_item_list_gating"),
        },
        "task_view": task_view,
        # the pre-focus originals (the view-chain fidelity surface).
        "originals": [
            {"width": image.width, "height": image.height}
            for image in record.get("_original_images", [])
        ],
    }


# ---------------------------------------------------------------- golden meta

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref_hashes(ref_dir: Path) -> dict[str, str]:
    runtime = ref_dir / "clairic_runtime"
    return {
        path.name: sha256_file(path)
        for path in sorted(runtime.glob("*.py"))
    }


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default=DEFAULT_REF,
                        help="clairic repo root (contains clairic_runtime)")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="golden output path")
    args = parser.parse_args()
    ref_dir = Path(args.ref).resolve()
    if not (ref_dir / "clairic_runtime").is_dir():
        raise SystemExit(f"--ref {ref_dir} has no clairic_runtime package")

    sys.path.insert(0, str(ref_dir))
    import clairic_runtime.backend as backend  # noqa: PLC0415

    pin_flags(backend.ClairicFlashModel)
    model = build_model(backend)
    oracle_encode = build_oracle_encode(backend, model)

    cases = []
    for fixture in FIXTURES:
        name = fixture["name"]
        body = fixture["body"]
        flags = fixture.get("flags", {})
        model._view_table = []
        model._image_cache = CacheStub()
        request = request_for(body)
        # The production cache carries the flag before encode() runs
        # (_encode_request, backend.py:1299-1304): exactly one image and
        # no documents (S6 QA F3). The record stamp (backend.py:874-876)
        # and the shared-description row variant read it.
        model._image_cache._share_image_row_description = (
            type(model) is backend.ClairicFlashModel
            and len(request.images) == 1
            and not request.documents)
        encoded = oracle_encode(request,
                                **({"physical_row_view": True}
                                   if flags.get("physical_row_view") else {}))
        check_guards(name, body, encoded, model._view_table)
        expected = project_case(body, encoded, model._view_table)
        cases.append({
            "name": name,
            "body": body,
            "flags": flags,
            "expected": expected,
        })
        print(f"  {name}: {len(expected['task_names'])} tasks, "
              f"{len(expected['task_view'])} view-associated")

    golden = {
        "meta": {
            "generator": str(Path(__file__).relative_to(HERE.parent.parent)),
            "generated_by": "gen_server_extraction_view_chain.py",
            "python": platform.python_version(),
            "ref_dir": str(ref_dir),
            "ref_hashes": ref_hashes(ref_dir),
            "pins": PINS,
            "marker": MARKER,
            "eos_id": EOS_ID,
            "excluded": [
                "task ids / prefixes / tails / eos / item.text (the media "
                "battery pins the template + grid + usage surface)",
                "_cache_salt / _ar_task_salts / _ar_media_groups / "
                "_ar_prefix / _ar_group_prefixes (the salt deviation, "
                ")",
                "predictions / forecasts",
                "record[\"input\"] (the chat-template surface)",
                "task_view_grids (the grid rule is pinned by the media "
                "battery; grids derive from the rasters + the rule)",
                "the document branch (no PDF fixtures; the document path "
                "lands with the live probes)",
            ],
        },
        "cases": cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(cases)} cases)")


if __name__ == "__main__":
    main()