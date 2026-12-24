#!/usr/bin/env python3
"""Live probes against a running paladin server.

Six domains:

  images-4        boundary accept-images-4      -> 200 + the field answered
  financial-doc   receipts/case-02-invoice      -> 200 + ground_truth exact
  pdf             boundary accept-pdf-4pages    -> 200 + first_line exact
  state-variants  constructed: image + a state-only field (the
                  grounding._STATE_ONLY phrase, grounding.py:10-13) ->
                  200 + the state-variant task answers the field from
                  the state text (presence is the contract; the exact
                  value is model-dependent and reported, not asserted)
  no-mmproj-501   a media request -> 501 + "media extraction requires
                  an mmproj" - run against a server WITHOUT mmproj
  oversized-400   boundary reject-pixels-over   -> 400 + the reference
                  error contract (invalid_image / "image dimensions are
                  too large", manifest.json conventions.reject)

The $file convention (manifest.json): a request media object may carry
{"$file": "<path>"}; the loader expands it to {content_type, base64}.
The values resolve against the case's fixture dir (boundary/cases/<name>/
request.json -> boundary/), with the fixtures root as the fallback.

Usage:
  python3 tests/probes/s5_live.py --base-url http://127.0.0.1:18941 \
      [--only images-4,pdf] [--expect-mmproj]

--expect-mmproj marks the run as the with-mmproj server: every media probe
runs, no-mmproj-501 is skipped. A bare run (the without-mmproj server)
runs the meaningful set: no-mmproj-501 + oversized-400 - every other
probe carries images and answers 501 there.
--only overrides both. Exit 0 iff every probed domain passes.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
ENDPOINT = "/v1/extraction"
REQUEST_TIMEOUT = 300.0

_CONTENT_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                  ".pdf": "application/pdf"}


def _expand_files(node: Any, bases: list[Path]) -> Any:
    """Recursively expand the $file convention (manifest.json)."""
    if isinstance(node, dict):
        if "$file" in node:
            for base in bases:
                path = base / node["$file"]
                if path.exists():
                    raw = path.read_bytes()
                    ctype = _CONTENT_TYPES.get(path.suffix.lower(),
                                                "application/octet-stream")
                    return {"content_type": ctype,
                            "base64": base64.b64encode(raw).decode()}
            raise FileNotFoundError(
                f"$file {node['$file']!r} not under any of: {bases}")
        return {k: _expand_files(v, bases) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_files(v, bases) for v in node]
    return node


def _load_case(relative: str) -> dict:
    path = FIXTURES / relative
    # $file (manifest.json): relative to the case's fixture dir
    # (boundary/cases/<name>/request.json -> boundary/), fallbacks for flat layouts.
    bases = [path.parent.parent.parent, FIXTURES, FIXTURES / "boundary"]
    return _expand_files(json.loads(path.read_text()), bases)


def _post(base_url: str, body: dict) -> tuple[int, Any]:
    request = urllib.request.Request(
        base_url.rstrip("/") + ENDPOINT,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            return error.code, json.loads(raw)
        except Exception:  # noqa: BLE001 - the raw head is the evidence
            return error.code, {"raw": raw[:300].decode(errors="replace")}


def _answers(body: Any) -> dict:
    answers = (body or {}).get("answers") if isinstance(body, dict) else None
    return answers if isinstance(answers, dict) else {}


def _error_fields(body: Any) -> tuple[str, str]:
    """(type, message) of an error body - the PR {error:{message,type}} shape."""
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        error = body["error"]
        return str(error.get("type", "")), str(error.get("message", ""))
    return "", json.dumps(body)[:160]


# ---------------------------------------------------------------- probes

def probe_images_4(base_url: str) -> tuple[bool, str]:
    status, body = _post(base_url, _load_case("boundary/cases/accept-images-4/request.json"))
    answers = _answers(body)
    if status != 200:
        return False, f"HTTP {status}, body={_error_fields(body)}"
    if "when" not in answers:
        return False, f"200 but answers lack 'when': {json.dumps(answers)[:160]}"
    return True, f"200, when={json.dumps(answers.get('when'))[:80]}"


def probe_financial_doc(base_url: str) -> tuple[bool, str]:
    case = FIXTURES / "receipts/case-02-invoice"
    status, body = _post(base_url, _load_case("receipts/case-02-invoice/request.json"))
    answers = _answers(body)
    if status != 200:
        return False, f"HTTP {status}, body={_error_fields(body)}"
    truth = json.loads((case / "expected.json").read_text())["ground_truth"]
    problems = []
    for key, want in truth.items():
        got = answers.get(key)
        # the ground truth compares the extracted VALUE - the answer is
        # the scalar envelope ({type, value, valid, ...}); a null value
        # (span-grounded rejection) is drift, not a match.
        if isinstance(got, dict):
            got = got.get("value")
        if isinstance(want, float):
            ok = isinstance(got, (int, float)) and abs(float(got) - want) < 1e-9
        else:
            ok = got == want
        if not ok:
            problems.append(f"{key}: want {json.dumps(want)}, got {json.dumps(got)}")
    if problems:
        return False, "ground_truth drift: " + "; ".join(problems)
    return True, f"200, ground_truth exact ({len(truth)} fields)"


def probe_pdf(base_url: str) -> tuple[bool, str]:
    status, body = _post(base_url, _load_case("boundary/cases/accept-pdf-4pages/request.json"))
    answers = _answers(body)
    if status != 200:
        return False, f"HTTP {status}, body={_error_fields(body)}"
    want = "Fixture PDF page 1 of 4"
    got = answers.get("first_line")
    if isinstance(got, dict):
        got = got.get("value")
    if got != want:
        return False, f"first_line: want {want!r}, got {json.dumps(got)}"
    return True, "200, first_line exact"


_STATE_ONLY_SPEC = {
    # The real-schema shape the view-chain generator pins
    # (gen_server_extraction_view_chain.py STATE_VARIANT_EXTRA): the
    # grounding._STATE_ONLY phrase, no negation, no _ROLE word.
    "supplier_name": {
        "type": "text",
        "instructions": "The supplier's name, from the accompanying state text only.",
    },
}


def probe_state_variants(base_url: str) -> tuple[bool, str]:
    receipt_image = _load_case("receipts/case-02-invoice/request.json")["images"][0]
    body = {
        "state": "Supplier: Northwind Traders. Reference: NW-4711. Currency: EUR.",
        "images": [receipt_image],
        "fields": _STATE_ONLY_SPEC,
    }
    status, response = _post(base_url, body)
    answers = _answers(response)
    if status != 200:
        return False, f"HTTP {status}, body={_error_fields(response)}"
    value = answers.get("supplier_name")
    if value is None or value == "":
        return False, f"200 but supplier_name missing/empty: {json.dumps(answers)[:160]}"
    note = ("value exact" if value == "Northwind Traders"
            else f"value {json.dumps(value)[:60]} (model-dependent, reported)")
    return True, f"200, state-variant answered: {note}"


def probe_no_mmproj_501(base_url: str) -> tuple[bool, str]:
    body = _load_case("boundary/cases/accept-images-4/request.json")
    status, response = _post(base_url, body)
    error_type, message = _error_fields(response)
    if status != 501:
        return False, f"HTTP {status} (want 501), body={message[:160]}"
    if "mmproj" not in message:
        return False, f"501 but the message lacks the mmproj contract: {message[:160]}"
    return True, f"501 NOT_SUPPORTED, type={error_type}"


def probe_oversized_400(base_url: str) -> tuple[bool, str]:
    status, body = _post(base_url, _load_case("boundary/cases/reject-pixels-over/request.json"))
    error_type, message = _error_fields(body)
    if status != 400:
        return False, f"HTTP {status} (want 400), body={message[:160]}"
    if message != "image dimensions are too large":
        return False, f"400 but the message drifts: {message[:160]}"
    return True, f"400, contract exact (type={error_type})"


_PROBES = {
    "images-4": probe_images_4,
    "financial-doc": probe_financial_doc,
    "pdf": probe_pdf,
    "state-variants": probe_state_variants,
    "no-mmproj-501": probe_no_mmproj_501,
    "oversized-400": probe_oversized_400,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:18941")
    parser.add_argument("--only", default="", help="comma-separated probe names")
    parser.add_argument("--expect-mmproj", action="store_true",
                        help="the server carries mmproj: skip no-mmproj-501")
    args = parser.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(_PROBES)
    if args.expect_mmproj:
        names = [n for n in names if n != "no-mmproj-501"]
    elif not args.only:
        # the without-mmproj server: media probes answer 501 - only the
        # 501 + boundary probes are meaningful there.
        names = [n for n in names if n in ("no-mmproj-501", "oversized-400")]
    unknown = [n for n in names if n not in _PROBES]
    if unknown:
        print(f"unknown probe(s): {unknown}", file=sys.stderr)
        return 2

    failures = 0
    for name in names:
        try:
            ok, detail = _PROBES[name](args.base_url)
        except Exception as error:  # noqa: BLE001 - a probe error is a FAIL
            ok, detail = False, f"{type(error).__name__}: {error}"
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        failures += 0 if ok else 1
    print(f"probed: {len(names)}  passed: {len(names) - failures}  failed: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
