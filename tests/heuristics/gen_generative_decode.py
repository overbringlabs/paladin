#!/usr/bin/env python3
"""D5 generative-decode contract goldens for the paladin S12b port.

The reference (clairic_runtime/native.py _generate/_grammar/_ConstrainedScores,
backend.py score_ids + p_null/p_excluded consumption, __init__.py /
image_rows.py / backend.py caps) is the golden oracle. Unlike the S11 pure
modules, the decode path is model-backed: the generator CANNOT run the
reference _generate (torch backbone + xgrammar + a working transformers
qwen3_5 stack), so it records, with source-line provenance:

  - step_oracle: the _ConstrainedScores capture semantics replayed through
    torch (the class is ast-extracted from native.py and exec'd standalone -
    it only needs torch + a callable processor). A fake LogitsProcessor
    mirrors the xgrammar contract (call(input_ids, scores) -> masked scores);
    the recorded chosen/first values pin log_softmax, first-index argmax
    tie-breaking, first-step-only capture, -inf rows and the duplicate
    score_ids shape. tests/test-generative-decode.cpp drives the ported loop
    core with the same rows/masks and compares (1e-5 tolerance: the
    reference computes float32 log_softmax, .tolist() promotes to float64).
  - accounting: the _generate stop-scan/slice/finish semantics (native.py
    :404-417, :429-433) replayed as a minimal mirror over synthetic token
    streams; the C++ battery drives run_constrained_decode with mock
    forward logits and compares.
  - grammar_ebnf / grammar_json_schema / grammar_dispatch: the reference
    grammar EMIT side (source_sums._grammar over candidate batteries,
    ar.schema over field specs, text_ar.py:63 json_schema fallback shape)
    plus the _grammar dispatch matrix (native.py:294-306) with the exact
    :306 error string pinned from source. xgrammar compile parity is NOT
    replayed (needs a HF tokenizer + the model stack); the C++ battery
    compiles the same strings through GBNM and the model-backed smoke runs
    the real thing.
  - caps / error_strings / p_null_shape: constants and messages pinned by
    regex from the reference source (line numbers recorded; the generator
    fails if a pin moves).

usage: python3 tests/heuristics/gen_generative_decode.py --ref <clairic_runtime dir>
       [--out tests/heuristics/generative-decode.json]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import platform
import random
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261216

REF_FILES = [
    "native.py",
    "backend.py",
    "source_sums.py",
    "ar.py",
    "__init__.py",
    "image_rows.py",
    "text_ar.py",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.source_sums + .ar with their package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    import importlib
    importlib.import_module("clairic_runtime.model")  # torch pull-in, as the reference does
    return importlib


def pin_string(text: str, pattern: str, name: str) -> dict[str, Any]:
    """Pin a literal from the reference source; fail loudly if it moved."""
    m = re.search(pattern, text)
    if m is None:
        raise SystemExit(f"pin failed: {name} (pattern {pattern!r})")
    return {"value": m.group(1), "line": text[: m.start()].count("\n") + 1}


def enc_float(x: float) -> Any:
    """JSON-safe float: non-finite values ride as strings (nlohmann cannot
    parse Infinity/NaN literals)."""
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x)


# --------------------------------------------------------------------------
# _ConstrainedScores oracle (ast-extracted from native.py; torch only)
# --------------------------------------------------------------------------

def load_constrained_scores(native_path: Path) -> Any:
    src = native_path.read_text()
    tree = ast.parse(src)
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_ConstrainedScores"
    )
    segment = ast.get_source_segment(src, cls)
    namespace: dict[str, Any] = {"torch": torch, "Any": object}
    exec(compile(segment, "<native._ConstrainedScores>", "exec"), namespace)
    return namespace["_ConstrainedScores"]


class FakeLogitsProcessor:
    """Mirrors the xgrammar LogitsProcessor contract (native.py:376-378):
    call(input_ids, scores) -> masked scores; disallowed positions -inf."""

    prefilled = False

    def __init__(self, allowed: list[int]) -> None:
        self.allowed = list(allowed)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        masked = torch.full_like(scores, float("-inf"))
        if self.allowed:
            masked[:, self.allowed] = scores[:, self.allowed]
        return masked


def replay_constrained(
    cs_cls: Any, rows: list[list[float]], allowed: list[int],
    score_ids: list[int], n_steps: int,
) -> dict[str, Any]:
    """Drive the reference _ConstrainedScores exactly as _generate does
    (native.py:379-382 construct, :390 per-step call, :398 finalize)."""
    proc = FakeLogitsProcessor(allowed)
    scores = cs_cls(proc, score_ids=list(score_ids), size=1)
    for k in range(n_steps):
        input_ids = torch.zeros(1, k + 1, dtype=torch.long)
        tensor = torch.tensor([rows[k]], dtype=torch.float32)
        scores(input_ids, tensor.clone())
    scores.finalize()
    chosen = scores.chosen[0]   # [(float logprob, int token, None)]
    first = scores.first[0]
    return {
        "chosen": [[enc_float(lp), int(tok)] for (lp, tok, _pad) in chosen],
        "first": [[enc_float(lp), int(tok)] for (lp, tok, _pad) in first],
    }


def step_oracle_cases(cs_cls: Any) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, rows: list[list[float]], allowed: list[int],
            score_ids: list[int], n_steps: int) -> None:
        expected = replay_constrained(cs_cls, rows, allowed, score_ids, n_steps)
        cases.append({
            "name": name,
            "n_logits": len(rows[0]),
            "rows": [[enc_float(v) for v in row] for row in rows],
            "allowed": allowed,
            "score_ids": score_ids,
            "n_steps": n_steps,
            "expected_chosen": expected["chosen"],
            "expected_first": expected["first"],
        })

    # curated: the semantics the port must reproduce
    add("basic-masked-argmax", [[1.0, 5.0, 2.0, 3.0, -1.0]], [0, 2, 3], [0, 3], 1)
    add("tie-first-index", [[3.0, 9.0, 0.1, 3.0, -2.0]], [0, 2, 3], [0, 3], 1)
    add("multi-step-first-only",
        [[1.0, 5.0, 2.0, 3.0, -1.0], [3.0, 9.0, 0.1, 3.0, -2.0]], [0, 2, 3], [0, 3], 2)
    add("score-id-rejected", [[1.0, 5.0, 2.0, 3.0, -1.0]], [0, 2, 3], [1, 3], 1)
    add("duplicate-score-ids", [[1.0, 5.0, 2.0, 3.0]], [0, 2, 3], [2, 2, 0], 1)
    add("single-allowed", [[0.5, 0.25, 7.0, 0.125]], [2], [0, 2], 1)
    add("negative-logits", [[-1.0, -5.0, -2.0, -3.0]], [0, 1, 2, 3], [3], 1)
    add("raw-negative-inf", [[float("-inf"), 2.0, float("-inf"), 1.0]], [0, 1, 2, 3], [1], 1)
    # dead end: everything masked -> torch log_softmax row is all-NaN,
    # argmax keeps index 0 (documented edge, unreachable behind the
    # extraction grammar family)
    add("all-masked-deadend", [[1.0, 2.0, 3.0]], [], [0, 1, 2], 1)

    # seeded differential fuzz
    rng = random.Random(FUZZ_SEED)
    for k in range(10):
        n = rng.randint(4, 12)
        ns = rng.randint(1, 3)
        rows = [
            [rng.choice([rng.uniform(-6.0, 6.0), float("-inf"), 0.0]) for _ in range(n)]
            for _ in range(ns)
        ]
        allowed = sorted(rng.sample(range(n), rng.randint(1, n)))
        score_ids = [rng.randrange(n) for _ in range(rng.randint(1, 3))]
        add(f"fuzz-{k}", rows, allowed, score_ids, ns)

    return cases


# --------------------------------------------------------------------------
# accounting oracle (native.py:404-417 stop-scan/slice + :429-433 meta mirror)
# --------------------------------------------------------------------------

def account_stream(stream: list[int], stop_ids: list[int], cap: int) -> dict[str, Any]:
    output: list[int] = []
    for token in stream[:cap]:
        output.append(token)
        if stop_ids and token in stop_ids:
            return {
                "output_ids": output,
                "completion_tokens": len(output),  # :433, including EOS
                "finish_reason": {"type": "stop", "matched": output[-1]},  # :429-431
                "text_ids": output[:-1],          # :416
            }
    return {
        "output_ids": output,
        "completion_tokens": len(output),
        "finish_reason": {"type": "length"},      # :432
        "text_ids": output,
    }


def accounting_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name: str, stream: list[int], stop_ids: list[int], cap: int) -> None:
        cases.append({
            "name": name,
            "stream": stream,
            "stop_token_ids": stop_ids,
            "cap": cap,
            "n_logits": 40,
            "expected": account_stream(stream, stop_ids, cap),
        })

    add("stop-mid-stream", [5, 9, 31, 7], [31], 256)
    add("stop-final-step", [5, 31], [31], 256)
    add("stop-first-token", [31, 5], [31], 256)
    add("cap-reached-length", [5, 9, 7, 3, 11], [31], 3)
    add("cap-equals-stream", [5, 9], [31], 2)
    add("empty-stop-set-runs-to-cap", [5, 9], [], 2)
    add("longer-than-cap-ignored", [5, 9, 31], [31], 2)  # stop beyond cap
    return cases


# --------------------------------------------------------------------------
# grammar emit + dispatch batteries
# --------------------------------------------------------------------------

EBNF_ID_BATTERIES: list[tuple[str, list[str]]] = [
    ("single", ["12345"]),
    ("multi", ["12345", "678"]),
    ("quote-escape", ['a"b']),
    ("unicode", ["Né", "N\"0", "N\\1"]),
    ("many", [str(1000 + i) for i in range(8)]),
]

JSON_SCHEMA_SPECS: list[tuple[str, dict[str, Any]]] = [
    ("boolean-nullable", {"type": "boolean", "nullable": True}),
    ("boolean-required", {"type": "boolean", "nullable": False}),
    ("number", {"type": "number", "instructions": "The total amount"}),
    ("text", {"type": "text", "instructions": "The party name"}),
    ("object", {
        "type": "object",
        "instructions": "The receipt header",
        "properties": {
            "merchant": {"type": "text", "instructions": "The merchant"},
            "total": {"type": "number", "instructions": "The total"},
        },
    }),
    ("enum", {"type": "text", "enum": ["red", "amber", "green"], "nullable": True}),
]


def grammar_ebnf_cases(ref: Any) -> list[dict[str, Any]]:
    source_sums = ref.import_module("clairic_runtime.source_sums")
    cases = []
    for name, ids in EBNF_ID_BATTERIES:
        candidates = [{"id": i} for i in ids]
        cases.append({
            "name": name,
            "ids": ids,
            "ebnf": source_sums._grammar(candidates),
        })
    return cases


def grammar_json_schema_cases(ref: Any) -> list[dict[str, Any]]:
    ar = ref.import_module("clairic_runtime.ar")
    cases = []
    for name, spec in JSON_SCHEMA_SPECS:
        schema = ar.schema(spec)
        cases.append({
            "name": name,
            "spec": spec,
            # text_ar.py:63 fallback shape: json.dumps of ar.schema output
            "json_schema_text": json.dumps(schema),
            "json_schema_object": schema,
        })
    return cases


def grammar_dispatch_cases(
    ebnf_cases: list[dict[str, Any]],
    json_cases: list[dict[str, Any]],
    dispatch_error: str,
) -> list[dict[str, Any]]:
    gbnf = ebnf_cases[0]["ebnf"]
    schema_text = json_cases[0]["json_schema_text"]
    schema_obj = json_cases[1]["json_schema_object"]
    return [
        {"name": "ebnf-only", "parameters": {"ebnf": gbnf},
         "expect": "ebnf-verbatim", "gbnf": gbnf},
        {"name": "json-schema-string", "parameters": {"json_schema": schema_text},
         "expect": "converts", "contains": "true"},
        {"name": "json-schema-object", "parameters": {"json_schema": schema_obj},
         "expect": "converts", "contains": "true"},
        # native.py:295-304 check order: json_schema wins over ebnf
        {"name": "precedence-both",
         "parameters": {"ebnf": 'root ::= "verbatim"\n', "json_schema": schema_obj},
         "expect": "converts", "contains": "true"},
        {"name": "missing", "parameters": {}, "expect": "error", "error": dispatch_error},
        {"name": "regex-only", "parameters": {"regex": "^a$"},
         "expect": "error", "error": dispatch_error},
        {"name": "ebnf-empty-string", "parameters": {"ebnf": ""},
         "expect": "error", "error": dispatch_error},
        {"name": "null-values", "parameters": {"ebnf": None, "json_schema": None},
         "expect": "error", "error": dispatch_error},
        {"name": "unknown-key", "parameters": {"other": "x"},
         "expect": "error", "error": dispatch_error},
    ]


def p_null_shape(backend_text: str, null_error: str, excluded_error: str,
                 threshold: float) -> dict[str, Any]:
    """backend.py:331-355 consumption shape: p = exp(min(0.0, score)) with the
    omission guards. The conversion itself is the Wave 2 prediction layer's;
    recorded here as contract data."""
    samples = []
    for score in [0.0, -0.1, -1e-06, -5.0, float("-inf")]:
        samples.append([enc_float(score), math.exp(min(0.0, score))])
    return {
        "formula": "exp(min(0.0, score))",
        "samples": samples,
        "guards": {
            "omit_threshold": threshold,
            "reject_when": "score is None or math.isnan(score) or score > omit_threshold",
            "null_error": null_error,
            "excluded_error": excluded_error,
        },
        "score_ids_shape": "one (logprob, token_id) entry per score_ids element, "
                           "in score_ids order (backend.py:964-966: null [+ false])",
    }


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path, default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="clairic_runtime package directory (the reference tree)")
    parser.add_argument("--out", type=Path, default=HERE / "generative-decode.json")
    args = parser.parse_args()

    ref_dir = args.ref
    ref = load_ref(ref_dir)

    native_text = (ref_dir / "native.py").read_text()
    backend_text = (ref_dir / "backend.py").read_text()
    init_text = (ref_dir / "__init__.py").read_text()
    image_rows_text = (ref_dir / "image_rows.py").read_text()

    cs_cls = load_constrained_scores(ref_dir / "native.py")

    dispatch_error = pin_string(
        native_text, r'"(Extraction continuations require a JSON schema, regex, or grammar)"',
        "native.py:306 dispatch error")["value"]
    consistency_error = pin_string(
        native_text, r'"(Generated tokens differ from constrained confidence scores)"',
        "native.py:421 consistency error")["value"]
    deterministic_error = pin_string(
        native_text, r'"(Clairic extraction uses deterministic decoding)"',
        "native.py:347 deterministic decoding guard")
    null_error = pin_string(
        backend_text, r'"(Transformers omitted a valid null-token log probability)"',
        "backend.py null omission guard")["value"]
    excluded_error = pin_string(
        backend_text, r'"(Transformers omitted a valid row-exclusion log probability)"',
        "backend.py row-exclusion omission guard")["value"]
    threshold = float(re.search(r"score > (1e-0[0-9])", backend_text).group(1))
    cap_ordinary = int(re.search(r"^MAX_OUTPUT_TOKENS = (\d+)", init_text, re.M).group(1))
    cap_inventory = int(re.search(r"^INVENTORY_OUTPUT_TOKENS = (\d+)", image_rows_text, re.M).group(1))
    cap_receipt = int(re.search(r'"_ar_max_output_tokens": (\d+)', backend_text).group(1))

    ebnf_cases = grammar_ebnf_cases(ref)
    json_cases = grammar_json_schema_cases(ref)

    goldens = {
        "meta": {
            "module": "generative_decode",
            "reference": str(ref_dir / "native.py"),
            "reference_sha256": {
                name: sha256_file(ref_dir / name) for name in REF_FILES
            },
            "constants": {
                "max_output_tokens_ordinary": cap_ordinary,
                "inventory_output_tokens": cap_inventory,
                "ar_max_output_tokens_receipt": cap_receipt,
            },
            "error_strings": {
                "grammar_dispatch": pin_string(
                    native_text,
                    r'"(Extraction continuations require a JSON schema, regex, or grammar)"',
                    "dispatch error"),
                "consistency": pin_string(
                    native_text,
                    r'"(Generated tokens differ from constrained confidence scores)"',
                    "consistency error"),
                "deterministic_decoding": pin_string(
                    native_text,
                    r'"(Clairic extraction uses deterministic decoding)"',
                    "deterministic guard"),
                "null_omission": pin_string(
                    backend_text,
                    r'"(Transformers omitted a valid null-token log probability)"',
                    "null omission"),
                "exclusion_omission": pin_string(
                    backend_text,
                    r'"(Transformers omitted a valid row-exclusion log probability)"',
                    "exclusion omission"),
            },
            "p_null_shape": p_null_shape(backend_text, null_error, excluded_error, threshold),
            "caps": {
                "accepted": [cap_ordinary, cap_inventory, cap_receipt],
                "rejected": [0, 7, 255, 257, 1024, -1, cap_inventory + 1],
                "citations": [
                    "__init__.py:4 MAX_OUTPUT_TOKENS (ordinary)",
                    "image_rows.py:11 INVENTORY_OUTPUT_TOKENS (inventory)",
                    'backend.py:1220 "_ar_max_output_tokens": 8 (receipt selector)',
                ],
            },
            "note": "xgrammar compile parity is not replayed (needs the HF tokenizer + "
                    "model stack); GBNM compiles the same emitted strings in the C++ "
                    "battery and the model-backed smoke.",
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_generative_decode.py",
            "consumer": "tests/test-generative-decode.cpp",
        },
        "sections": {
            "grammar_ebnf": ebnf_cases,
            "grammar_json_schema": json_cases,
            "grammar_dispatch": grammar_dispatch_cases(
                ebnf_cases, json_cases, dispatch_error),
            "step_oracle": step_oracle_cases(cs_cls),
            "accounting": accounting_cases(),
        },
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in goldens["sections"].items()}
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())