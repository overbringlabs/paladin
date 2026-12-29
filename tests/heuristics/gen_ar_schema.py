#!/usr/bin/env python3
"""D7 ph1 dependency-closure goldens for the paladin ar_schema port.

The reference module (clairic_runtime/ar.py schema()) is the golden oracle,
imported as the real package (ar.py uses relative imports; the package
__init__ is light constants only). Outputs are recorded into
tests/heuristics/ar-schema.json; tests/test-ar-schema.cpp replays the
battery in C++ against tools/server/server-ar-schema.{h,cpp}.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_ar_schema.py \
        --ref /path/to/clairic_runtime [--out tests/heuristics/ar-schema.json]

Battery composition:
  - schema: the branch matrix - inventory short-circuit (incl. inventory
    specs carrying "type", truthy/non-bool flags, max_items 0/32/50 pinning
    that NO <=32 validation or clamping exists: contracts.py:101-106 and
    lists.py:18-22 own the nonnegative-int check), the object branch
    (empty/nested properties, required key order pinned against
    alphabetical, nullable truthiness variants), boolean, enum (null
    append rules, None-equality traps), and the scalar fall-through
    (text/number/integer flag/date/list/estimate/unknown -> the pinned
    number-kind quirk; minLength/maxLength/pattern/enum and
    minimum/maximum/exclusive*/enum copy sets in reference key order);
  - fuzz_schema: seeded random spec trees (depth <= 3, object/inventory/
    scalar mix, random flags and constraint keys, duplicate-prone
    property names - dict semantics pinned by the oracle).

Domain limits (module header + meta record them; out-of-domain input is not
recorded): specs are JSON objects with a "type" string for the
non-inventory branches (missing "type"/"properties"/"enum" payload and
non-object specs raise upstream); max_items non-int values are TypeError
crash-equivalents upstream (the contract layer validates before schema()
ever sees a spec).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FUZZ_SEED = 20261215

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path):
    """Import the real clairic_runtime package (ar.py uses relative
    imports; __init__ is light constants only)."""
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.ar as ar  # noqa: PLC0415
    return ar


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

# ---------------------------------------------------------------- structured battery

SCALAR_SPECS: list[dict[str, Any]] = [
    {"type": "text"},
    {"type": "text", "nullable": False},
    {"type": "text", "nullable": True},
    {"type": "text", "nullable": 0},        # falsy non-bool
    {"type": "text", "nullable": None},     # falsy null
    {"type": "text", "nullable": "yes"},    # truthy non-bool
    {"type": "text", "minLength": 1, "maxLength": 40},
    {"type": "text", "pattern": "^[A-Z]+$"},
    {"type": "text", "enum": ["a", "b", None]},
    {"type": "text", "integer": True},      # text wins: kind stays string
    {"type": "text", "integer": 0},         # falsy integer flag
    {"type": "number"},
    {"type": "number", "integer": True},    # -> integer kind
    {"type": "number", "integer": 0},       # falsy -> number kind
    {"type": "number", "integer": 2},       # truthy -> integer kind
    {"type": "number", "minimum": 0, "maximum": 100},
    {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 10,
     "enum": [1, 2]},
    {"type": "number", "nullable": False, "integer": True, "minimum": -1},
    {"type": "boolean"},
    {"type": "boolean", "nullable": False},
    {"type": "boolean", "nullable": 0},
    {"type": "enum", "enum": ["a", "b"]},
    {"type": "enum", "enum": ["a", None]},       # null present: no append
    {"type": "enum", "enum": [None]},            # null only: no append
    {"type": "enum", "enum": ["a", "b"], "nullable": False},
    {"type": "enum", "enum": ["a"], "nullable": 0},   # falsy: no append
    {"type": "enum", "enum": [1, True, "1"]},         # equality traps
    {"type": "date"},                             # -> number fall-through
    {"type": "list", "items": {"type": "text"}},  # -> number fall-through
    {"type": "estimate"},                         # -> number fall-through
    {"type": "weird-unknown"},                    # -> number fall-through
    {"type": "date", "integer": True},            # -> integer fall-through
]

OBJECT_SPECS: list[dict[str, Any]] = [
    {"type": "object", "properties": {}},
    {"type": "object", "nullable": False,
     "properties": {"zebra": {"type": "text"}, "alpha": {"type": "number"}}},
    {"type": "object",
     "properties": {"inner": {"type": "object",
                              "properties": {"x": {"type": "text"},
                                             "y": {"type": "boolean",
                                                   "nullable": False}},
                              "nullable": False},
                    "s": {"type": "text", "minLength": 2}}},
    {"type": "object",
     "properties": {"inv": {"_image_row_inventory": True, "max_items": 5}}},
    {"type": "object", "nullable": None,
     "properties": {"a": {"_image_row_inventory": False, "type": "text"}}},
]

INVENTORY_SPECS: list[dict[str, Any]] = [
    {"_image_row_inventory": True},
    {"_image_row_inventory": True, "max_items": 0},
    {"_image_row_inventory": True, "max_items": 50},  # no <=32 validation
    {"_image_row_inventory": True, "max_items": 32},
    {"_image_row_inventory": True, "type": "object",
     "properties": {"x": {"type": "text"}}},
    {"_image_row_inventory": True, "nullable": False},  # inventory ignores
    {"_image_row_inventory": False, "type": "text"},
    {"_image_row_inventory": None, "type": "text"},
    {"_image_row_inventory": 0, "type": "text"},
    {"_image_row_inventory": "yes", "max_items": 3},   # truthy non-bool
]

# ---------------------------------------------------------------- fuzz battery

def fuzz_specs(rng: random.Random, n: int = 350) -> list[dict[str, Any]]:
    types = ["text", "number", "boolean", "enum", "date", "list",
             "estimate", "weird"]

    def scalar() -> dict[str, Any]:
        t = rng.choice(types)
        s: dict[str, Any] = {"type": t}
        if t == "enum":
            s["enum"] = rng.sample(["a", "b", "c", None, 1, True],
                                   rng.randint(1, 3))
        if rng.random() < 0.5:
            s["nullable"] = rng.choice([True, False, 0, None, "yes"])
        if rng.random() < 0.4:
            s["integer"] = rng.choice([True, False, 0, 1, 2])
        if rng.random() < 0.3:
            s["minLength"] = rng.randint(0, 5)
        if rng.random() < 0.3:
            s["maxLength"] = rng.randint(5, 50)
        if rng.random() < 0.2:
            s["pattern"] = "^[a-z]+$"
        if rng.random() < 0.2:
            s["minimum"] = rng.choice([-5, 0, 1.5])
        if rng.random() < 0.2:
            s["maximum"] = rng.choice([5, 10.5])
        if rng.random() < 0.15:
            s["exclusiveMinimum"] = 0
        if rng.random() < 0.15:
            s["exclusiveMaximum"] = 10
        if rng.random() < 0.15 and t != "enum":
            s["enum"] = rng.sample(["x", "y", None], rng.randint(1, 2))
        return s

    def node(depth: int) -> dict[str, Any]:
        if depth > 0 and rng.random() < 0.35:
            if rng.random() < 0.5:
                props: dict[str, Any] = {}
                for i in range(rng.randint(0, 3)):
                    key = ("k%d" % i) if rng.random() < 0.5 \
                        else ("field_%d" % rng.randint(0, 99))
                    props[key] = node(depth - 1)
                s: dict[str, Any] = {"type": "object", "properties": props}
            else:
                s = {"_image_row_inventory": True}
                if rng.random() < 0.7:
                    s["max_items"] = rng.randint(0, 60)
                if rng.random() < 0.3:
                    s["type"] = rng.choice(["object", "text"])
            if rng.random() < 0.3:
                s["nullable"] = rng.choice([True, False])
            return s
        return scalar()

    return [node(3) for _ in range(n)]

# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime",
                        type=Path, help="clairic_runtime package directory")
    parser.add_argument("--out", default=None, type=Path,
                        help="golden output path (default: beside this generator)")
    args = parser.parse_args()
    ref_dir = args.ref.resolve()
    out = args.out or (HERE / "ar-schema.json")

    ref = load_ref(ref_dir)
    rng = random.Random(FUZZ_SEED)

    structured = (
        [{"spec": s, "expected": ref.schema(s)} for s in SCALAR_SPECS]
        + [{"spec": s, "expected": ref.schema(s)} for s in OBJECT_SPECS]
        + [{"spec": s, "expected": ref.schema(s)} for s in INVENTORY_SPECS]
    )
    sections = {
        "schema": structured,
        "fuzz_schema": [{"spec": s, "expected": ref.schema(s)}
                        for s in fuzz_specs(rng)],
    }
    golden = {
        "meta": {
            "module": "ar_schema",
            "reference": str(ref_dir / "ar.py"),
            "reference_sha256": sha256_file(ref_dir / "ar.py"),
            "image_rows_sha256": sha256_file(ref_dir / "image_rows.py"),
            "schema_sha256": sha256_file(ref_dir / "schema.py"),
            "domain": (
                "specs are JSON objects; missing type/properties/enum "
                "payload and non-object specs raise upstream (KeyError/"
                "AttributeError) and are out of domain; max_items "
                "validation is the contract layer's job (contracts.py:"
                "101-106), schema() performs no validation - pinned by "
                "max_items 0/32/50 inventory cases"
            ),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_ar_schema.py",
            "consumer": "tests/test-ar-schema.cpp",
        },
        "sections": sections,
    }
    out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    total = sum(len(v) for v in sections.values())
    print(f"wrote {out} ({total} cases across {len(sections)} sections)")
    for name, cases in sections.items():
        print(f"  {name}: {len(cases)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
