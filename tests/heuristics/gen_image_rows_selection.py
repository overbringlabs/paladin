#!/usr/bin/env python3
"""D7 ph1 dependency-closure goldens for the paladin image_rows selection port.

The reference module (clairic_runtime/image_rows.py - _words, _assignment,
_select) is the golden oracle. It is imported as the real package
(clairic_runtime.image_rows: the module uses relative imports and the
package __init__ is light constants only); outputs are recorded into
tests/heuristics/image-rows-selection.json. tests/test-image-rows-selection.cpp
replays the same battery in C++ against tools/server/server-image-rows.{h,cpp}.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_image_rows_selection.py \
        --ref /path/to/clairic_runtime [--out tests/heuristics/image-rows-selection.json]

Battery composition:
  - words: the pinned Unicode domain - a per-char sweep of every Latin-1
    supplement codepoint except U+00B5 (micro sign: casefolds to Greek mu,
    out of domain), the full ASCII printable sweep, the probed compatibility
    set (NBSP, ordinals, superscripts, vulgar fractions, U+FB00-U+FB06
    ligatures, U+FF01-U+FF5E fullwidth forms), separator chars (x, division,
    fraction slash, soft hyphen), label-like mixes and seeded fuzz;
  - assignment: structured MVVP cost matrices - empty, 1x1, 1xn, nxn ties,
    negatives, zero matrices, anti-diagonals, _select-shaped real+dummy
    structures, float-order-sensitive mixes (0.1/0.2/0.3, 1e16, 1e308
    extremes) and seeded differential fuzz. Domain asserted: rectangular
    matrices with width >= count - the reference itself does not terminate
    below it (documented in the module header, never recorded);
  - select: the empty-text_keys passthrough, exact/cross/no-match shapes,
    dummy-column conflicts, more-labels-than-proposals and vice versa, the
    proposal shape matrix (valid truthiness incl. non-bool, value None/
    non-dict/dict-with-missing-keys, non-string texts), word-boundary
    matching (incl. hyphen/space folding, the pinned Unicode domain,
    empty/whitespace-only labels) and seeded fuzz;

Domain limits (module header + meta record them; out-of-domain input is not
recorded): decomposed base+mark sequences (NFKC recomposition is not
modelled - precomposed input only), non-Latin scripts, combining marks,
emoji, and the probed casefold outliers (U+00B5, U+1E9E, U+0130, U+0149,
U+0345, Ohm/Angstrom signs).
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
    """Import the real clairic_runtime package: image_rows uses relative
    imports (`from . import MAX_OUTPUT_TOKENS`, `from .schema import
    MAX_LIST_ITEMS`) and the package __init__ is light constants only."""
    sys.path.insert(0, str(ref_dir.parent))
    import clairic_runtime.image_rows as image_rows  # noqa: PLC0415
    return image_rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

# ---------------------------------------------------------------- domain pools

# Latin-1 supplement sweep: every codepoint A0-FF except the micro sign
# (U+00B5, out of domain - casefolds to Greek mu). Letters fold, symbols and
# the pinned compatibility chars normalize; all deterministic under the
# port's modelled domain.
LATIN1_SWEEP = [chr(cp) for cp in range(0xA0, 0x100) if cp != 0x00B5]
ASCII_SWEEP = [chr(cp) for cp in range(0x20, 0x7F)]
COMPAT_CHARS = (
    ["\u00a0", "\u00aa", "\u00ba", "\u00b2", "\u00b3", "\u00b9",
     "\u00bc", "\u00bd", "\u00be"]
    + [chr(cp) for cp in range(0xFB00, 0xFB07)]
    + [chr(cp) for cp in range(0xFF01, 0xFF5F)]
)
SEPARATORS = ["\u00d7", "\u00f7", "\u2044", "\u00ad"]

MIXED = [
    "STRASSE", "Stra\u00dfe", "stra\u00dfe", "ss", "\u00df\u00df",
    "caf\u00e9 R\u00c9SUM\u00c9", "\ufb01le NAME", "\uff26\uff35\uff2c\uff2c\uff37\uff29\uff24\uff34\uff28",
    "fullwidth \uff34\uff25\uff33\uff34", "\u00bd cup \u00bc tsp \u00be",
    "\u00aa\u00ba ordinal", "Net \u00b3", "sup\u00b9 \u00b9", "a_b c-d.e",
    "x-ray", "don't STOP", "UPPER lower", "digit 5 \u00bd mix",
    "punct!@#$%^&*()_+", "tab\there\nnew", "  lead and trail  ",
    "\u00c6 \u00d0 \u00de \u00f8 \u00e5", "\ufb00\ufb01\ufb02 ligature run",
    "\uff46\uff55\uff4c\uff4c \uff57\uff49\uff44\uff54\uff48 \uff4d\uff49\uff58",
    "\u00a0nbsp\u00a0between", "euro \u20ac \u00a3 \u00a5", "degree \u00b0 c",
    "\u00a7 1 \u00a9 2 \u00ae", "\u00b1 \u00b6 \u00bb", "\u00bfque \u00e9?",
]

WORDS_FUZZ_ALPHABET = ASCII_SWEEP + LATIN1_SWEEP + COMPAT_CHARS + SEPARATORS

# ---------------------------------------------------------------- recorders

def record_words(ref, value: str) -> dict[str, Any]:
    return {"input": value, "expected": ref._words(value)}


def record_assignment(ref, costs: list[list[float]]) -> dict[str, Any]:
    # Domain guard: the reference does not terminate for width < count.
    assert not costs or len(costs[0]) >= len(costs), "width >= count required"
    return {"costs": costs, "expected": ref._assignment(costs)}


def record_select(ref, labels: list[str], proposals: list[dict[str, Any]],
                  text_keys: list[str]) -> dict[str, Any]:
    selected, conflicts = ref._select(labels, proposals, text_keys)
    return {
        "labels": labels,
        "proposals": proposals,
        "text_keys": text_keys,
        "expected_selected": selected,
        "expected_conflicts": conflicts,
    }

# ---------------------------------------------------------------- words battery

def words_cases(ref) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for ch in LATIN1_SWEEP:
        cases.append(record_words(ref, ch))
    for ch in ASCII_SWEEP:
        cases.append(record_words(ref, ch))
    for ch in COMPAT_CHARS:
        cases.append(record_words(ref, ch))
    for ch in SEPARATORS:
        cases.append(record_words(ref, ch))
    for s in MIXED:
        cases.append(record_words(ref, s))
    for s in ["", " ", "\t", "\n", "___", "0123456789", "  double   spaces  ",
              "a", "A", "\u00df", "SS", "ß", "SS"]:
        cases.append(record_words(ref, s))
    return cases


def fuzz_words(ref, rng: random.Random, n: int = 300) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for _ in range(n):
        k = rng.randint(0, 12)
        s = "".join(rng.choice(WORDS_FUZZ_ALPHABET) for _ in range(k))
        cases.append(record_words(ref, s))
    # token soup: word-like runs joined by domain separators
    tokens = ["Alpha", "b\u00e9ta", "\ufb01le", "\uff27\uff21\uff4d\uff41", "1", "½", "ß", "x", "_"]
    seps = [" ", "-", "\u00d7", "\u00ad", "\u00a0", "", ".", "/", "\t"]
    for _ in range(n // 3):
        parts = [rng.choice(tokens) for _ in range(rng.randint(1, 5))]
        s = ""
        for i, p in enumerate(parts):
            if i:
                s += rng.choice(seps)
            s += p
        cases.append(record_words(ref, s))
    return cases

# ---------------------------------------------------------------- assignment battery

def assignment_cases(ref) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    E8, E9 = 100000000.0, 1000000000.0
    structured = [
        [],                                     # empty -> []
        [[0.0]],                                # 1x1
        [[7.0, 1.0, 4.0]],                      # 1x3
        [[1.0, 5.0, 3.0, 2.0]],                 # 1x4
        [[1.0, 1.0], [1.0, 1.0]],               # all-tie 2x2
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],     # all-tie 2x3
        [[0.0, 1.0, 2.0], [1.0, 0.0, 2.0], [2.0, 1.0, 0.0]],   # symmetric
        [[-5.0, 3.0, 0.0], [2.0, -7.0, 4.0], [1.0, 1.0, -9.0]],  # negatives
        [[E9, 2.0], [3.0, E9]],                 # anti-diagonal
        [[E9, E9, E8, E8], [E9, E9, E8, E8]],   # dummy-heavy 2x4
        [[E9, E9, E8]],                         # 1x3 all-dummy-preferred
        # _select-shaped: rows = 10*|i-j| or E9, dummies at E8
        [[0.0, 10.0, E8, E8, E8],
         [10.0, 0.0, E8, E8, E8],
         [20.0, 10.0, E8, E8, E8]],
        [[E9, E9, E8, E8, E8],
         [E9, E9, E8, E8, E8]],
        [[0.0, 10.0, E8], [10.0, E9, E8], [E9, 0.0, E8]],
        # float-order-sensitive mixes (operation order is the contract)
        [[0.1, 0.2, 0.3], [0.2, 0.1, 0.3], [0.3, 0.3, 0.1]],
        [[1e16, 1.0, 0.5], [0.5, 1.0, 1e16], [1.0, 0.5, 1e16]],
        [[0.30000000000000004, 0.1], [0.1, 0.30000000000000004]],
        [[1e308, -1e308, 0.0], [1e-308, 0.0, 1e-308]],   # double extremes
        [[5.0, 1.0, 1.0], [1.0, 5.0, 1.0]],               # 2x3
        [[2.0, 2.0, 1.0], [2.0, 1.0, 2.0], [1.0, 2.0, 2.0]],  # tie symmetry
        [[-1.5, 2.25], [-2.25, -1.5]],
    ]
    for costs in structured:
        cases.append(record_assignment(ref, [list(map(float, row)) for row in costs] if costs else []))
    return cases


def fuzz_assignment(ref, rng: random.Random, n: int = 400) -> list[dict[str, Any]]:
    pool = [0, 1, -1, 2, -2, 0.5, -0.5, 0.1, 0.2, 0.3, 10, -10,
            100000000.0, 1000000000.0, -1000000000.0, 1e-9, 0.7]
    cases: list[dict[str, Any]] = []
    for _ in range(n):
        count = rng.randint(1, 4)
        width = count + rng.randint(0, 3)   # domain: width >= count
        costs = [[float(rng.choice(pool)) if rng.random() < 0.7
                  else round(rng.uniform(-1000, 1000), 6)
                  for _ in range(width)]
                 for _ in range(count)]
        cases.append(record_assignment(ref, costs))
    return cases

# ---------------------------------------------------------------- select battery

TEXT_POOL = ["Alpha Inc.", "Beta Corp", "TOTAL DUE", "net-30",
             "Stra\u00dfe food", "\ufb01le report",
             "\uff26\uff35\uff2c\uff2c\uff37\uff29\uff24\uff34\uff28",
             "\u00bd cup", "nothing here", "", "alphaX", "ALPH",
             "caf\u00e9", 5, None, True]
LABEL_POOL = ["ALPHA", "BETA", "TOTAL DUE", "NET 30", "STRASSE", "FILE",
              "FULLWIDTH", "\u00bd", "ZULU", "", "   ", "cafe", "1 2",
              "\u00a0", "alpha"]


def base_proposal(value: Any, valid: Any = True) -> dict[str, Any]:
    return {"valid": valid, "value": value, "tokens": 12}


def select_cases(ref) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    p0 = base_proposal({"name": "Alpha Inc.", "code": "A1"})
    p1 = base_proposal({"name": "Beta Corp", "code": "B2"})
    # passthrough: empty text_keys
    cases.append(record_select(ref, ["ALPHA", "BETA"], [p0, p1], []))
    cases.append(record_select(ref, ["A", "B", "C"], [p0, p1], []))
    cases.append(record_select(ref, [], [p0], []))
    cases.append(record_select(ref, ["A"], [], []))
    cases.append(record_select(ref, ["A"], [p0, p1], []))
    # exact match (diagonal, no conflicts)
    cases.append(record_select(ref, ["ALPHA", "BETA"], [p0, p1], ["name"]))
    # cross match (swap, no conflicts)
    cases.append(record_select(ref, ["ALPHA", "BETA"], [p1, p0], ["name"]))
    # no match anywhere -> dummy conflicts
    cases.append(record_select(ref, ["ZULU"], [base_proposal({"name": "nothing"})], ["name"]))
    # valid=false -> value ignored -> mismatch
    cases.append(record_select(ref, ["ALPHA"], [base_proposal({"name": "Alpha Inc."}, False)], ["name"]))
    # valid truthiness variants (non-bool; pipeline domain is bool, the
    # reference truthiness is the contract)
    for valid in [1, 0, "yes", "", None, [], [0]]:
        cases.append(record_select(ref, ["ALPHA"],
                                   [base_proposal({"name": "Alpha Inc."}, valid)], ["name"]))
    # value shapes: None / non-dict / dict
    for value in [None, [1, 2], "str", 5, True, {"name": "Alpha Inc."}]:
        cases.append(record_select(ref, ["ALPHA"], [base_proposal(value)], ["name"]))
    # missing text keys read as null (not a string -> never matches)
    cases.append(record_select(ref, ["A1"], [base_proposal({"name": "x"})], ["name", "code"]))
    cases.append(record_select(ref, ["A1"], [base_proposal({"code": "a1"})], ["name", "code"]))
    # non-string text values
    cases.append(record_select(ref, ["ALPHA"], [base_proposal({"name": 5})], ["name"]))
    cases.append(record_select(ref, ["ALPHA"], [base_proposal({"name": None})], ["name"]))
    # multi-key: match on any text key
    cases.append(record_select(ref, ["A1"], [base_proposal({"name": "x", "code": "a1"})], ["name", "code"]))
    # word-boundary matching: padded substring, not token equality
    cases.append(record_select(ref, ["ALPHA"], [base_proposal({"name": "alphaX"})], ["name"]))
    cases.append(record_select(ref, ["ALPH"], [base_proposal({"name": "alpha"})], ["name"]))
    cases.append(record_select(ref, ["NET 30"], [base_proposal({"name": "net-30"})], ["name"]))
    cases.append(record_select(ref, ["TOTAL DUE"], [base_proposal({"name": "total: due"})], ["name"]))
    # empty / whitespace-only labels never match
    cases.append(record_select(ref, [""], [p0], ["name"]))
    cases.append(record_select(ref, ["   "], [p0], ["name"]))
    cases.append(record_select(ref, ["\u00a0"], [p0], ["name"]))
    # unicode matching through the pinned domain
    cases.append(record_select(ref, ["STRASSE"], [base_proposal({"name": "Stra\u00dfe food"})], ["name"]))
    cases.append(record_select(ref, ["FILE"], [base_proposal({"name": "\ufb01le report"})], ["name"]))
    cases.append(record_select(ref, ["FULLWIDTH"],
                               [base_proposal({"name": "\uff26\uff35\uff2c\uff2c\uff37\uff29\uff24\uff34\uff28"})],
                               ["name"]))
    cases.append(record_select(ref, ["\u00bd"], [base_proposal({"name": "\u00bd cup"})], ["name"]))
    cases.append(record_select(ref, ["CAFE"], [base_proposal({"name": "caf\u00e9"})], ["name"]))
    # empty labels / proposals
    cases.append(record_select(ref, [], [p0], ["name"]))
    cases.append(record_select(ref, ["ALPHA"], [], ["name"]))
    # more labels than proposals: surplus rows land on dummies
    pA = base_proposal({"name": "Alpha Inc."})
    cases.append(record_select(ref, ["ALPHA", "ALPHA", "ALPHA"], [pA], ["name"]))
    # more proposals than labels: best column wins
    cases.append(record_select(ref, ["BETA"], [base_proposal({"name": "x"}), p1, p0], ["name"]))
    # identical-content proposals at different positions
    dup = base_proposal({"name": "Alpha Inc."})
    cases.append(record_select(ref, ["ALPHA"], [base_proposal({"name": "nothing"}), dup], ["name"]))
    return cases


def fuzz_select(ref, rng: random.Random, n: int = 400) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    key_pool = ["name", "code", "desc", "qty"]
    for _ in range(n):
        n_labels = rng.randint(0, 4)
        n_props = rng.randint(0, 4)
        labels = [rng.choice(LABEL_POOL) for _ in range(n_labels)]
        props: list[dict[str, Any]] = []
        for _ in range(n_props):
            shape = rng.random()
            valid = rng.choice([True, True, False, 1, 0, "yes", "", None])
            if shape < 0.15:
                value = rng.choice([None, [1, 2], "str", 5, True,
                                    {"name": "Alpha Inc.", "code": "A1"}])
            elif shape < 0.35:
                value = {"name": rng.choice(TEXT_POOL)}
            else:
                keys = rng.sample(key_pool, rng.randint(1, 3))
                value = {k: rng.choice(TEXT_POOL) for k in keys}
            props.append({"valid": valid, "value": value,
                          "tokens": rng.randint(0, 50)})
        text_keys = rng.sample(key_pool, rng.randint(0, 2))
        cases.append(record_select(ref, labels, props, text_keys))
    return cases

# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime",
                        type=Path, help="clairic_runtime package directory")
    parser.add_argument("--out", default=None, type=Path,
                        help="golden output path (default: beside this generator)")
    args = parser.parse_args()
    ref_dir = args.ref.resolve()
    out = args.out or (HERE / "image-rows-selection.json")

    ref = load_ref(ref_dir)
    rng = random.Random(FUZZ_SEED)

    sections = {
        "words": words_cases(ref),
        "assignment": assignment_cases(ref),
        "select": select_cases(ref),
        "fuzz_words": fuzz_words(ref, rng),
        "fuzz_assignment": fuzz_assignment(ref, rng),
        "fuzz_select": fuzz_select(ref, rng),
    }
    golden = {
        "meta": {
            "module": "image_rows_selection",
            "reference": str(ref_dir / "image_rows.py"),
            "reference_sha256": sha256_file(ref_dir / "image_rows.py"),
            "schema_sha256": sha256_file(ref_dir / "schema.py"),  # MAX_LIST_ITEMS origin
            "unicode_domain": (
                "ASCII printable + Latin-1 supplement U+00A0-U+00FF except "
                "U+00B5 micro sign + ligatures U+FB00-U+FB06 + fullwidth "
                "U+FF01-U+FF5E; out of domain (not recorded): decomposed "
                "base+mark sequences, non-Latin scripts, combining marks, "
                "emoji, U+1E9E/U+0130/U+0149/U+0345/Ohm/Angstrom"
            ),
            "assignment_domain": (
                "rectangular matrices with width >= count; the reference "
                "does not terminate below it (documented, never recorded)"
            ),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_image_rows_selection.py",
            "consumer": "tests/test-image-rows-selection.cpp",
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
