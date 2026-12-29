#!/usr/bin/env python3
"""Unicode class-table generator (L-20261215-03 rule 1: tables by generation,
never hand-transcribed or hand-scoped).

Probes CPython's character classification for EVERY codepoint 0x0000-0x10FFFF
and range-compresses the runs:

  space   - str.isspace()          (cross-checked against re \s)
  digit   - re \d, the Nd class    (cross-checked against unicodedata.category)
  nd_value- int(chr(cp)) for Nd codepoints (the ASCII-fold value)
  word    - re \w                  (cross-checked against isalnum-or-underscore)
  isdigit - str.isdigit()          (Nd + digit-property characters)
  alpha   - str.isalpha()          (the L* categories; cross-checked against
                                    unicodedata.category - recorded equivalence)
  upper   - chr(cp).upper()        (sparse map: the codepoints whose upper()
                                    differs from identity - multi-character
                                    expansions included, e.g. U+00DF -> "SS")

Outputs (one probe pass, byte-stable):
  tools/server/server-unicode-classes-data.inc - the compiled range table the
      shared utility (tools/server/server-unicode-classes.cpp) binary-searches,
      plus the sparse upper map (binary-searched the same way).
  tests/heuristics/unicode-classes.json - golden: meta provenance (python/
      platform/cross-check counts/ranges sha256/upper-map count), the full
      range table, the sparse upper map, and the differential battery: every
      range boundary plus seeded samples plus upper corners, each pinned
      against the Python probe result. The replay test
      (tests/test-unicode-classes.cpp) compares the utility's compiled tables
      against both: battery vs probe (oracle spot-check) and full-domain
      sweeps vs the recorded ranges/upper map (completeness).

usage: gen_unicode_classes.py [--inc PATH] [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_INC = HERE.parent.parent / "tools" / "server" / "server-unicode-classes-data.inc"
DEFAULT_OUT = HERE / "unicode-classes.json"

CP_MAX = 0x10FFFF
F_SPACE = 1
F_DIGIT = 2
F_WORD = 4
F_ISDIGIT = 8
F_SCUR    = 16
F_ALPHA   = 32
SEED = 20261215

RE_S = re.compile(r"\s")
RE_D = re.compile(r"\d")
RE_W = re.compile(r"\w")


def probe(cp: int) -> tuple[int, int | None]:
    """(flags, nd_value) for one codepoint - the Python oracle itself."""
    ch = chr(cp)
    flags = 0
    value = None
    if ch.isspace():
        flags |= F_SPACE
    if RE_D.match(ch):
        flags |= F_DIGIT
        value = int(ch)  # Nd always has a decimal value (probed)
    if RE_W.match(ch):
        flags |= F_WORD
    if ch.isdigit():
        flags |= F_ISDIGIT
    if unicodedata.category(ch) == "Sc":
        flags |= F_SCUR
    if ch.isalpha():
        flags |= F_ALPHA
    return flags, value


def cross_check(cp: int, flags: int) -> tuple[bool, bool, bool, bool]:
    """The four equivalence probes recorded in meta (all 0-mismatch by the
    design of CPython's predicates; recorded, not assumed)."""
    ch = chr(cp)
    # strict: both predicates must agree per codepoint
    s_ok = bool(ch.isspace()) == bool(RE_S.match(ch))
    d_ok = bool(RE_D.match(ch)) == (unicodedata.category(ch) == "Nd")
    w_ok = bool(RE_W.match(ch)) == (ch.isalnum() or ch == "_")
    a_ok = bool(ch.isalpha()) == (unicodedata.category(ch)[0] == "L")
    return s_ok, d_ok, w_ok, a_ok


def build_ranges() -> tuple[list[tuple[int, int, int, int]], list[tuple[int, str]], dict]:
    runs: list[list] = []  # [lo, hi, flags, nd0]
    upper: list[tuple[int, str]] = []  # sparse map: cp -> upper() where it differs
    cross = {"space_vs_re_s": 0, "digit_vs_Nd": 0,
             "word_vs_isalnum_or_underscore": 0, "alpha_vs_category_L": 0}
    # runs merge while flags match; Nd runs additionally require value
    # contiguity (value(cp) == nd0 + (cp - lo)), else the fold would drift.
    for cp in range(CP_MAX + 1):
        flags, value = probe(cp)
        ch = chr(cp)
        up = ch.upper()
        if up != ch:
            upper.append((cp, up))
        s_ok, d_ok, w_ok, a_ok = cross_check(cp, flags)
        cross["space_vs_re_s"] += not s_ok
        cross["digit_vs_Nd"] += not d_ok
        cross["word_vs_isalnum_or_underscore"] += not w_ok
        cross["alpha_vs_category_L"] += not a_ok
        last = runs[-1] if runs else None
        merge = (
            last is not None
            and last[2] == flags
            and (flags & F_DIGIT == 0 or value == last[3] + (cp - last[0]))
        )
        if merge:
            runs[-1][1] = cp
        else:
            runs.append([cp, cp, flags, value if value is not None else 0])
    return ([(lo, hi, f, nd) for (lo, hi, f, nd) in runs], upper, cross)


def battery_cases(runs: list[tuple[int, int, int, int]]) -> list[dict]:
    rng = random.Random(SEED)
    cases: dict[int, str] = {}

    def add(cp: int, origin: str) -> None:
        cp = max(0, min(CP_MAX, cp))
        if cp not in cases:
            cases[cp] = origin

    # every range boundary: lo-1, lo, hi, hi+1
    for (lo, _hi, _f, _nd) in runs:
        add(lo - 1, "boundary")
        add(lo, "boundary")
        add(_hi, "boundary")
        add(_hi + 1, "boundary")
    # seeded uniform samples
    for _ in range(1200):
        add(rng.randrange(0, CP_MAX + 1), "sample")
    # stratified samples per class (dense where the classes are sparse)
    for (lo, hi, _f, _nd) in runs:
        for _ in range(2):
            add(rng.randint(lo, hi), "class-sample")
    # the ASCII corner the swap fixes: underscore is \w, digits carry values
    for cp in (0x5F, 0x30, 0x39, 0x41, 0x7A, 0x24, 0x20, 0x1C, 0x3A):
        add(cp, "corner")
    # upper-map corners: multi-char expansions and the ASCII-fold divergences
    # the grounding currency-prefix check depends on (long s, Kelvin sign,
    # dotless i/j, ligatures, final sigma, I-with-dot-above, plain a->A)
    for cp in (0x00DF, 0x017F, 0x212A, 0x0131, 0x0237, 0xFB01, 0xFB03,
               0x03C2, 0x0130, 0x0061):
        add(cp, "upper-corner")

    out = []
    for cp in sorted(cases):
        flags, value = probe(cp)
        ch = chr(cp)
        up = ch.upper()
        out.append({
            "cp": cp,
            "origin": cases[cp],
            "space": bool(flags & F_SPACE),
            "digit": bool(flags & F_DIGIT),
            "word": bool(flags & F_WORD),
            "isdigit": bool(flags & F_ISDIGIT),
            "scur": bool(flags & F_SCUR),
            "alpha": bool(flags & F_ALPHA),
            "nd_value": value,
            "upper": [ord(c) for c in up] if up != ch else None,
        })
    return out


def render_inc(runs: list[tuple[int, int, int, int]],
               upper: list[tuple[int, str]], python: str) -> str:
    upper_max = max((len(up) for (_cp, up) in upper), default=1)
    lines = [
        "// GENERATED by tests/heuristics/gen_unicode_classes.py - DO NOT EDIT.",
        f"// Probe: CPython {python}, full domain 0x0000-0x10FFFF,",
        "// predicates: str.isspace / re \\d (Nd, int() value) / re \\w / str.isdigit /",
        "// unicodedata.category == 'Sc' (currency symbols) / str.isalpha /",
        "// chr(cp).upper() (sparse map - the codepoints whose upper differs).",
        "// Gaps between ranges classify as all-false (OTHER). nd0 is the decimal",
        "// value of lo; inside an F_DIGIT run the value increases by one per codepoint.",
        "#include <cstdint>",
        "#include <cstddef>",
        "",
        "namespace uc_data {",
        "",
        "enum flags : uint8_t {",
        "    F_SPACE   = 1,",
        "    F_DIGIT   = 2,",
        "    F_WORD    = 4,",
        "    F_ISDIGIT = 8,",
        "    F_SCUR    = 16,",
        "    F_ALPHA   = 32,",
        "};",
        "",
        "struct range {",
        "    uint32_t lo;",
        "    uint32_t hi;",
        "    uint8_t flags;",
        "    uint8_t nd0;",
        "};",
        "",
        "static const range ranges[] = {",
    ]
    for (lo, hi, f, nd) in runs:
        lines.append(f"    {{0x{lo:06X}, 0x{hi:06X}, {f}, {nd}}},")
    lines += [
        "};",
        "",
        f"static constexpr size_t count = sizeof(ranges) / sizeof(ranges[0]);",
        "",
        "// Sparse str.upper() map: the codepoints whose upper() differs from",
        "// identity (sorted by cp - the utility binary-searches it). cps holds",
        "// the upper-mapped codepoints (len of them; the array pads with zeros).",
        f"static constexpr size_t upper_max = {upper_max};",
        "",
        "struct upper_entry {",
        "    uint32_t cp;",
        "    uint32_t len;",
        "    uint32_t cps[upper_max];",
        "};",
        "",
        "static const upper_entry upper_map[] = {",
    ]
    for (cp, up) in upper:
        cps = ", ".join(f"0x{ord(c):04X}" for c in up)
        lines.append(f"    {{0x{cp:06X}, {len(up)}, {{{cps}}}}},")
    lines += [
        "};",
        "",
        f"static constexpr size_t upper_count = sizeof(upper_map) / sizeof(upper_map[0]);",
        "",
        "}  // namespace uc_data",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inc", default=str(DEFAULT_INC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    runs, upper, cross = build_ranges()
    battery = battery_cases(runs)

    inc_path = Path(args.inc)
    inc_path.write_text(render_inc(runs, upper, platform.python_version()))
    inc_sha = hashlib.sha256(inc_path.read_bytes()).hexdigest()

    meta = {
        "module": "unicode_classes",
        "generator": "tests/heuristics/gen_unicode_classes.py",
        "consumers": [
            "tools/server/server-unicode-classes.cpp",
            "tests/test-unicode-classes.cpp",
            "tools/server/server-printed-numbers.cpp (regex-subject normalization,",
            "split-scanner word boundaries, prepare child-suffix isdigit gate)",
            "tools/server/server-printed-temporal.cpp (instruction normalization)",
            "tools/server/server-grounding.cpp (numeral sign walks: currency",
            "symbols and accounting detection - resume#5; Source._document_number_span",
            "prefix isalpha/upper - GEN-2b)",
        ],
        "probes": {
            "space": "chr(cp).isspace()",
            "digit": "re.compile(r'\\d').match(chr(cp)) - the Nd class",
            "nd_value": "int(chr(cp)) for Nd codepoints",
            "word": "re.compile(r'\\w').match(chr(cp))",
            "isdigit": "chr(cp).isdigit()",
            "scur": "unicodedata.category(chr(cp)) == 'Sc' - the currency-symbol class (no regex equivalent; probed directly)",
            "alpha": "chr(cp).isalpha() - the L* categories",
            "upper": "chr(cp).upper() - sparse map of the codepoints whose upper() differs from identity",
        },
        "cross_checks": cross,
        "domain": [0, CP_MAX],
        "ranges_count": len(runs),
        "upper_map_count": len(upper),
        "battery_count": len(battery),
        "ranges_sha256": inc_sha,
        "fuzz_seed": SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "generated": str(date.today()),
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(
        {"meta": meta,
         "ranges": [[lo, hi, f, nd] for (lo, hi, f, nd) in runs],
         "upper_map": [[cp, [ord(c) for c in up]] for (cp, up) in upper],
         "battery": battery},
        indent=1) + "\n")
    print(f"wrote {inc_path} ({len(runs)} ranges, {len(upper)} upper entries) "
          f"and {out_path} ({len(battery)} battery cases)")
    if any(cross.values()):
        print("WARNING: cross-check mismatches:", cross, file=sys.stderr)


if __name__ == "__main__":
    main()
