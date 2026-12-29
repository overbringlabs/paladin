#!/usr/bin/env python3
"""D7 ph2 S11e Cluster A goldens for the paladin html_rows port.

The reference module (clairic_runtime/html_rows.py) is the golden oracle:
this generator loads it standalone and records tables() outputs for a fixed
battery. tests/test-html-rows.cpp replays the same battery in C++ against
the ported tools/server/server-html-rows.{h,cpp} and deep-compares.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_html_rows.py --ref /path/to/clairic_runtime \
        [--out tests/goldens/html-rows.json]

    python3 tests/heuristics/gen_html_rows.py --emit-entities
        -> the C++ html5 entity table block spliced into server-html-rows.cpp
           (CPython html/entities.py provenance is recorded in the golden meta).

Battery composition:
  - fixture states: every distinct "state" string under tests/fixtures/**/*.json
    through tables() (the realistic corpus distribution);
  - table_shapes: the accepted-shape matrix (nesting, spans, structure,
    closing, span-matching quirks, attribute gating: hidden/aria-hidden/
    style/rowspan/colspan, br-family markers, cdata script/style);
  - entity_edges: html.unescape matrices (named/longest-prefix/numeric,
    the CPython 3.10.13 decimal digit limit 4300 with leading zeros,
    hex unlimited, invalid codepoints, surrogates, > 0x10FFFF);
  - tokenizer_edges: markup paths (comments, PIs, declarations, marked
    sections incl. the AssertionError raises, bogus comments, unterminated
    tags, malformed endtags, attribute shapes, position-critical slices);
  - seeded differential fuzz: random fragment soup through tables()
    (fixed seed keeps the battery reproducible).

Recorded outcomes: {"input": str, "expected": json | null} or
{"input": str, "raised": "AssertionError"} (the reference does not catch
it; the port surfaces std::logic_error).

Known port approximations (documented in the module header, not gated):
str.strip()/str.lower() fold ASCII only in the port (Unicode in the
reference) - the corpus keeps tag/attr names and aria values ASCII-case
variant only, where the two agree; ci literal compares additionally fold
U+017F on both sides (SRE probe). The fuzz corpora stay ASCII (plus CJK
and Latin text tokens, which never interact with case folding).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "fixtures"

FUZZ_SEED = 20261216
FUZZ_SOUP_COUNT = 600

# CPython 3.10.13 stdlib provenance (the golden oracle's parser backend).
PY_STDLIB = Path(platform.python_version() and sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path, stem: str):
    path = ref_dir / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"ref_{stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

# ---------------------------------------------------------------- battery inputs

def fixture_states() -> list[str]:
    states: list[str] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "state" and isinstance(value, str):
                    if value not in seen:
                        seen.add(value)
                        states.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted(FIXTURES.rglob("*.json")):
        try:
            walk(json.loads(path.read_text()))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return states

TABLE = "<table><tr><th>h</th></tr>"

TABLE_SHAPES_CASES: list[str] = [
    # well-formed shapes
    "<table><tr><th>Item</th></tr><tr><td>a</td></tr><tr><td>b</td></tr></table>",
    "<TABLE><TR><TH>x</TH></TR><TR><TD>1</TD></TR></TABLE>",
    "<table ><tr><th>a</th></tr><tr><td>b</td></tr></table >",
    "<table>\n<tr><th>h</th></tr>\n<tr><td>1</td></tr>\n</table>",
    "<table>\r\n<tr><td>1</td></tr>\r\n</table>",
    "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>",
    "<table><tr><th>h</th></tr></table>",
    "<table></table>",
    "<table><tr></tr></table>",
    "<table><tr>   </tr></table>",          # whitespace-only row text: not invalid
    "<table><tr><td></td></tr></table>",     # empty cell
    "<table><tr><td>  </td></tr></table>",   # whitespace cell -> ""
    "<table><tr><td>a</td></tr></table>text after",
    "before <table><tr><td>a</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a</td></tr><td>b</td></tr></table>",  # missing </tr>? no: td without close
    # span matching (row_spans)
    "<table><tr><th>h</th></tr><tr><td>alpha</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>alpha beta</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>alpha alpha</td></tr></table>",   # count 2 -> None
    "<table><tr><th>h</th></tr><tr><td>xalpha</td></tr></table>",        # substring not whole -> None
    "<table><tr><th>h</th></tr><tr><td>a&amp;b</td></tr></table>",       # unescaped-position quirk -> None
    "<table><tr><th>h</th></tr><tr><td><br>alpha</td></tr></table>",     # marker + text split parts
    "<table><tr><th>h</th></tr><tr><td>a<div>b</div></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>  alpha  </td></tr></table>",     # collapsed value vs raw parts
    "<table><tr><th>h</th></tr><tr><td>\u00e9\u4e2d</td></tr></table>",  # non-ASCII code-point offsets
    "<table><tr><th>h</th></tr>\n<tr><td>alpha</td></tr></table>",       # multi-line line slice
    # attribute gating: hidden / aria-hidden / style
    "<table><tr><th>h</th></tr><tr><td hidden>x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td hidden=\"false\">x</td></tr></table>",  # presence -> invalid
    "<table><tr><th>h</th></tr><tr><td HIDDEN>x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td aria-hidden=\"true\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td aria-hidden=\"TRUE\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td aria-hidden>x</td></tr></table>",      # None -> "" -> valid
    "<table><tr><th>h</th></tr><tr><td aria-hidden=\"false\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td style=\"display:none\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td style=\"DISPLAY : NONE\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td STYLE=\"visibility: hidden\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td style=\"Visibility:HIDDEN\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td style=\"color:red\">x</td></tr></table>",
    "<table hidden><tr><th>h</th></tr></table>",
    "<table style=\"display: none\"><tr><th>h</th></tr></table>",
    # attribute gating: rowspan/colspan
    "<table><tr><th>h</th></tr><tr><td rowspan=\"1\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td rowspan=\"2\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td rowspan=\"01\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td rowspan>x</td></tr></table>",       # None -> invalid
    "<table><tr><th>h</th></tr><tr><td rowspan=\"&#49;\">x</td></tr></table>",  # unescapes to "1"
    "<table><tr><th>h</th></tr><tr><td colspan=\"1\" rowspan=\"1\">x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td rowspan=\"2\" rowspan=\"1\">x</td></tr></table>",  # last wins
    "<table><tr><th>h</th></tr><tr><td ROWSPAN=\"2\">x</td></tr></table>",
    # nesting / structure
    "<table><tr><th>a</th></tr><tr><td><table><tr><th>b</th></tr></table></td></tr></table>",
    "<table><table></table></table>",
    "<table><tr><th>a</th></tr></table><table><tr><th>b</th></tr></table>",
    "<table><tr><th>a</th></tr></table><table>",
    "<table><tr><th>a</th></tr>",
    "<table><tr><th>a</th></tr></table</table>",
    "</table>",
    "</tr>",
    "</td>",
    "<tr><td>x</td></tr>",
    "<td>x</td>",
    "<table><tr><td>x</td></table></tr>",
    "<table><td>x</td></table>",
    "<table><tr><td>x</th></tr></table>",       # mismatched close
    "<table><tr><td>x</td></tr></td>",
    "<table><tr><th>h</th></tr><tr><td>x</td></tr><tr><td>y</td></tr></table>",
    # br-family markers inside/outside cells
    "<table><tr><th>h</th></tr><tr><td>a<br>b</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a<br/>b</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a<p>b</p>c</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a<div>b</div>c</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><ul><li>x</li></ul></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a</td> b <br> c</tr></table>",     # text directly in row -> invalid
    "<table><tr><th>h</th></tr></table><br>",
    # th/td handling
    "<table><tr><th>h</th></tr><tr><td>x</td></tr></table>",
    "<table><tr><td>x</td><td>y</td></tr></table>",
    "<table><tr><th>x</th><th>y</th></tr><tr><th>z</th></tr></table>",
]

ENTITY_EDGE_INNER: list[str] = [
    # named basics
    "&amp;", "&lt;", "&gt;", "&quot;", "&apos;", "&nbsp;", "&copy;", "&reg;",
    "&hellip;", "&mdash;", "&ndash;", "&lsquo;", "&rsquo;", "&ldquo;", "&rdquo;",
    "&eacute;", "&Tab;", "& trade;",
    # longest-prefix fallback
    "&notit;", "&not;", "&ampx;", "&AMP;", "&COPY;",
    # unknown / single-char names
    "&foobarbaz;", "&a;", "&ab;", "&Zeta;",
    # numeric decimal / hex
    "&#65;", "&#x41;", "&#X41;", "&#49;", "&#x31;", "&#x0031;", "&#9786;",
    "&#65", "&#x41",
    # invalid charrefs / codepoints
    "&#0;", "&#13;", "&#128;", "&#127;", "&#1;", "&#9;", "&#10;", "&#11;", "&#12;",
    "&#xd800;", "&#xdfff;", "&#x10FFFF;", "&#x110000;", "&#x10fffe;", "&#xffff;",
    # digit limit boundaries (4300 decimal, leading zeros counted; hex unlimited)
    "&#99;" + "0" * 0 + ";",
    "&#" + "9" * 4300 + ";",
    "&#" + "9" * 4301 + ";",
    "&#" + "0" * 4298 + "49;",
    "&#" + "0" * 4299 + "49;",
    "&#x" + "f" * 5000 + ";",
    "&#x" + "0" * 4301 + "1;",
    # name-length cap + excluded chars
    "&" + "a" * 32 + ";",
    "&" + "a" * 33 + ";",
    "&ab\ncd;", "&a b;", "&a<b;", "&a&b;",
    # bare amps / degenerate
    "&", "&#;", "&#x;", "&;", "&#", "&#x",
    # whitespace-decoding edges (collapse via \s+)
    "&nbsp;", "&#160;", "&#9;",
]

def entity_cases() -> list[str]:
    cases = []
    for inner in ENTITY_EDGE_INNER:
        cases.append(TABLE + "<tr><td>" + inner + "</td></tr></table>")
        cases.append("<table><tr><td>x" + inner + "y</td></tr></table>")
    return cases

TOKENIZER_EDGE_CASES: list[str] = [
    # comments
    "<!-- c --><table><tr><td>1</td></tr></table>",
    "<table><tr><td><!-- c -->x</td></tr></table>",
    "<table><tr><td><!-- unterminated</td></tr></table>",
    "<!-- a-- >x", "<table><!-- a---></table>",
    "<!--- -->", "<!---->", "<!--><!-- -->",
    # PIs
    "<?pi x?><table><tr><td>1</td></tr></table>",
    "<table><tr><td><?pi x?>y</td></tr></table>",
    "<table><tr><td><?pi",
    "<?><table></table>",
    # declarations / bogus
    "<!DOCTYPE html><table><tr><td>1</td></tr></table>",
    "<!doctype html><table><tr><td>1</td></tr></table>",
    "<!DoCtYpE hTaBLe><table><tr><td>1</td></tr></table>",
    "<table><tr><td><!bogus>x</td></tr></table>",
    "<!><table></table>", "<!x><table></table>",
    "<table><tr><td><!bogus",
    "<!DOCTYPE html PUBLIC \"-//W3C//DTD\" x>",
    # marked sections
    "<table><tr><td><![CDATA[x]]>y</td></tr></table>",
    "<![CDATA[x]]><table><tr><td>1</td></tr></table>",
    "<![if x]>y<![endif]>",
    "<![if x]>y<![endif",
    "<![endif]><table></table>",
    "<![cdata[a]]><table></table>",
    "<![ignore[b]]><table></table>",
    "<![temp[c]]><table></table>",
    "<![include[d]]><table></table>",
    "<![rcdata[e]]><table></table>",
    "<![else[f]]>g<![endif]>",
    "<![CDATA[x]>y",                       # unterminated -> fallback consumption
    "<![CDATA",                            # name to EOF -> fallback
    "<![CDATA[x]]",
    "<![ CDATA[x]]>",                      # space before name -> _scan_name assert? (space at i+3)
    # cdata elements
    "<table><tr><td><script>var a=1;</script>x</td></tr></table>",
    "<table><tr><td><style>p{color:red}</style>x</td></tr></table>",
    "<table><tr><td><script>a</script junk>b</script></td></tr></table>",
    "<script>x</script><table><tr><td>1</td></tr></table>",
    "<SCRIPT>x</SCRIPT><table><tr><td>1</td></tr></table>",
    "<table><tr><td><script>unterminated",
    "<table><tr><td><script></script></td></tr></table>",
    "<style>x{y}</style><table><tr><td>1</td></tr></table>",
    # malformed tags / attributes
    "<table><tr><td></>x</td></tr></table>",
    "<table><tr><td></x</td></tr></table>",
    "<table><tr><td></1x>y</td></tr></table>",
    "<table><tr><td></ td>x</td></tr></table>",
    "<table><tr<td>x</td></tr></table>",
    "<table<tr><td>x</td></tr></table>",
    "<table><tr><td x>y</td></tr></table>",
    "<table><tr><td x=y>z</td></tr></table>",
    "<table><tr><td x=\"1\">z</td></tr></table>",
    "<table><tr><td x='1'>z</td></tr></table>",
    "<table><tr><td x='>'>z</td></tr></table>",
    "<table><tr><td x=\">\">z</td></tr></table>",
    "<table><tr><td x=",
    "<table><tr><td x=\"unclosed>y</td></tr></table>",
    "<table><tr><td x==\"abc>y</td></tr></table>",
    "<table><tr><td x= \"abc>y</td></tr></table>",
    "<table><tr><td a=b c=d>e</td></tr></table>",
    "<table><tr><td/ >x</td></tr></table>",
    "<table><tr><td />x</td></tr></table>",
    "<table><tr><td //>x</td></tr></table>",
    "< table><tr><td>x</td></tr></table>",
    "<1table><tr><td>x</td></tr></table>",
    "<table\x00><tr><td>x</td></tr></table>",
    "<table\n><tr><td>x</td></tr></table>",
    "<td\x00>x</td>",
    "<table><tr><td title=\"a&amp;b\">x</td></tr></table>",
    # stray angle brackets / text
    "a < b<table><tr><td>x</td></tr></table>",
    "<table><tr><td>a < b</td></tr></table>",
    "<table><tr><td><</td></tr></table>",
    "<table><tr><td>a &amp; b &lt; c</td></tr></table>",
    "<<<table>>>",
    "<table><tr><td>x</td></tr></table>>",
    "<>&<>",
    # position-critical slices
    "<table>\n  <tr>\n    <td>alpha</td>\n  </tr>\n</table>",
    "<table ><tr ><td >x</td></tr ></table >",
    "<table><tr><td>a</td></tr></table>\n\n",
    "\n\n<table><tr><td>x</td></tr></table>",
    "",
    "<",
    ">",
    "text only",
]

# ------------------------------------------------------------------ fuzz soup

SOUP_TOKENS: list[str] = [
    # structure tags (mixed case)
    "<table>", "</table>", "<TABLE>", "</TABLE>", "<tr>", "</tr>", "<td>", "</td>",
    "<th>", "</th>", "<td x=\"1\">", "<br>", "<br/>", "<p>", "</p>", "<div>",
    "</div>", "<ul>", "<li>", "</li>", "<b>", "</b>", "<span>", "</span>",
    # cdata elements
    "<script>", "</script>", "<style>", "</STYLE>",
    # comment / PI / declaration fragments
    "<!--", "-->", "<!-- c -->", "<?pi?>", "<!DOCTYPE html>", "<!bogus>", "<!>",
    # marked sections (incl. the AssertionError raises)
    "<![CDATA[x]]>", "<![if x]>y<![endif]>", "<![foo[x]]>", "<![1]>", "<![CDATA",
    # attributes
    "hidden", "aria-hidden=\"true\"", "style=\"display:none\"", "rowspan=\"2\"",
    "colspan='1'", "x=1", "y=\"a b\"", "z='>'", "rowspan",
    # entities
    "&amp;", "&nbsp;", "&#65;", "&#x41;", "&notit;", "&foobarbaz;", "&",
    "&#0;", "&#xd800;", "&#x110000;",
    # text / whitespace / position fodder
    "a", "b", "item", "1", "23", " ", "\n", "\r\n", "\t", "\x00", "\x1c",
    "\u00e9", "\u4e2d", "alpha", "beta",
    # junk
    "<", ">", "&", "/", "\"", "'", "=", "<1", "</", "</>", "< td", "x=",
]

def fuzz_soup_sources(rng: random.Random) -> list[str]:
    sources = []
    for _ in range(FUZZ_SOUP_COUNT):
        pieces = []
        for _ in range(rng.randint(1, 14)):
            pieces.append(rng.choice(SOUP_TOKENS))
        source = "".join(pieces)
        if rng.random() < 0.3:
            source = "<table><tr><th>h</th></tr>" + source + "</tr></table>"
        sources.append(source)
    return sources

# ------------------------------------------------------------------ recording

def record_tables(ref, source: str) -> dict[str, Any]:
    try:
        return {"input": source, "expected": ref.tables(source)}
    except AssertionError:
        # the reference does not catch it; the port surfaces std::logic_error
        return {"input": source, "raised": "AssertionError"}

def emit_entities() -> str:
    """The C++ html5 table block spliced into server-html-rows.cpp."""
    sys.path.insert(0, str(PY_STDLIB))
    from html.entities import html5  # type: ignore

    def c_escape(s: str) -> str:
        out = []
        for byte in s.encode("utf-8"):
            c = chr(byte)
            if 0x20 <= byte <= 0x7E and c not in ('"', "\\"):
                out.append(c)
            elif c == '"':
                out.append('\\"')
            elif c == "\\":
                out.append("\\\\")
            else:
                out.append("\\x%02x" % byte)
        return "".join(out)

    items = sorted(html5.items(), key=lambda kv: kv[0].encode())
    lines = [f'    {{ "{name}", "{c_escape(value)}" }},' for name, value in items]
    return "const html5_entry k_html5[] = {\n" + "\n".join(lines) + "\n};"

def stdlib_sha256(rel: str) -> str:
    # _markupbase.py lives at the stdlib top level; the html package files under html/.
    path = PY_STDLIB / rel if rel == "_markupbase.py" else PY_STDLIB / "html" / rel
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path, default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="directory containing the reference html_rows.py")
    parser.add_argument("--out", type=Path, default=HERE.parent / "goldens" / "html-rows.json")
    parser.add_argument("--emit-entities", action="store_true",
                        help="print the C++ entity-table block and exit")
    args = parser.parse_args()

    if args.emit_entities:
        print(emit_entities())
        return 0

    ref = load_ref(args.ref, "html_rows")
    ref_path = args.ref / "html_rows.py"

    rng = random.Random(FUZZ_SEED)
    sections: dict[str, list[dict[str, Any]]] = {
        "table_shapes": [record_tables(ref, s) for s in TABLE_SHAPES_CASES],
        "entity_edges": [record_tables(ref, s) for s in entity_cases()],
        "tokenizer_edges": [record_tables(ref, s) for s in TOKENIZER_EDGE_CASES],
        "fixture_states": [record_tables(ref, s) for s in fixture_states()],
        "fuzz_soup": [record_tables(ref, s) for s in fuzz_soup_sources(rng)],
    }

    goldens = {
        "meta": {
            "module": "html_rows",
            "reference": str(ref_path),
            "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
            "parser_backend": {
                "python": platform.python_version(),
                "parser.py_sha256": stdlib_sha256("parser.py"),
                "html___init__.py_sha256": stdlib_sha256("__init__.py"),
                "entities.py_sha256": stdlib_sha256("entities.py"),
                "_markupbase.py_sha256": stdlib_sha256("_markupbase.py"),
            },
            "fuzz_seed": FUZZ_SEED,
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_html_rows.py",
            "consumer": "tests/test-html-rows.cpp",
        },
        "sections": sections,
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in sections.items()}
    print(f"wrote {args.out}: {counts}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
