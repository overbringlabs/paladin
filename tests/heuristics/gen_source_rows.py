#!/usr/bin/env python3
"""D7 ph1 module goldens for the paladin source_rows port.

The reference modules (clairic_runtime/source_rows.py + the pipeline's
list-item naming helper in clairic_runtime/schema.py) are the golden oracle:
this generator loads them standalone and records their outputs for a fixed
battery. tests/test-source-rows.cpp replays the same battery in C++ against
the ported tools/server/server-source-rows.{h,cpp} and deep-compares.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_source_rows.py --ref /path/to/clairic_runtime \
        [--out tests/heuristics/source-rows.json]

Battery composition:
  - fixture states: every distinct "state" string under tests/fixtures/**/*.json
    (the realistic corpus distribution) through table_rows();
  - targeted synthetics: every table_rows branch (html table shape matrix:
    scope/span/structure/nesting/closing, tokenizer edge paths, entity edges;
    delimited matrix: all four delimiters, line endings, ragged/quote/csv-error
    edges), the list_bounds spec matrix (qualifying vs negation vs knowledge
    gating vs has_images), bounded_predictions reset matrix, and the
    list_item_name 64-byte truncation rule;
  - seeded differential fuzz: random fragment soup through the HTML tokenizer
    and random csv soup through the delimited branch (both branches see both
    soups; fixed seed keeps the battery reproducible).

Known port approximations (documented in the module header, not gated):
Python \\s/\\w/\\d are Unicode, the port's regex classes are ASCII; the csv
body-digit check likewise. The fuzz corpora stay inside ASCII (plus NUL and
the \\x1c-\\x1f control separators, which both sides treat as whitespace), so
the battery pins agreement without gating the approximation.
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

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path, stem: str):
    path = ref_dir / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"ref_{stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses._is_type resolves annotations via sys.modules[cls.__module__];
    # register before exec or the @dataclass decorator crashes.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

# ---------------------------------------------------------------- battery inputs

# Realistic corpus: every distinct state string in the fixture corpus.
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

# ------------------------------------------------------------------ table_html

TABLE_HTML_CASES: list[str] = [
    # well-formed tables: the accepted shape matrix
    "<table><tr><th>Item</th></tr><tr><td>a</td></tr><tr><td>b</td></tr></table>",
    "<TABLE><TR><TH>x</TH></TR><TR><TD>1</TD></TR></TABLE>",
    "<table ><tr><th>a</th></tr><tr><td>b</td></tr></table >",
    "<table>\n<tr><th>h</th></tr>\n<tr><td>1</td></tr>\n</table>",
    "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>",
    "<table><tr><th>h</th></tr></table>",
    "<table><tr><th scope=\"col\">h</th></tr><tr><td>1</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td colspan=\"1\">1</td><td rowspan='1'>2</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a&amp;b</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#65;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#49;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#x31;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#x0031;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#9786;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#0;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#x110000;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#xd800;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><!-- c -->x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><?pi x?></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><script>var a=1;</script>b</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><style>p{color:red}</style></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><script>a</script junk>b</script></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><![CDATA[x]]></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><![cdata[y]]</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><div>x</div></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><ul><li>x</li></ul></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><p>x</p></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a</td></tr></table>text after",
    # ambiguous cell content: br/div/script-style tags inside a cell
    "<table><tr><th>h</th></tr><tr><td><br/></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a<br>b</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a\ndiv</td></tr></table>",
    # rejections: first row, nesting, closing
    "<table><tr><td>a</td></tr></table>",
    "<table><tr><th>a</th><td>b</td></tr></table>",
    "<table><tr><th>a</th></tr><tr><td><table><tr><th>b</th></tr></table></td></tr></table>",
    "<table><tr><th>a</th></tr><tr><td>b</td></tr>",
    "<table><tr><th>a</th></tr></table><table><tr><th>b</th></tr></table>",
    "<table></table></table>",
    "<table/>",
    "<table><tr><th>h</th></tr><tr><td>1</td></tr></table >",
    # row/col scope headers
    "<table><tr><th scope=\"row\">h</th></tr><tr><td>1</td></tr></table>",
    "<table><tr><th scope=\"ROWGROUP\">h</th></tr><tr><td>1</td></tr></table>",
    "<table><tr><td scope=\"row\">h</td></tr><tr><td>1</td></tr></table>",
    "<table><tr><th scope=\"\">h</th></tr><tr><td>1</td></tr></table>",
    # spans and attribute shapes
    "<table><tr><th>h</th></tr><tr><td rowspan=\"2\">1</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td ROWSPAN=\"3\">1</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td rowspan>1</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td rowspan=\"1\">1</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td colspan=\"0\">1</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td rowspan = \"2\">1</td></tr></table>",
    "<table><tr><th h='1'>h</th></tr><tr><td>1</td></tr></table>",
    # tokenizer edge paths
    "<table><tr><th>h</th></tr><tr><td><!-- unterminated</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><?pi",
    "<table><tr><th>h</th></tr><tr><td><!bogus",
    "<table><tr><th>h</th></tr><tr><td><!DOCTYPE html",
    "<table><tr><th>h</th></tr><tr><td></>",
    "<table><tr><th>h</th></tr><tr><td></x",
    "<table><tr><th>h</th></tr><tr><td></1x></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td></ td attr=\">\"></td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&x</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#x;</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>a&b</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#65</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td>&#x41</td></tr></table>",
    "<table><tr><th>h</th></tr><tr><td><td>nested-open</td></tr></table>",
    "<table><tr><th>h</th></tr <tr><td>1</td></tr></table>",
    "<table><tr<th>h</th></tr><tr><td>1</td></tr></table>",
    "<td>x</td>",
    "text <table-ish> more",
    "<table\t><tr><th>h</th></tr><tr><td>1</td></tr></table>",
    "<table\n><tr><th>h</th></tr><tr><td>1</td></tr></table>",
]

# -------------------------------------------------------------- table_delimited

TABLE_DELIMITED_CASES: list[str] = [
    "Item,Price\nApple,3\nBanana,5\n",
    "Item,Price\nApple,3\nBanana,5",
    "Item\tPrice\nApple\t3\n",
    "Item;Price\nApple;3\n",
    "Item|Price\nApple|3\n",
    "Item,Price\nApple,3\nBanana,5\nCherry,7\n",
    "Item,Price\nApple,3\n",
    "name,qty\nwidget,12\ngadget,7\ndoohickey,3\n",
    "Item,Price\nApple,3.50\nBanana,5.00\n",
    "Item , Price \n Apple , 3 \n",
    "a,b\n1,2\n",
    "a,b\n1,2\nc,d\n",
    # rejections: header, body digits, raggedness, csv errors
    "1,Price\nApple,3\n",
    "Item,\nApple,3\n",
    "Item,Price\nApple,x\nBanana,y\n",
    "Item,Price\nApple,3,Extra\n",
    "Item,Price\n\"unterminated,3\n",
    "Item,Price\n\"a\"x,3\n",
    "Item,Price\n\"a\" b,3\n",
    "Item,Price\na\rb,3\n",
    "Item\nApple\n",
    "Item,Price",
    "",
    "\n",
    "Item,Price\nApple,3\n\nBanana,5\n",
    "Item,Price\nApple,\"3,50\"\n",
    "Item,Price\n\"Apple \"Inc\",3\n",
    "Item,Price\n\"Apple\"\"Inc\",3\n",
    "Item,Price\r\nApple,3\r\n",
    "Item,Price\rApple,3\n",
    "Item;Price, X\nApple;3\n",
    "Item,Price;X\nApple,3;Y\n",
    "a\tb\nc,d\n",
    "Item,Price\nApple,3\nBanana,5\nExtra,Column\n",
    "\ta,b\n1,2\n",
]

# ------------------------------------------------------------------ list_bounds

def _one_per_row(instructions: str, **extra: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "type": "list", "items": "text", "instructions": instructions,
    }
    spec.update(extra)
    return {"items": spec}

STATE_TABLE = ("<table><tr><th>Item</th></tr><tr><td>a</td></tr>"
               "<tr><td>b</td></tr><tr><td>c</td></tr></table>")
STATE_CSV = "Item,Note\na,1\nb,2\nc,3\n"
STATE_TEXT = "no tables here\njust text\n"

LIST_BOUNDS_CASES: list[tuple[dict[str, Any], str, bool]] = [
    (_one_per_row("Extract one item per row of the table"), STATE_TABLE, False),
    (_one_per_row("Extract one item per row"), STATE_CSV, False),
    (_one_per_row("extract one item per row"), STATE_TEXT, False),
    (_one_per_row("Extract one item per row"), STATE_TABLE, True),   # has_images
    (_one_per_row("one item per row", type="list", items="number"), STATE_TABLE, False),
    (_one_per_row("one item per row", items="date"), STATE_TABLE, False),
    ({"items": {"type": "list", "instructions": "one item per row"}}, STATE_TABLE, False),
    ({"items": {"type": "string", "items": "text",
                "instructions": "one item per row"}}, STATE_TABLE, False),
    ({"items": {"items": "text",
                "instructions": "one item per row"}}, STATE_TABLE, False),
    (_one_per_row("list one item per row"), STATE_TABLE, False),
    (_one_per_row("Extract one line item per row of the receipt table"), STATE_TABLE, False),
    (_one_per_row("ONE  ITEM  PER   ROW"), STATE_TABLE, False),
    (_one_per_row("one item per row, not the total"), STATE_TABLE, False),
    (_one_per_row("Never list multiple items per row"), STATE_TABLE, False),
    (_one_per_row("two items per row"), STATE_TABLE, False),
    (_one_per_row("three items per row"), STATE_TABLE, False),
    (_one_per_row("one item per row don't aggregate"), STATE_TABLE, False),
    (_one_per_row("per row items"), STATE_TABLE, False),
    (_one_per_row("one row per item"), STATE_TABLE, False),
    ({"items": {"type": "list", "items": "text"}}, STATE_TABLE, False),
    ({"items": {"type": "list", "items": "text",
                "instructions": ""}}, STATE_TABLE, False),
    (_one_per_row("one item per row", total={"type": "number"}), STATE_TABLE, False),
    ({"a": {"type": "list", "items": "text",
            "instructions": "one per row"},
      "b": {"type": "list", "items": "number",
            "instructions": "ONE  PER   ROW"}}, STATE_TABLE, False),
    (_one_per_row("one item per row", knowledge=True), STATE_TABLE, False),
    (_one_per_row("one item per row", knowledge=False), STATE_TABLE, False),
    (_one_per_row("one item per row", knowledge="yes"), STATE_TABLE, False),
    (_one_per_row("one item per row", knowledge=0), STATE_TABLE, False),
    ({}, STATE_TABLE, False),
    (_one_per_row("one item per row"), "", False),
]

# --------------------------------------------------------------------- bounded

def _pred(value: Any, valid: bool = True, complete: bool = True,
          extra: dict[str, Any] | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"value": value, "valid": valid, "complete": complete}
    if extra:
        d.update(extra)
    return d

FIELDS_ITEMS: dict[str, Any] = {
    "items": {"type": "list", "items": "text"},
    "items.item1": {"type": "text"},
    "items.item2": {"type": "text"},
    "items.item3": {"type": "text"},
}

BOUNDED_CASES: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = [
    ({"items.item1": _pred("x"), "items.item2": _pred(None),
      "items.item3": _pred("y")}, FIELDS_ITEMS, {"items": 2}),
    ({"items.item3": _pred(None, valid=True)}, FIELDS_ITEMS, {"items": 2}),
    ({"items.item3": _pred(None, valid=False)}, FIELDS_ITEMS, {"items": 2}),
    ({"items.item3": {"value": None}}, FIELDS_ITEMS, {"items": 2}),
    ({"items.item9": _pred("x")}, FIELDS_ITEMS, {"items": 8}),
    ({"items.item1": _pred("x")}, FIELDS_ITEMS, {"items": 2}),
    ({"items.item1": _pred("x")}, FIELDS_ITEMS, {"items": 0}),
    ({"items.item1": _pred("x")}, FIELDS_ITEMS, {}),
    ({"a.item1": _pred("x"), "a.item2": _pred("y"), "b.item1": _pred("z")},
     {"a.item1": {"type": "text"}, "a.item2": {"type": "text"},
      "b.item1": {"type": "text"}}, {"a": 1, "b": 1}),
    ({"items.item3": _pred("y", extra={"custom": 5})}, FIELDS_ITEMS, {"items": 2}),
    ({"items.item3": _pred("y", valid=False)}, FIELDS_ITEMS, {"items": 2}),
    ({"items.item3": _pred("y", complete=False)}, FIELDS_ITEMS, {"items": 2}),
    ({}, FIELDS_ITEMS, {"items": 2}),
]

# ------------------------------------------------------------------- item_name

ITEM_NAME_CASES: list[tuple[str, int]] = [
    ("items", 1), ("items", 0), ("items", 12), ("items", -1),
    ("a" * 10, 1), ("a" * 57, 1), ("a" * 58, 1), ("a" * 59, 1),
    ("x" * 64, 1), ("x" * 100, 3), ("y" * 50, 123456789),
    ("z" * 55, 123456789), ("parent-name.with.dots", 2),
]

# ------------------------------------------------------------------------ fuzz

FUZZ_SEED = 20261215
FUZZ_HTML_COUNT = 300
FUZZ_CSV_COUNT = 300

HTML_FRAGMENTS: list[str] = [
    "<table>", "</table>", "<table >", "<TABLE>", "<table/>", "<table\t>",
    "<tr>", "</tr>", "<tr >", "<TABLE>",
    "<td>", "</td>", "<th>", "</th>", "<td>", "<td rowspan=\"2\">",
    "<td colspan='3'>", "<td scope=\"row\">", "<th scope=\"rowgroup\">",
    "<td rowspan>", "<td ROWSPAN=1>", "<br>", "<br/>", "<div>", "<p>", "</p>",
    "<ul>", "<li>", "<script>", "</script>", "<style>", "</style>",
    "<!-- comment -->", "<!-- unterminated", "<?xml version=\"1.0\"?>", "<?pi",
    "<!DOCTYPE html>", "<!doctype html>", "<![CDATA[x]]>", "<![cdata[y]]>",
    "<![bogus z]]>", "<!bogus>", "</>", "</1x>", "</ td>", "</td >", "<td/>",
    "<td />", "<td x>", "text", "a\nb", "1", " ", "\t", "\n", "\r\n",
    "&amp;", "&#65;", "&#49;", "&notin;", "&x", "&", "&#;", "<", ">",
    "<table", "<tabl>", "ITEMS", "a" * 40, "a\x1cb", "\x00", "<td\r>",
    "<td\nrowspan=2>", "rowspan = 2", "<b>", "</b>", "<span>", "</span>",
    "Item,Price", "a,b", "\x1c", "\x85", "\xc2\xa0",
]
FUZZ_SEPARATORS: list[str] = ["", " ", "\n", "\t", ""]

VALID_HTML_TABLE = ("<table><tr><th>Item</th><th>Price</th></tr>"
                    "<tr><td>a</td><td>1</td></tr>"
                    "<tr><td>b</td><td>2</td></tr></table>")
VALID_CSV_TABLE = "Item,Price\nApple,3\nBanana,5\n"

def _mutate(source: str, rng: random.Random, fragments: list[str]) -> str:
    # Char-level corruption of a valid template: delete a window, insert a
    # fragment, duplicate a substring, truncate, or replace one character.
    for _ in range(rng.randint(1, 4)):
        if not source:
            break
        op = rng.randint(0, 4)
        i = rng.randrange(len(source))
        if op == 0:
            j = min(len(source), i + rng.randint(1, 3))
            source = source[:i] + source[j:]
        elif op == 1:
            source = source[:i] + rng.choice(fragments) + source[i:]
        elif op == 2:
            j = min(len(source), i + rng.randint(1, 8))
            source = source[:j] + source[i:j] + source[j:]
        elif op == 3:
            source = source[:i]
        else:
            source = source[:i] + rng.choice("<>/\"'abc123 \t\n\r") + source[i + 1:]
    return source

def fuzz_html_sources(rng: random.Random) -> list[str]:
    # Half mutation fuzzing of a valid table (table-shaped: the region where
    # ambiguity/span/scope logic actually fires), half random fragment soup.
    sources = [_mutate(VALID_HTML_TABLE, rng, HTML_FRAGMENTS)
               for _ in range(FUZZ_HTML_COUNT // 2)]
    for _ in range(FUZZ_HTML_COUNT - len(sources)):
        parts: list[str] = []
        for _ in range(rng.randint(2, 12)):
            parts.append(rng.choice(HTML_FRAGMENTS))
            sep = rng.choice(FUZZ_SEPARATORS)
            if sep:
                parts.append(sep)
        sources.append("".join(parts))
    return sources

CSV_DELIMS: list[str] = [",", "\t", ";", "|"]
CSV_NEWLINES: list[str] = ["\n", "\r\n", "\r"]
CSV_CELLS: list[str] = [
    "a", "1", "23", "", " x ", "q\"r", "a,b", "a\tb", "a;b", "a|b", "9.5",
    "one", "two", "\"quoted\"", "\"esc\"\"ape\"", "0", "100", "N/A", "-5",
    "ITEMS", " Item ", "x" * 40, "Item", "Price", "\x1c",
]
CSV_JUNK: list[str] = ["\r", "\x00", "\x1c", " ", "&", "<", ">", "'"]

def fuzz_csv_sources(rng: random.Random) -> list[str]:
    # Half mutation fuzzing of a valid delimited table, half random csv soup.
    sources = [_mutate(VALID_CSV_TABLE, rng, CSV_CELLS + CSV_JUNK)
               for _ in range(FUZZ_CSV_COUNT // 2)]
    for _ in range(FUZZ_CSV_COUNT - len(sources)):
        delim = rng.choice(CSV_DELIMS)
        nl = rng.choice(CSV_NEWLINES)
        lines = []
        for _ in range(rng.randint(1, 6)):
            cells = []
            for _ in range(rng.randint(1, 4)):
                cell = rng.choice(CSV_CELLS)
                if rng.random() < 0.25:
                    cell = '"' + cell + '"'
                cells.append(cell)
            line = delim.join(cells)
            if rng.random() < 0.08:
                line += rng.choice(CSV_JUNK)
            lines.append(line)
        source = nl.join(lines) + (nl if rng.random() < 0.7 else "")
        if rng.random() < 0.3:
            source = "<table>" + source   # exercise the html branch on csv soup
        sources.append(source)
    return sources

# --------------------------------------------------------------------- recording

def record_table(ref, source: str) -> dict[str, Any]:
    return {"input": source, "expected": ref.table_rows(source)}

def record_list_bounds(ref, fields: dict, state: str, has_images: bool) -> dict[str, Any]:
    return {"input": state, "fields": fields, "has_images": has_images,
            "expected": ref.list_bounds(state, fields, has_images=has_images)}

def record_bounded(ref, ref_schema, preds: dict, fields: dict, bounds: dict) -> dict[str, Any]:
    return {"predictions": preds, "fields": fields, "bounds": bounds,
            "expected": ref.bounded_predictions(
                preds, fields, bounds, ref_schema.list_item_name)}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path, default=Path("/tmp/clairic-ref/clairic_runtime"),
                        help="directory containing the reference source_rows.py and schema.py")
    parser.add_argument("--out", type=Path, default=HERE / "source-rows.json")
    args = parser.parse_args()

    ref = load_ref(args.ref, "source_rows")
    ref_schema = load_ref(args.ref, "schema")
    ref_path = args.ref / "source_rows.py"
    schema_path = args.ref / "schema.py"

    rng = random.Random(FUZZ_SEED)
    sections: dict[str, list[dict[str, Any]]] = {
        "table_html": [record_table(ref, s) for s in TABLE_HTML_CASES],
        "table_delimited": [record_table(ref, s) for s in TABLE_DELIMITED_CASES],
        "fixture_states": [record_table(ref, s) for s in fixture_states()],
        "list_bounds": [record_list_bounds(ref, f, s, hi) for f, s, hi in LIST_BOUNDS_CASES],
        "bounded": [record_bounded(ref, ref_schema, p, f, b) for p, f, b in BOUNDED_CASES],
        "item_name": [{"parent": p, "index": i,
                       "expected": ref_schema.list_item_name(p, i)}
                      for p, i in ITEM_NAME_CASES],
        "fuzz_html": [record_table(ref, s) for s in fuzz_html_sources(rng)],
        "fuzz_csv": [record_table(ref, s) for s in fuzz_csv_sources(rng)],
    }

    goldens = {
        "meta": {
            "module": "source_rows",
            "reference": str(ref_path),
            "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
            "helper_reference": str(schema_path),
            "helper_reference_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest(),
            "fuzz_seed": FUZZ_SEED,
            "python": platform.python_version(),
            "generated": date.today().isoformat(),
            "generator": "tests/heuristics/gen_source_rows.py",
            "consumer": "tests/test-source-rows.cpp",
        },
        "sections": sections,
    }

    args.out.write_text(json.dumps(goldens, indent=1, ensure_ascii=False) + "\n")
    counts = {name: len(cases) for name, cases in sections.items()}
    print(f"wrote {args.out}: {counts}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
