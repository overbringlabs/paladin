#!/usr/bin/env python3
"""D7 ph2 S11e Cluster A goldens for the paladin table_rows port.

The reference module (clairic_runtime/table_rows.py) is the golden oracle:
this generator imports it with its package helpers (ar, html_rows,
printed_numbers, image_rows, schema) and records outputs for a fixed
battery. tests/test-table-rows.cpp replays the same battery in C++ against
the ported tools/server/server-table-rows.{h,cpp} and deep-compares
type-strictly (Python int-vs-float distinctions are part of the contract:
normalize yields int for integral values, float otherwise).

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_table_rows.py --ref /path/to/clairic_runtime \
        [--out tests/goldens/table-rows.json]

Battery sections:
  - column / header_keys / join_wrapped: the small pure helpers;
  - candidates_delimited: delimiter matrix, header gating, alignment rows,
    quoted cells, strip, number normalization edges, spans, offsets, the
    wrapped-merge path and the properties fill;
  - candidates_html: the <table trigger path through html_rows;
  - source_row: the direct entry (zip strict, KeyError, schema gates, spans);
  - wrapped_rows: the merge matrix;
  - scope_instruction: role matrix + Exclude split;
  - scoped_pairs: gate matrix + happy paths + csv errors;
  - prepare: field gates, explicit/scoped branching, max_items, missing
    columns, eligibility_only marking;
  - membership: trigger chars, negative_join fullmatch, clause filtering;
  - row_spec: eligibility/copy builders, missing instruction, json quoting;
  - local_scope: gate, fromkeys order, names numbering, zip strict;
  - assemble: selection/valid/scored/p_null/log_probability matrices;
  - fuzz_soup: seeded differential fuzz over candidates/membership/prepare.

Recorded outcomes: {"fn", "input", "expected"} or {"fn", "input", "raised",
"detail"} where detail is str(e) - for KeyError the raw key argument (the
port carries the same string in tr_error::what()).

Known port approximations (documented in the module header, not gated):
- int64 overflow in the assemble log_probability sum and exact int-vs-float
  min() ordering beyond 2^53 (the reference carries bignums/exact rationals);
- non-dict property children, non-str spec keys and rows whose "line"/
  "values"/"spans" keys are missing or wrongly typed (contract-validated
  upstream; the reference raises AttributeError/TypeError there).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
GOLDENS = HERE.parent / "goldens"
FUZZ_SEED = 20261216

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.table_rows with its package helpers."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.table_rows")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- record helper

def rec(fn: str, inp: dict, call: Callable[[], Any]) -> dict:
    try:
        return {"fn": fn, "input": inp, "expected": call()}
    except Exception as e:  # the battery records every reference outcome
        if isinstance(e, KeyError):
            detail = e.args[0] if e.args else ""
        else:
            detail = str(e)
        return {"fn": fn, "input": inp, "raised": type(e).__name__, "detail": detail}


# ---------------------------------------------------------------- shared specs

INV_PROPS = {
    "item": {"type": "text", "instructions": "Printed item label."},
    "quantity": {"type": "number", "instructions": "Printed quantity."},
    "price": {"type": "number", "instructions": "Printed unit price."},
}


def props_override(**kw: Any) -> dict:
    out = {k: dict(v) for k, v in INV_PROPS.items()}
    out.update(kw)
    return out


def scoped_spec(instructions: str, text_instr: str = "Exact printed row label.",
                child_types: tuple = ("text", "number"), **extra: Any) -> dict:
    names = ("description", "amount")
    properties = {}
    for (name, t) in zip(names, child_types):
        properties[name] = {"type": t, "instructions": text_instr if t == "text" else "Printed amount."}
    properties.update({k: v for k, v in extra.items() if k in properties})
    return {"type": "list", "instructions": instructions,
            "items": {"type": "object", "properties": properties}}


def mk_row(line: str = "Widget|2|3.00",
           values: dict | None = None, spans: dict | None = None,
           **extra: Any) -> dict:
    row = {"line": line,
           "values": values if values is not None else
                     {"item": "Widget", "quantity": 2, "price": 3.0},
           "spans": spans if spans is not None else
                     {"item": [0, 6], "quantity": [7, 8], "price": [9, 13]}}
    row.update(extra)
    return row


def mk_answer(value: Any = None, valid: bool = True, complete: bool = True,
              confidence: Any = 0.5, **extra: Any) -> dict:
    a = {"value": value, "valid": valid, "complete": complete,
         "confidence": confidence}
    a.update(extra)
    return a


# ---------------------------------------------------------------- sections

def gen_column(ref: Any) -> list:
    values = [
        "Item", "item", "QTY", "Qty", "Unit Price", "  total  ", "ABC-123",
        "A_b.c", "Ünïcödé Tëst", "İstanbul", "Straße", "ﬁle", "Ⅷ",
        "", "123", "€50", "日本語", "α β", "A B", "\tX", "x\u00a0y",
        "ǅ", "ǆ", "Ⅻ", "ﬀ", "ΣΏ", "ßß", "K", "K\u0307", "µ", "μ",
        "Σ", "ς", "ᾼ", "ss", "ﬁle2", "١٢٣", "𝟙", "Ⓐ", "㍿",
    ]
    return [rec("column", {"value": v}, (lambda v: lambda: ref._column(v))(v))
            for v in values]


def gen_header_keys(ref: Any) -> list:
    names_inv = {"item": "item", "quantity": "quantity", "price": "price"}
    cases = [
        (["Item", "Qty", "Price"], names_inv),          # qty -> quantity
        (["Item", "Qty", "Price"], {"item": "item", "qty": "qty",
                                    "price": "price"}),  # qty present: no remap
        (["Item", "Quantity", "Price"], names_inv),
        (["ITEM", "qTY", "PRICE"], names_inv),
        (["Item", "Unit Price", "Price"], names_inv),
        ([" Item ", " Qty ", " Price "], names_inv),
        (["Single"], names_inv),
        (["Item", "Item"], names_inv),
        (["Unknown", "Qty"], names_inv),
        ([], names_inv),
    ]
    return [rec("header_keys", {"cells": c, "names": n},
                (lambda c, n: lambda: ref._header_keys(c, n))(c, n))
            for (c, n) in cases]


def gen_join_wrapped(ref: Any) -> list:
    instructions = [
        "Join wrapped descriptions into one value.",
        "join the multiline description",
        "Combine multi-line lines.",
        "Join the continuation text.",
        "Do not join wrapped descriptions.",
        "Don't join wrapped descriptions.",
        "Never join wrapped descriptions.",
        "do not join the separate columns",
        "do not join independent descriptions",
        "Never combine the separate rows.",
        "Join wrapped descriptions but do not join separate ones.",
        "Combine multiline entries; do not merge independent rows.",
        "Extract each line as printed.",
        "Join descriptions across wrapped lines.",
        "join wrapped descriptions",
        "JOIN WRAPPED DESCRIPTIONS",
        "Combine the continuation lines.",
        "Do not join multiline descriptions.",
        "Don't join the separate description.",
        "never merge independent lines",
        "Join wrapped description text.",
        "combine wrapped line text",
        "merge multi-line description text",
        "Do not join rows.",
        "join rows",
        "",
    ]
    return [rec("join_wrapped", {"instructions": s},
                (lambda s: lambda: ref.join_wrapped_descriptions(s))(s))
            for s in instructions]


def gen_candidates_delimited(ref: Any) -> list:
    cases: list = []

    def cand(source: str, props: dict | None = None, wrapped: bool = False,
             name: str | None = None) -> None:
        p = props if props is not None else INV_PROPS
        cases.append(rec("candidates", {"source": source, "properties": p,
                                        "wrapped": wrapped},
                         (lambda s, p, w: lambda: ref.candidates(s, p, wrapped=w))(
                             source, p, wrapped)))

    P = INV_PROPS
    cand("Item|Qty|Price\nWidget|2|$3.50\nGadget|1|(12.00)\n")
    cand("Item\tQty\tPrice\nWidget\t2\t3.50\n")
    cand("Item,Qty,Price\nWidget,2,3.50\n")
    cand("Item;Qty;Price\nWidget;2;3.50\n")
    cand("|Item|Qty|Price|\n|Widget|2|3.50|\n")           # leading+trailing pipes
    cand("Item|Qty|Price\n---|---|---\nWidget|2|3.50\n")   # alignment row
    cand("Item|Qty|Price\n:---|:---:|---:\nWidget|2|3.50\n")
    cand("Item|Qty|Price\n--|--|--\nWidget|2|3.50\n")      # too-short dashes: data
    cand("Item|Qty|Price\nWidget|2|3.50\n---|---|---\n")   # dashes after data
    cand(" Item | Qty | Price \n Widget | 2 | 3.50 \n")    # header strip
    cand("Item|Qty\nWidget|2\n")                            # qty not in names
    cand("Item|Item|Price\nWidget|2|3.50\n")                # duplicate keys
    cand("Item\nWidget\n")                                  # < 2 keys
    cand("Foo|Qty|Price\nWidget|2|3.50\n")                  # unknown header
    cand("Item|Qty|Price\nWidget|2\n")                      # cell count mismatch
    cand("Item|Qty|Price\n||\n")                            # all-empty row
    cand("Item|Qty|Price\nWidget|2|3.50\n||\n")             # all-empty later row
    cand('Item,Qty,Price\n"Widget, Inc"|2|3.50\n')          # quoted delimiter
    cand('Item,Qty,Price\n"Widget ""Co""|2|3.50\n')        # doubled quotes
    cand('Item,Qty,Price\n"Widget|2|3.50\n')                # header unterminated
    cand('Item,Qty,Price\n"Widget|2|3.50\n')                # body unterminated
    cand("Item|Qty|Price\r\nWidget|2|3.50\r\n")             # CRLF
    cand("Item|Qty|Price\nWidget|2|3.50")                   # no trailing newline
    cand("")                                                # empty source
    cand("Item Qty Price\nWidget 2 3.50\n")                 # no delimiter
    cand("Item|Qty|Price\nWidget|2|3.50\nItem\tQty\tPrice\nA\t1\t2\n")  # two tables
    cand("Item|Qty|Price\nWidget|2|3.50\nItem|Qty|Price\nA|1|2\n")     # two pipe tables
    # number formats
    for cell in ["$3.50", "(12.00)", "1,234.56", "€50", "50%", "USD 3.00",
                 "-4", "+5", "3.", ".5", "1e3", "abc", "", "  7  ", "0",
                 "12,34,567", "(0.00)", "¥100", "3,5", "1.2.3"]:
        cand(f"Item|Qty|Price\nWidget|{cell}|3.00\n")
    # integer spec
    iprops = props_override(quantity=INV_PROPS["quantity"] | {"integer": True})
    cand("Item|Qty|Price\nWidget|2|3.50\n", iprops)
    cand("Item|Qty|Price\nWidget|2.5|3.50\n", iprops)
    # bounds / enum
    cand("Item|Qty|Price\nWidget|-4|3.50\n",
         props_override(quantity=INV_PROPS["quantity"] | {"minimum": 0}))
    cand("Item|Qty|Price\nWidget|2|3.50\n",
         props_override(price=INV_PROPS["price"] | {"enum": [1, 2, 3]}))
    cand("Item|Qty|Price\nWidget|9|3.50\n",
         props_override(price=INV_PROPS["price"] | {"enum": [1, 2, 3]}))
    # empty cell + spans
    cand("Item|Qty|Price\n|2|3.50\n")                       # empty text cell
    cand("Item|Qty|Price\nWidget|2|Widget\n")               # dup cell: span null
    cand("Ünïcödé|Qty|Price\nWidget|2|3.50\n")              # unicode header
    cand("Item|Qty|Price\nÜnïcödé Wídget|2|3.50\n")        # unicode cell offsets
    # properties fill: header covers only some properties
    four = props_override(note=INV_PROPS["item"] | {"instructions": "Note."})
    cand("Item|Qty|Price\nWidget|2|3.50\n", four)
    # gates
    cand("Item|Qty|Price\nWidget|2|3.50\n",
         props_override(knowledge=INV_PROPS["item"] | {"knowledge": "any"}))
    cand("Item|Qty|Price\nWidget|2|3.50\n",
         props_override(flag={"type": "boolean", "instructions": "x."}))
    collision = {"item name": INV_PROPS["item"], "itemname": INV_PROPS["item"]}
    cand("Item name|Itemname\nWidget|2\n", collision)
    cand("|Item|Qty|\nWidget|2|\n")                         # <=2 pipe cols
    cand("---|---|---\nWidget|2|3.50\n")                    # dash header
    # wrapped merges
    cand("Item|Qty|Price\nWidget|2|\nWidget Extended|,3.50\n", wrapped=False)
    wrapped_src = ("Description|Quantity|Price\n"
                   "A Widget|,|\n"
                   "A much longer Widget description|2|3.50\n")
    cand(wrapped_src, wrapped=True)
    cand(wrapped_src, wrapped=False)
    merged_props = props_override(item=INV_PROPS["item"] | {"minLength": 200})
    cand(wrapped_src, merged_props, wrapped=True)
    two_text = {"description": INV_PROPS["item"], "note": INV_PROPS["item"],
                "amount": INV_PROPS["price"]}
    cand("Description|Note|Amount\nA Widget|2|3.50\nB Line|3|4.50\n",
         two_text, wrapped=True)
    no_numbers = {"description": INV_PROPS["item"]}
    cand("Description\nA Widget\nB Line\n", no_numbers, wrapped=True)
    return cases


def gen_candidates_html(ref: Any) -> list:
    cases: list = []

    def cand(source: str, props: dict | None = None) -> None:
        p = props if props is not None else INV_PROPS
        cases.append(rec("candidates", {"source": source, "properties": p,
                                        "wrapped": False},
                         (lambda s, p: lambda: ref.candidates(s, p))(source, p)))

    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>3.50</td></tr></table>")
    cand("<TABLE><TR><TH>Item</TH><TH>Qty</TH><TH>Price</TH></TR>"
         "<TR><TD>Widget</TD><TD>2</TD><TD>3.50</TD></TR></TABLE>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>3.50</td></tr>")   # unclosed
    cand("<table><tr><th>Item</th><th>Qty</th></tr><tr><td>Widget</td>"
         "<td><table><tr><td>x</td></tr></table></td></tr></table>")  # nested
    cand("<table><tr><th colspan=\"2\">Item</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>3.50</td></tr></table>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>3.50</td></tr>"
         "<tr><td>Gadget</td><td>1</td><td>12.00</td></tr></table>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr></table>")
    cand("<table><tr><td>Item</td><td>Qty</td></tr><tr><td>Widget</td>"
         "<td>2</td></tr></table>")                             # td header
    cand("<table><tr><th>ITEM</th><th>QTY</th><th>PRICE</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>3.50</td></tr></table>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>A &amp; B</td><td>2</td><td>3.50</td></tr></table>")  # entity
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget<br>Extended</td><td>2</td><td>3.50</td></tr></table>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td><b>Widget</b></td><td>2</td><td>3.50</td></tr></table>")
    cand("<div><table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>3.50</td></tr></table></div>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>3.50</td></tr></table>"
         "<table><tr><th>Item</th><th>Qty</th></tr><tr><td>A</td><td>1</td>"
         "</tr></table>")                                       # two tables
    cand("<table>\n  <tr><th>Item</th><th>Qty</th><th>Price</th></tr>\n"
         "  <tr><td>Widget</td><td>2</td><td>3.50</td></tr>\n</table>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td></td><td>3.50</td></tr></table>")  # empty cell
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td><td>2</td><td>abc</td></tr></table>")   # bad number
    cand("<table><tr><th>Ünïcödé</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Ünïcödé Wídget</td><td>2</td><td>3.50</td></tr></table>")
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "<tr><td>Widget</td></tr></table>")                   # short body row
    cand("<table><tr><th>Item</th></tr></table>")              # single column
    # unbalanced markup: the html_rows AssertionError propagates
    cand("<table><tr><th>Item</th><th>Qty</th><th>Price</th></tr>"
         "</tr><td>Widget</td></table>")
    return cases


def gen_source_row(ref: Any) -> list:
    cases: list = []
    names = {"item": "item", "quantity": "quantity", "price": "price"}

    def sr(cells: list, keys: list, line: str, offset: int = 0,
           props: dict | None = None, nm: dict | None = None) -> None:
        p = props if props is not None else INV_PROPS
        n = nm if nm is not None else names
        cases.append(rec("source_row", {"cells": cells, "keys": keys, "line": line,
                                        "offset": offset, "properties": p,
                                        "names": n},
                         (lambda c, k, l, o, p, n: lambda: ref._source_row(
                             c, k, l, o, p, n))(cells, keys, line, offset, p, n)))

    sr(["Widget", "2", "3.50"], ["item", "quantity", "price"],
       "Widget|2|3.50", 0)
    sr(["Widget", "2", "3.50"], ["item", "quantity"], "Widget|2|3.50", 0)
    sr(["Widget"], ["item", "quantity", "price"], "Widget|2|3.50", 0)
    sr(["Widget", "2", "3.50"], ["item", "unknown", "price"], "Widget|2|3.50", 0)
    sr(["Widget", "2", "3.50"], ["item", "quantity", "price"], "Widget|2|3.50", 0,
       nm={"item": "item"})
    sr(["Widget", "2", "3.50"], ["item", "quantity", "price"], "Widget|2|3.50", 0,
       props={"item": INV_PROPS["item"]})
    sr(["", "2", "3.50"], ["item", "quantity", "price"], "|2|3.50", 0)
    sr(["Widget", "abc", "3.50"], ["item", "quantity", "price"],
       "Widget|abc|3.50", 0)
    sr(["Widget", "2.5", "3.50"], ["item", "quantity", "price"],
       "Widget|2.5|3.50", 0,
       props=props_override(quantity=INV_PROPS["quantity"] | {"integer": True}))
    sr(["Widget", "2", "-4"], ["item", "quantity", "price"], "Widget|2|-4", 0,
       props=props_override(price=INV_PROPS["price"] | {"minimum": 0}))
    sr(["Widget", "2", "Widget"], ["item", "quantity", "price"],
       "Widget|2|Widget", 0)                                   # dup: span null
    sr(["Widget", "2", "3.50"], ["item", "quantity", "price"], "Widget|2|X", 0)
    sr(["Widget", "2", "3.50"], ["item", "quantity", "price"],
       "Widget|2|3.50", 100)
    sr(["Widget", "2", "3.50"], ["item", "quantity", "price"],
       "Widget|2|3.50\r\n", 0)
    sr(["Widget", "2", "3.50", "note"], ["item", "quantity", "price"],
       "Widget|2|3.50|note", 0,
       props=props_override(note=INV_PROPS["item"] | {"instructions": "Note."}))
    sr(["Widget", "2"], ["item", "quantity"], "Widget|2", 0,
       props=props_override(note=INV_PROPS["item"] | {"instructions": "Note."}))
    sr([" Widget ", "2", "3.50"], ["item", "quantity", "price"],
       " Widget |2|3.50", 0)                                    # no strip here
    sr(["Ünïcödé", "2", "3.50"], ["item", "quantity", "price"],
       "Ünïcödé|2|3.50", 0)
    sr(["Widget", "2", "3.50"], ["item", "quantity", "price"], "Widget|2|3.50", 0,
       props=props_override(item=INV_PROPS["item"] | {"minLength": 99}))
    return cases


def gen_wrapped_rows(ref: Any) -> list:
    cases: list = []
    text_prop = {"description": {"type": "text", "instructions": "Desc."}}
    num_prop = {"description": text_prop["description"],
                "amount": {"type": "number", "instructions": "Amount."}}
    long_text = text_prop["description"] | {"minLength": 200}
    long_props = {"description": long_text, "amount": num_prop["amount"]}

    def wr(rows: list, props: dict) -> None:
        cases.append(rec("wrapped_rows", {"rows": rows, "properties": props},
                         (lambda r, p: lambda: ref._wrapped_rows(r, p))(rows, props)))

    def row(line: str, text: str, amount: Any, span_text: Any) -> dict:
        return {"line": line,
                "values": {"description": text, "amount": amount},
                "spans": {"description": span_text, "amount": None}}

    wr([], num_prop)
    wr([row("A Widget|,|", "A Widget", None, [2, 9])], num_prop)
    wr([row("A Widget|,|", "A Widget", None, [2, 9]),
        row("A Widget|2|3.50", "A Widget", 2, None)], num_prop)   # gap 0: no merge
    wr([row("A Widget desc|,|", "A Widget desc", None, [2, 15]),
        row("A Widget|2|3.50", "A Widget", 2, [2, 9])], num_prop)  # gap >= 2 merge
    wr([row("A Widget|,|", "A Widget", None, None),
        row("A Widget desc|2|3.50", "A Widget desc", 2, [2, 16])], num_prop)
    wr([row("A Widget|2|,|", "A Widget", 2, [2, 9]),
        row("A Widget desc|3|4.50", "A Widget desc", 3, [2, 16])], num_prop)
    wr([row("A Widget|,|", "A Widget", None, [2, 9]),
        row("A Widget desc|,|", "A Widget desc", None, [2, 16])], num_prop)
    wr([row("A Widget|,|", "", None, None),
        row("Widget desc|2|3.50", "Widget desc", 2, [2, 13])], num_prop)
    wr([row("A Widget|,|", "A Widget", None, [2, 9]),
        row("A Widget desc|2|3.50", "A Widget desc", 2, [2, 16])], long_props)
    wr([row("A Widget|,|", "A Widget", None, [2, 9]),
        row("A Widget desc|2|3.50", "A Widget desc", 2, [2, 16]),
        row("A Widget desc continued|,|", "A Widget desc continued", None, [2, 28])],
       num_prop)
    two_text = {"description": text_prop["description"],
                "note": {"type": "text", "instructions": "N."},
                "amount": num_prop["amount"]}
    wr([{"line": "A|B|1", "values": {"description": "A", "note": "B", "amount": 1},
         "spans": {"description": None, "note": None, "amount": None}},
        {"line": "C|D|2", "values": {"description": "C", "note": "D", "amount": 2},
         "spans": {"description": None, "note": None, "amount": None}}], two_text)
    no_numbers = {"description": text_prop["description"]}
    wr([row("A Widget", "A Widget", None, [2, 9])], no_numbers)
    return cases


def gen_scope_instruction(ref: Any) -> list:
    instructions = [
        "Only rows with a printed fee",
        "Only rows with taxes",
        "Only rows with a tax",
        "Only rows with fees and surcharges",
        "Only rows with goods",
        "Only rows with products",
        "Only rows with services",
        "Only rows with charges",
        "Only rows with goods and fees",
        "Only rows with taxes and fees",
        "Only rows",
        "Only fees",
        "Exclude fees from the totals. Only rows with prices.",
        "Fees only. Exclude tax rows.",
        "FEES",
        "Taxes",
        "fees.",
        "a fee is a fee",
        "feeling good",
        "taxes are taxes",
        "GOODS",
        "good",
        "product list",
        "products only",
        "service charge rows",
        "Fee schedule",
        "TAX",
        "Include the fee. Exclude nothing.",
        "wrap fee lines",
    ]
    return [rec("scope_instruction", {"instructions": s},
                (lambda s: lambda: ref._scope_instruction(s))(s))
            for s in instructions]


def gen_scoped_pairs(ref: Any) -> list:
    cases: list = []

    def sp(source: str, spec: dict) -> None:
        cases.append(rec("scoped_pairs", {"source": source, "spec": spec},
                         (lambda s, spec: lambda: ref.scoped_pairs(s, spec))(
                             source, spec)))

    good = "Only rows with a printed fee"
    good_spec = scoped_spec(good)
    sp("Fee|Amount\nHandling|3.00\nService fee|4.50\n", good_spec)
    sp("Fee\tAmount\nHandling\t3.00\nService fee\t4.50\n", good_spec)
    sp("Fee;Amount\nHandling;3.00\nService fee;4.50\n", good_spec)
    sp("Fee|Amount\nHandling|3.00\nFee\tAmount\nHandling\t3.00\n", good_spec)  # two delims
    sp('Fee|Amount\n"Handling|3.00\nService fee|4.50\n', good_spec)            # csv error
    sp("Fee|Amount|Extra\nHandling|3.00|x\nService fee|4.50|y\n", good_spec)   # 3 cells
    sp("Fee|Amount\n|3.00\nService fee|4.50\n", good_spec)                     # empty cell
    sp("Fee|Amount\nHandling|abc\nService fee|4.50\n", good_spec)              # bad number
    sp("Fee|Amount\nHandling|3.00\n", good_spec)                               # single row
    sp("Fee|Amount\n", good_spec)                                              # header only
    sp("no delimiter here\n", good_spec)
    sp("Fee|Amount\nHandling|3.00\nService fee|4.50\n",
       scoped_spec(good, child_types=("text", "text")))                        # 2 texts
    sp("Fee|Amount\nHandling|3.00\nService fee|4.50\n",
       scoped_spec(good, child_types=("number", "number")))                    # 0 texts
    sp("Fee|Amount\nHandling|3.00\nService fee|4.50\n",
       {"type": "list", "instructions": good,
        "items": {"type": "object",
                  "properties": {"description": {"type": "text",
                                                 "instructions": "Exact printed row label."},
                                 "amount": {"type": "number", "instructions": "x."},
                                 "extra": {"type": "text", "instructions": "y."}}}})
    sp("Fee|Amount\nHandling|3.00\nService fee|4.50\n",
       scoped_spec("Only rows with a printed fee",
                   text_instr="Printed label."))                               # label gate
    sp("Only rows summarizing the fees\nHandling|3.00\nService fee|4.50\n",
       scoped_spec("Only rows summarizing the fees"))                          # summar gate
    sp("Only rows use as fee markers\nHandling|3.00\n", scoped_spec(
        "Only rows use as fee markers"))                                       # use-as gate
    sp("No fees here\nHandling|3.00\nService fee|4.50\n",
       scoped_spec("No fees here"))                                            # no Only
    sp("Only rows\nHandling|3.00\nService fee|4.50\n", scoped_spec("Only rows"))
    sp("Only rows with never taxes\nHandling|3.00\nService fee|4.50\n",
       scoped_spec("Only rows with never taxes"))
    # offset accumulation: undelimited lines before the table
    sp("Preamble lines\nwithout delimiters\nFee|Amount\nHandling|3.00\nService fee|4.50\n",
       good_spec)
    # tax / goods roles
    sp("Tax|Amount\nVAT|3.00\nSales tax|4.50\n", scoped_spec("Only rows with tax"))
    sp("Goods|Amount\nWidget|3.00\nService|4.50\n",
       scoped_spec("Only rows listing goods"))
    # collision: description vs Description
    sp("Description|Amount\nA|3.00\nB|4.50\n",
       {"type": "list", "instructions": good,
        "items": {"type": "object",
                  "properties": {"Description": {"type": "text",
                                                 "instructions": "Exact printed row label."},
                                 "description": {"type": "number",
                                                 "instructions": "Printed amount."},
                                 "amount": {"type": "number", "instructions": "x."}}}})
    return cases


def gen_prepare(ref: Any) -> list:
    cases: list = []

    def prep(source: str, fields: dict, has_media: bool = False,
             scoped: bool = False) -> None:
        cases.append(rec("prepare", {"source": source, "fields": fields,
                                     "has_media": has_media,
                                     "allow_scoped_pairs": scoped},
                         (lambda s, f, h, a: lambda: ref.prepare(
                             s, f, has_media=h, allow_scoped_pairs=a))(
                             source, fields, has_media, scoped)))

    src = "Item|Qty|Price\nWidget|2|3.50\nGadget|1|12.00\n"
    list_field = {"type": "list", "instructions": "Extract the items.",
                  "items": {"type": "object", "properties": INV_PROPS}}
    prep(src, {"items": list_field}, has_media=True)
    prep(src, {"items": {"type": "string", "instructions": "x"}})
    prep(src, {"items": {"type": "list", "instructions": "x"}})               # items missing
    prep(src, {"items": {"type": "list", "instructions": "x", "items": "no"}})  # not dict
    prep(src, {"items": {"type": "list", "instructions": "x",
                         "items": {"type": "array"}}})                        # items not object
    explicit = {"type": "list",
                "instructions": "Extract one object per row of the item table.",
                "items": {"type": "object", "properties": INV_PROPS}}
    prep(src, {"items": explicit})
    prep(src, {"items": explicit | {"instructions": "one entry for each row"}})
    prep(src, {"items": explicit | {"instructions": "one record per row please"}})
    prep(src, {"items": explicit | {"instructions": "one object per line"}})   # no \brow\b
    prep(src, {"items": explicit | {"instructions": "ONE OBJECT PER ROW"}})
    prep(src, {"items": explicit | {"max_items": 1}})                          # 2 rows > 1
    prep(src, {"items": explicit | {"max_items": 5}})
    prep(src, {"items": explicit | {"max_items": "5"}})                        # TypeError
    prep(src, {"items": explicit | {"instructions": 5}})                       # TypeError
    prep(src, {"items": explicit | {"instructions": None}})
    # missing columns -> eligibility_only
    qty_null_src = "Item|Qty|Price\nWidget||3.50\nGadget||12.00\n"
    prep(qty_null_src, {"items": explicit})
    partial_src = "Item|Qty|Price\nWidget|2|3.50\nGadget||12.00\n"
    prep(partial_src, {"items": explicit})
    # scoped-pairs branch
    scoped_field = scoped_spec("Only rows with a printed fee")
    scoped_src = "Fee|Amount\nHandling|3.00\nService fee|4.50\n"
    prep(scoped_src, {"items": scoped_field}, scoped=True)
    prep(scoped_src, {"items": scoped_field}, scoped=False)
    prep(scoped_src, {"items": explicit})                                       # not scoped
    # wrapped propagation through explicit rows
    wrapped_src = ("Description|Quantity|Price\n"
                   "A Widget|,|\n"
                   "A much longer Widget description|2|3.50\n")
    wrapped_field = {"type": "list",
                     "instructions": "Join wrapped descriptions, one object per row.",
                     "items": {"type": "object", "properties": INV_PROPS}}
    prep(wrapped_src, {"items": wrapped_field})
    # multiple fields
    prep(src, {"items": explicit, "other": {"type": "text", "instructions": "x"}})
    return cases


def gen_membership(ref: Any) -> list:
    cases: list = []

    def mem(s: str) -> None:
        cases.append(rec("membership", {"instructions": s},
                         (lambda x: lambda: ref.membership_instructions(x))(s)))

    for s in [
        "Extract the rows",
        "Extract the `rows`",
        'Extract the "rows"',
        "Extract the \u201crows\u201d",
        "Extract the rows\nnext line",
        "Extract the 'literal rows'",
        "Extract the 'rows' exactly",
        "don't change anything",
        "it's fine",
        "'tis fine",
        "a 'b' c",
        "‘quoted rows’",
        "Extract the literal rows",
        "extract the VERBATIM rows",
        "a quoted phrase",
        "the quotation marks",
        "code snippet",
        "the block note",
        "label phrase",
        "quoted",
        "notes are notes",
        "labelled boxes",
        "Extract the rows. Do not join wrapped descriptions. Keep totals.",
        "Extract rows. do not join lines. Keep.",
        "Rows. Don't join descriptions. Totals.",
        "ROWS. NEVER COMBINE LINES. TOTALS.",
        "do not join rows",
        "do not join rows.",
        "do not join rows;",
        "  do not join rows  ",
        "don't join rows",
        "never join rows",
        "do not join wrapped descriptions",
        "do not join multiline descriptions",
        "do not join multi-line lines",
        "do not join continuation text",
        "do not join distinct rows",
        "do not join separate rows",
        "do not join duplicate rows",
        "do not join repeated rows",
        "do not join physical rows",
        "do not join rows or combine lines",
        "do not join rows or combine lines or merge descriptions",
        "do not join description lines",
        "do not join descriptions lines",
        "do not join rows. keep totals.",
        "join rows",
        "do not join",
        "do not join row",
        "do not separate rows",
        "do not join rowss",
        "never join the rows",
        "DO NOT JOIN ROWS",
        "Do Not Join Rows.",
        "Extract. Do not join rows. Keep. Do not merge lines.",
        "A. B. C.",
        "do not join rows\nmore text",
        "don\u2019t join rows",
        "do  not   join   rows",
        "do\tnot\tjoin\trows",
        "neverjoin rows",
        "do not join rows or",
        "do not join rows or combine",
    ]:
        mem(s)
    return cases


def gen_row_spec(ref: Any) -> list:
    cases: list = []
    items = {"type": "object",
             "properties": {"item": {"type": "text", "instructions": "Label."},
                            "price": {"type": "number", "instructions": "Price."}}}

    def rs(spec: dict, row: dict, eligibility: bool) -> None:
        cases.append(rec("row_spec", {"spec": spec, "row": row,
                                      "eligibility": eligibility},
                         (lambda s, r, e: lambda: ref.row_spec(s, r, eligibility=e))(
                             spec, row, eligibility)))

    base_spec = {"type": "list", "instructions": "Extract the items.", "items": items}
    row_full = mk_row()
    rs(base_spec, row_full, False)
    rs(base_spec, row_full, True)
    row_missing = mk_row(values={"item": None, "quantity": 2, "price": 3.0},
                         spans={"item": None, "quantity": [7, 8], "price": [9, 13]})
    rs(base_spec, row_missing, False)
    rs(base_spec, row_missing, True)
    row_scope = mk_row(scope_instruction="Scope instruction text. ")
    rs(base_spec, row_scope, True)
    rs(base_spec, row_scope, False)
    rs(base_spec | {"instructions": "Extract the `items` exactly."}, row_full, False)
    rs(base_spec | {"instructions": "Do not join wrapped descriptions."}, row_full, False)
    rs({"type": "list", "items": items}, row_full, False)                    # no instructions
    rs(base_spec | {"instructions": 5}, row_full, False)                     # TypeError
    rs(base_spec, row_full | {"scope_instruction": 5}, True)                 # concat TypeError
    rs(base_spec, mk_row(line='He said "hi"\n\t\\ ok'), False)               # json quoting
    rs(base_spec, mk_row(line="Ünïcödé \u0007 x"), False)                   # control char
    child_pre = {"type": "object",
                 "properties": {"item": {"type": "text", "nullable": False,
                                         "enum": ["x"], "instructions": "L."}}}
    rs({"type": "list", "instructions": "E.", "items": child_pre}, row_full, False)
    return cases


def gen_local_scope(ref: Any) -> list:
    cases: list = []

    def lsc(rows: list, queries: list, offset: int = 0) -> None:
        def call():
            inputs, names = ref.local_scope_context(rows, queries, offset=offset)
            return {"inputs": inputs, "names": names}
        cases.append(rec("local_scope", {"rows": rows, "queries": queries,
                                         "offset": offset}, call))

    scoped_rows = [mk_row(scope_instruction="S1. "), mk_row(scope_instruction="S2. ")]
    lsc([], ["q1"])
    lsc([{"line": "x"}], ["q1"])
    lsc([mk_row(scope_instruction="")], ["q1"])
    lsc(scoped_rows, ["q1", "q2"])
    lsc(scoped_rows, ["q1", "q2"], offset=5)
    lsc(scoped_rows, ["q1", "q1"])
    lsc(scoped_rows, ["q1"])
    lsc(scoped_rows[:1], [])
    lsc([mk_row(scope_instruction="S")], ["q1", "q2", "q3"])
    return cases


def gen_assemble(ref: Any) -> list:
    cases: list = []

    def asm(predictions: dict, rows: list, queries: list,
            eligibility: bool = False) -> None:
        cases.append(rec("assemble", {"predictions": predictions, "rows": rows,
                                      "queries": queries, "eligibility": eligibility},
                         (lambda p, r, q, e: lambda: ref.assemble(
                             p, r, q, eligibility=e))(predictions, rows, queries,
                                                      eligibility)))

    r1 = mk_row()
    r2 = mk_row(line="Gadget|1|12.00", values={"item": "Gadget", "quantity": 1,
                                               "price": 12.0},
                spans={"item": [0, 6], "quantity": [7, 8], "price": [9, 14]})
    q = ["q1", "q2"]
    asm({"q1": mk_answer(value={"item": "Widget", "quantity": 2, "price": 3.0},
                         p_null=0.25, log_probability=-0.5),
         "q2": mk_answer(value=None, p_null=0.5, log_probability=-0.25)},
        [r1, r2], q)
    asm({"q1": mk_answer(value="x", p_null=2, log_probability=-1),
         "q2": mk_answer(value="y", p_null=3, log_probability=-2)},
        [r1, r2], q)
    asm({"q1": mk_answer(value="x", p_null=1, log_probability=-1),
         "q2": mk_answer(value="y", p_null=0.5, log_probability=-2)},
        [r1, r2], q)
    asm({"q1": mk_answer(value="x"), "q2": mk_answer(value="y")}, [r1, r2], q)
    asm({"q1": mk_answer(value="x", valid=False), "q2": mk_answer(value="y")},
        [r1, r2], q)
    asm({"q1": mk_answer(value="x", complete=False), "q2": mk_answer(value="y")},
        [r1, r2], q)
    asm({"q1": mk_answer(value="x", log_probability=-0.5),
         "q2": mk_answer(value="y", log_probability=0.5)}, [r1, r2], q)
    asm({"q1": mk_answer(value="x", log_probability=-0.5)}, [r1], q)
    asm({"q1": mk_answer(value="x", confidence=0.75, p_null=0.1)}, [r1], ["q1"])
    asm({"q1": mk_answer(value={"a": 1})}, [r1], ["q1"])
    asm({"q1": mk_answer(value=None)}, [r1], ["q1"])
    asm({"q1": {"valid": True, "complete": True}}, [r1], ["q1"])               # no value key
    asm({"q1": mk_answer(value="x", p_null="z"), "q2": mk_answer(value="y", p_null=0.5)},
        [r1, r2], q)                                                            # min TypeError
    asm({"q1": mk_answer(value="x", log_probability="z")}, [r1], ["q1"])        # sum TypeError
    asm({"q1": mk_answer(value="x")}, [r1, r2], ["q1"])                         # zip ValueError
    asm({}, [r1], ["q1"])                                                       # KeyError
    asm({"q1": mk_answer(value="x")}, [r1], [])                                 # min empty
    # eligibility
    asm({"q1": mk_answer(value=True, p_excluded=0.5, log_probability=-0.5),
         "q2": mk_answer(value=False, p_excluded=0.25, log_probability=-0.25)},
        [r1, r2], q, eligibility=True)
    asm({"q1": mk_answer(value=1, p_excluded=0.5), "q2": mk_answer(value=True,
                                                                    p_excluded=0.25)},
        [r1, r2], q, eligibility=True)                                          # int 1 not True
    asm({"q1": mk_answer(value=True)}, [r1], ["q1"], eligibility=True)          # unscored
    asm({"q1": mk_answer(value=True, p_excluded=0.0)}, [r1], ["q1"],
        eligibility=True)                                                       # zero p
    asm({"q1": mk_answer(value=True, p_excluded=0.5, log_probability=-0.5),
         "q2": mk_answer(value=True, p_excluded=0.25, log_probability=-0.25)},
        [r1, r2], q, eligibility=True)                                          # product
    asm({"q1": mk_answer(value=None, p_excluded=0.5), "q2": mk_answer(value=False,
                                                                      p_excluded=0.25)},
        [r1, r2], q, eligibility=True)                                          # value type
    asm({"q1": mk_answer(value=True, p_excluded=0.5, log_probability=-0.5),
         "q2": mk_answer(value=True, p_excluded="x", log_probability=-0.25)},
        [r1, r2], q, eligibility=True)                                          # scored TypeError-free
    asm({"q1": mk_answer(value=True, p_excluded=1.5)}, [r1], ["q1"],
        eligibility=True)                                                       # out of range
    asm({"q1": mk_answer(value=True, p_excluded=-0.5)}, [r1], ["q1"],
        eligibility=True)
    asm({"q1": mk_answer(value=True, p_excluded=True)}, [r1], ["q1"],
        eligibility=True)                                                       # bool p
    asm({"q1": mk_answer(value=True, p_excluded=0.5, log_probability=0.5)},
        [r1], ["q1"], eligibility=True)                                         # positive lp
    asm({"q1": mk_answer(value=True, p_excluded=0.5)}, [r1], [], eligibility=True)  # empty elig
    return cases


FUZZ_TOKENS = [
    "Item", "Qty", "Price", "Widget", "Gadget", "fee", "tax", "rows", "lines",
    "descriptions", "join", "combine", "wrapped", "multiline", "do not", "never",
    "don't", "1", "2", "3.50", "$3.50", "(12.00)", "1,234.56", "", " ", "  ",
    "|", "\t", ",", ";", '"', "'", "`", "<table>", "</table>", "<tr>", "<td>",
    "<th>", "\n", "\r\n", "---", ":", "Ünïcödé", "日本語", "ß", "İ", "&amp;",
    "Exact printed row label", "Only", "goods", "products", "charges", "text",
    "12.00", "€50", "50%", "0", "-4", "+5", "abc",
]


def gen_fuzz(ref: Any) -> list:
    cases: list = []
    rng = random.Random(FUZZ_SEED)
    prop_pool = [
        INV_PROPS,
        props_override(note=INV_PROPS["item"] | {"instructions": "Note."}),
        {"description": {"type": "text", "instructions": "Exact printed row label."},
         "amount": {"type": "number", "instructions": "Printed amount."}},
        props_override(quantity=INV_PROPS["quantity"] | {"integer": True}),
        props_override(price=INV_PROPS["price"] | {"minimum": 0}),
    ]
    for _ in range(120):
        n_lines = rng.randint(0, 6)
        lines = []
        for _ in range(n_lines):
            n_cells = rng.randint(1, 4)
            cells = []
            for _ in range(n_cells):
                tok = rng.choice(FUZZ_TOKENS)
                if rng.random() < 0.15:
                    tok = '"' + tok.replace('"', '""') + '"'
                cells.append(tok)
            delim = rng.choice(["|", "\t", ",", ";"])
            lines.append(delim.join(cells))
        source = "\n".join(lines) + ("\n" if rng.random() < 0.7 else "")
        props = rng.choice(prop_pool)
        wrapped = rng.random() < 0.3
        cases.append(rec("candidates", {"source": source, "properties": props,
                                        "wrapped": wrapped},
                         (lambda s, p, w: lambda: ref.candidates(s, p, wrapped=w))(
                             source, props, wrapped)))
    mem_pool = ["join", "combine", "merge", "rows", "lines", "descriptions",
                "wrapped", "do not", "don't", "never", "separate", "independent",
                ".", ";", "\n", " ", "Extract", "the", "fee", "goods", "'x'",
                "`", '"', "“", "”", "‘", "’", "literal", "note", "label",
                "distinct", "duplicate", "text", "continuation", "multi-line",
                "multiline", "or", "Keep totals"]
    for _ in range(40):
        n_words = rng.randint(1, 12)
        s = " ".join(rng.choice(mem_pool) for _ in range(n_words))
        if rng.random() < 0.3:
            s = s.replace(" ", rng.choice([".", " ", ";", "\n"]), 1)
        cases.append(rec("membership", {"instructions": s},
                         (lambda x: lambda: ref.membership_instructions(x))(s)))
    for _ in range(20):
        fields = {}
        for i in range(rng.randint(1, 3)):
            kind = rng.randint(0, 3)
            if kind == 0:
                fields[f"f{i}"] = {"type": "list",
                                   "instructions": "Extract one object per row.",
                                   "items": {"type": "object", "properties": INV_PROPS}}
            elif kind == 1:
                fields[f"f{i}"] = scoped_spec("Only rows with a printed fee")
            elif kind == 2:
                fields[f"f{i}"] = {"type": "list",
                                   "instructions": "Extract the items.",
                                   "items": {"type": "object", "properties": INV_PROPS}}
            else:
                fields[f"f{i}"] = {"type": "text", "instructions": "x"}
        n_lines = rng.randint(0, 4)
        lines = []
        for _ in range(n_lines):
            n_cells = rng.randint(1, 3)
            delim = rng.choice(["|", "\t"])
            lines.append(delim.join(rng.choice(["Widget", "2", "3.50", "$1.00",
                                                "fee", "tax", "Item", "Qty"])
                                    for _ in range(n_cells)))
        source = "\n".join(lines) + ("\n" if lines else "")
        scoped = rng.random() < 0.5
        cases.append(rec("prepare", {"source": source, "fields": fields,
                                     "has_media": False,
                                     "allow_scoped_pairs": scoped},
                         (lambda s, f, a: lambda: ref.prepare(
                             s, f, allow_scoped_pairs=a))(source, fields, scoped)))
    return cases


def _casefold_esc(s: str) -> str:
    out = []
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif o < 0x20 or o == 0x7F:
            out.append("\\%03o" % o)
        else:
            out.append(ch)
    return "".join(out)


def emit_casefold() -> int:
    """Regenerate the k_casefold table in tools/server/server-table-rows.cpp
    (between its CASEFOLD-TABLE markers) from the running interpreter's
    str.casefold. Per-codepoint model, probe-verified against the reference
    (0 mismatches over seeded concatenation fuzz). Idempotent."""
    cpp_path = Path(__file__).resolve().parents[2] / "tools" / "server" / "server-table-rows.cpp"
    entries = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        folded = ch.casefold()
        if folded != ch:
            entries.append((cp, folded))
    lines = ['    {0x%04X, "%s"},' % (cp, _casefold_esc(repl))
             for cp, repl in entries]
    table = ("static const casefold_entry k_casefold[] = {\n"
             + "\n".join(lines) + "\n};")
    src = cpp_path.read_text(encoding="utf-8")
    head = "static const casefold_entry k_casefold[] = {"
    start = src.find(head)
    if start < 0:
        print("ERROR: k_casefold declaration not found in", cpp_path)
        return 1
    end = src.find("\n};", start)
    if end < 0:
        print("ERROR: k_casefold table end not found in", cpp_path)
        return 1
    cpp_path.write_text(src[:start] + table + src[end + 3:], encoding="utf-8")
    print(f"spliced {len(entries)} casefold entries into {cpp_path}")
    return 0


# ---------------------------------------------------------------- main

SECTION_ORDER = ["column", "header_keys", "join_wrapped", "candidates_delimited",
                 "candidates_html", "source_row", "wrapped_rows",
                 "scope_instruction", "scoped_pairs", "prepare", "membership",
                 "row_spec", "local_scope", "assemble", "fuzz_soup"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", type=Path,
                        help="clairic_runtime package directory (the reference tree)")
    parser.add_argument("--out", type=Path, default=GOLDENS / "table-rows.json")
    parser.add_argument("--emit-casefold", action="store_true",
                        help="regenerate the k_casefold table in tools/server/"
                             "server-table-rows.cpp from this interpreter's "
                             "str.casefold and exit (no --ref needed)")
    args = parser.parse_args()
    if args.emit_casefold:
        return emit_casefold()
    ref_dir = args.ref.resolve()
    ref = load_ref(ref_dir)

    sections = {
        "column": gen_column(ref),
        "header_keys": gen_header_keys(ref),
        "join_wrapped": gen_join_wrapped(ref),
        "candidates_delimited": gen_candidates_delimited(ref),
        "candidates_html": gen_candidates_html(ref),
        "source_row": gen_source_row(ref),
        "wrapped_rows": gen_wrapped_rows(ref),
        "scope_instruction": gen_scope_instruction(ref),
        "scoped_pairs": gen_scoped_pairs(ref),
        "prepare": gen_prepare(ref),
        "membership": gen_membership(ref),
        "row_spec": gen_row_spec(ref),
        "local_scope": gen_local_scope(ref),
        "assemble": gen_assemble(ref),
        "fuzz_soup": gen_fuzz(ref),
    }
    deps = {}
    for name in ("ar.py", "html_rows.py", "printed_numbers.py", "image_rows.py",
                 "schema.py"):
        path = ref_dir / name
        if path.exists():
            deps[name] = {"sha256": sha256_file(path)}
    meta = {
        "module": "table_rows",
        "reference": str(ref_dir / "table_rows.py"),
        "reference_sha256": sha256_file(ref_dir / "table_rows.py"),
        "dependencies": deps,
        "jsonschema": importlib.metadata.version("jsonschema"),
        "python": platform.python_version(),
        "fuzz_seed": FUZZ_SEED,
        "generated": str(date.today()),
        "generator": "tests/heuristics/gen_table_rows.py",
        "consumer": "tests/test-table-rows.cpp",
    }
    golden = {"meta": meta, "sections": sections}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
    total = sum(len(v) for v in sections.values())
    raised = sum(1 for v in sections.values() for c in v if "raised" in c)
    print(f"wrote {args.out}: {total} cases ({raised} raised), "
          f"sections: {', '.join(SECTION_ORDER)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
