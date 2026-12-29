"""Renders the synthetic receipt fixtures under fixtures/receipts/.

Every receipt is drawn from a data spec below; the expected values recorded in
each case's expected.json are the very render parameters (names, quantities,
prices, totals), so they are deterministic ground truth, not model guesses.

Outputs per case directory fixtures/receipts/case-NN-*/:
  image.png|jpg|webp   the rendered receipt (ground-truth bytes)
  request.json         the wire request, image inlined as base64 (wire shape
                       per api.py ClairImage {content_type, base64, rotation})
  expected.json        expect block + ground truth + image facts

Run: python3 generators/gen_receipts.py   (from the fixtures/ root)
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

from common import (
    FIXTURES,
    FONT_MONO,
    FONT_MONO_BOLD,
    cents,
    font,
    money,
    money_f,
    to_inline_image,
    write_json,
)

W = 760
MARGIN = 44
CONTENT_W = W - 2 * MARGIN

CASES_DIR = FIXTURES / "receipts"


# ---------------------------------------------------------------- rendering


def _text_right(draw: ImageDraw.ImageDraw, xy, text, fnt, fill="black"):
    x, y = xy
    draw.text((x - draw.textlength(text, font=fnt), y), text, font=fnt, fill=fill)


def _rule(draw: ImageDraw.ImageDraw, y):
    draw.line([(MARGIN, y), (W - MARGIN, y)], fill="black", width=1)
    return y + 18


def render_receipt(spec: dict, rotate90ccw: bool = False) -> Image.Image:
    """Receipt-style render: centered bold merchant, mono body, right-aligned amounts."""
    f_merchant = font(FONT_MONO_BOLD, 30)
    f_addr = font(FONT_MONO, 18)
    f_body = font(FONT_MONO, 20)
    f_total = font(FONT_MONO_BOLD, 22)

    height = 40 + 46 + 26 + 20 + len(spec["items"]) * 32 + 2 * 40 + 4 * 32 + 220
    img = Image.new("RGB", (W, height), "white")
    d = ImageDraw.Draw(img)
    y = 40

    d.text(((W - d.textlength(spec["merchant"], font=f_merchant)) / 2, y), spec["merchant"], font=f_merchant, fill="black")
    y += 46
    if spec.get("address"):
        d.text(((W - d.textlength(spec["address"], font=f_addr)) / 2, y), spec["address"], font=f_addr, fill="black")
        y += 26
    y = _rule(d, y)

    if spec.get("doc_label"):
        d.text((MARGIN, y), spec["doc_label"], font=f_body, fill="black")
        y += 32
    y += 8
    d.text((MARGIN, y), f"Date: {spec['date']}", font=f_body, fill="black")
    y += 30
    if spec.get("time"):
        d.text((MARGIN, y), f"Time: {spec['time']}", font=f_body, fill="black")
        y += 30
    y += 10
    y = _rule(d, y)

    for item in spec["items"]:
        name = item["name"] if item["qty"] == 1 else f"{item['qty']} x {item['name']}"
        d.text((MARGIN, y), name, font=f_body, fill="black")
        _text_right(d, (W - MARGIN, y), money(cents(item["amount"])), f_body)
        y += 32
    y += 8
    y = _rule(d, y)

    for label, amount in spec["total_lines"]:
        f = f_total if label in ("Total", "GRAND TOTAL") else f_body
        d.text((MARGIN, y), label, font=f, fill="black")
        _text_right(d, (W - MARGIN, y), money(cents(amount)), f)
        y += 32
    y += 8

    for line in spec.get("payment_lines", []):
        d.text((MARGIN, y), line, font=f_body, fill="black")
        y += 30
    y += 10
    y = _rule(d, y)
    d.text(((W - d.textlength("Thank you!", font=f_body)) / 2, y), "Thank you!", font=f_body, fill="black")
    y += 46

    img = img.crop((0, 0, W, y))
    if rotate90ccw:
        # stored sideways; the request's rotation flag (90 clockwise degrees)
        # restores the upright reading orientation (api.py ClairImage.to_pil).
        img = img.rotate(90, expand=True, fillcolor="white")
    return img


def render_table_receipt(spec: dict) -> Image.Image:
    """Grid-table receipt: Item | Qty | Price | Amount rows, for row heuristics."""
    f_head = font(FONT_MONO_BOLD, 20)
    f_body = font(FONT_MONO, 19)
    f_merchant = font(FONT_MONO_BOLD, 28)

    cols = [320, 70, 130, 160]  # sums to 680 = CONTENT_W
    row_h = 36
    head_h = 40
    height = 40 + 44 + 24 + 20 + 3 * 32 + head_h + len(spec["rows"]) * row_h + 3 * 34 + 160
    img = Image.new("RGB", (W, height), "white")
    d = ImageDraw.Draw(img)
    y = 40
    d.text(((W - d.textlength(spec["merchant"], font=f_merchant)) / 2, y), spec["merchant"], font=f_merchant, fill="black")
    y += 44
    d.text((MARGIN, y), f"Date: {spec['date']}", font=f_body, fill="black")
    y += 24 + 20
    y = _rule(d, y)
    y += 6

    x0, y0 = MARGIN, y
    tw = sum(cols)
    # header
    d.rectangle([x0, y0, x0 + tw, y0 + head_h], outline="black", width=2)
    cx = x0
    for i, (head, w) in enumerate(zip(["Item", "Qty", "Price", "Amount"], cols)):
        anchor = "la" if i == 0 else "ra"
        tx = cx + 8 if i == 0 else cx + w - 8
        d.text((tx, y0 + head_h / 2), head, font=f_head, fill="black", anchor="lm" if i == 0 else "rm")
        cx += w
        if i < len(cols) - 1:
            d.line([(cx, y0), (cx, y0 + head_h + len(spec["rows"]) * row_h)], fill="black", width=1)
    # rows
    ry = y0 + head_h
    for row in spec["rows"]:
        d.line([(x0, ry), (x0 + tw, ry)], fill="black", width=1)
        vals = [row["item"], str(row["qty"]), money(cents(row["unit_price"])), money(cents(row["amount"]))]
        cx = x0
        for i, (v, w) in enumerate(zip(vals, cols)):
            tx = cx + 8 if i == 0 else cx + w - 8
            d.text((tx, ry + row_h / 2), v, font=f_body, fill="black", anchor="lm" if i == 0 else "rm")
            cx += w
        ry += row_h
    d.line([(x0, ry), (x0 + tw, ry)], fill="black", width=1)
    d.rectangle([x0, y0, x0 + tw, ry], outline="black", width=2)

    y = ry + 20
    for label, amount in spec["total_lines"]:
        f = f_head if label == "Total" else f_body
        d.text((MARGIN, y), label, font=f, fill="black")
        _text_right(d, (W - MARGIN, y), money(cents(amount)), f)
        y += 34
    y += 10
    img = img.crop((0, 0, W, y + 30))
    return img


# ---------------------------------------------------------------- case specs

def receipt_spec(**kw):
    base = dict(
        merchant="Merchant", address="", doc_label="", date="2026-12-01", time="",
        items=[], total_lines=[], payment_lines=[],
    )
    base.update(kw)
    return base


SPECS = {
    "case-01-grocery": dict(
        kind="receipt", rotate=False, ext="png", mime="image/png",
        spec=receipt_spec(
            merchant="Fresh & Co Grocers", address="14 Harrow Lane, Bristol",
            date="2026-12-05", time="17:32",
            items=[
                {"name": "Apples, 1kg bag", "qty": 1, "amount": "3.20"},
                {"name": "Whole milk, 2L", "qty": 1, "amount": "1.85"},
                {"name": "Country bread", "qty": 1, "amount": "2.40"},
            ],
            total_lines=[("Subtotal", "7.45"), ("Total", "7.45")],
            payment_lines=["Paid by cash. Tendered 10.00. Change: 2.55"],
        ),
        fields={
            "merchant": {"type": "text", "instructions": "The merchant name."},
            "date": {"type": "date", "instructions": "The receipt date."},
            "time": {"type": "time", "instructions": "The printed time of sale."},
            "subtotal": {"type": "number", "decimals": 2, "instructions": "The printed subtotal."},
            "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
            "payment_method": {"type": "enum", "enum": ["cash", "card", "transfer"], "instructions": "How the receipt was paid."},
            "items": {"type": "list", "items": "text", "max_items": 5, "instructions": "The purchased item names, in printed order."},
            "change": {"type": "number", "decimals": 2, "instructions": "The printed change."},
        },
        ground_truth={
            "merchant": "Fresh & Co Grocers",
            "date": "2026-12-05",
            "time": "17:32:00",
            "subtotal": money_f(cents("7.45")),
            "total": money_f(cents("7.45")),
            "payment_method": "cash",
            "items": ["Apples, 1kg bag", "Whole milk, 2L", "Country bread"],
            "change": money_f(cents("2.55")),
        },
    ),
    "case-02-invoice": dict(
        kind="receipt", rotate=False, ext="png", mime="image/png",
        spec=receipt_spec(
            merchant="Bluepeak Components Ltd", address="Unit 7, Severn Business Park",
            doc_label="Invoice BP-2026-1183", date="2026-11-28",
            items=[
                {"name": "Sensor array", "qty": 2, "amount": "30.00"},
                {"name": "Controller board", "qty": 3, "amount": "22.50"},
            ],
            total_lines=[("Subtotal", "52.50"), ("VAT 20%", "10.50"), ("Total", "63.00")],
            payment_lines=["Terms: net 30 days."],
        ),
        fields={
            "merchant": {"type": "text", "instructions": "The vendor name."},
            "invoice_number": {"type": "text", "instructions": "The printed invoice number."},
            "date": {"type": "date", "instructions": "The invoice date."},
            "subtotal": {"type": "number", "decimals": 2, "instructions": "The printed subtotal."},
            "vat": {"type": "number", "decimals": 2, "instructions": "The printed VAT amount."},
            "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
            "items": {"type": "list", "items": "text", "max_items": 4, "instructions": "The purchased item names, in printed order."},
        },
        ground_truth={
            "merchant": "Bluepeak Components Ltd",
            "invoice_number": "BP-2026-1183",
            "date": "2026-11-28",
            "subtotal": money_f(cents("52.50")),
            "vat": money_f(cents("10.50")),
            "total": money_f(cents("63.00")),
            "items": ["Sensor array", "Controller board"],
        },
    ),
    "case-03-jpeg": dict(
        kind="receipt", rotate=False, ext="jpg", mime="image/jpeg",
        spec=receipt_spec(
            merchant="Corner Cup Coffee", address="9 Wharf Road, Bristol",
            date="2026-12-09", time="08:15",
            items=[
                {"name": "Flat white", "qty": 1, "amount": "4.50"},
                {"name": "Blueberry muffin", "qty": 1, "amount": "3.25"},
            ],
            total_lines=[("Subtotal", "7.75"), ("VAT included", "0.00"), ("Total", "7.75")],
            payment_lines=["Paid by card."],
        ),
        fields={
            "merchant": {"type": "text", "instructions": "The merchant name."},
            "date": {"type": "date", "instructions": "The receipt date."},
            "time": {"type": "time", "instructions": "The printed time of sale."},
            "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
            "payment_method": {"type": "enum", "enum": ["cash", "card", "transfer"], "instructions": "How the receipt was paid."},
            "items": {"type": "list", "items": "text", "max_items": 4, "instructions": "The purchased item names, in printed order."},
        },
        ground_truth={
            "merchant": "Corner Cup Coffee",
            "date": "2026-12-09",
            "time": "08:15:00",
            "total": money_f(cents("7.75")),
            "payment_method": "card",
            "items": ["Flat white", "Blueberry muffin"],
        },
    ),
    "case-04-fuel": dict(
        kind="receipt", rotate=False, ext="webp", mime="image/webp",
        spec=receipt_spec(
            merchant="RoadFuel Station 12", address="Motorway M5, junction 21",
            doc_label="Pump 3 - Diesel", date="2026-12-11", time="19:48",
            items=[
                {"name": "Diesel, 38.20 L at 1.65 per litre", "qty": 1, "amount": "63.03"},
            ],
            total_lines=[("Total", "63.03")],
            payment_lines=["Paid by card."],
        ),
        fields={
            "merchant": {"type": "text", "instructions": "The merchant name."},
            "date": {"type": "date", "instructions": "The purchase date."},
            "time": {"type": "time", "instructions": "The printed time."},
            "volume_litres": {"type": "number", "decimals": 2, "instructions": "The litres pumped."},
            "price_per_litre": {"type": "number", "decimals": 2, "instructions": "The printed price per litre."},
            "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
            "payment_method": {"type": "enum", "enum": ["cash", "card", "transfer"], "instructions": "How the purchase was paid."},
        },
        ground_truth={
            "merchant": "RoadFuel Station 12",
            "date": "2026-12-11",
            "time": "19:48:00",
            "volume_litres": money_f(cents("38.20")),
            "price_per_litre": money_f(cents("1.65")),
            "total": money_f(cents("63.03")),
            "payment_method": "card",
        },
    ),
    "case-05-rotation": dict(
        kind="receipt", rotate=True, ext="png", mime="image/png", rotation=90,
        spec=receipt_spec(
            merchant="Hillside Deli", address="22 Magpie Road",
            date="2026-12-06", time="12:10",
            items=[
                {"name": "Ham sandwich", "qty": 1, "amount": "6.40"},
                {"name": "Iced tea", "qty": 1, "amount": "2.75"},
                {"name": "Crisps, ready salted", "qty": 1, "amount": "1.30"},
            ],
            total_lines=[("Subtotal", "10.45"), ("Total", "10.45")],
            payment_lines=["Paid by cash. Tendered 15.00. Change: 4.55"],
        ),
        fields={
            "merchant": {"type": "text", "instructions": "The merchant name."},
            "date": {"type": "date", "instructions": "The receipt date."},
            "time": {"type": "time", "instructions": "The printed time of sale."},
            "subtotal": {"type": "number", "decimals": 2, "instructions": "The printed subtotal."},
            "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
            "payment_method": {"type": "enum", "enum": ["cash", "card", "transfer"], "instructions": "How the receipt was paid."},
            "items": {"type": "list", "items": "text", "max_items": 5, "instructions": "The purchased item names, in printed order."},
            "change": {"type": "number", "decimals": 2, "instructions": "The printed change."},
        },
        ground_truth={
            "merchant": "Hillside Deli",
            "date": "2026-12-06",
            "time": "12:10:00",
            "subtotal": money_f(cents("10.45")),
            "total": money_f(cents("10.45")),
            "payment_method": "cash",
            "items": ["Ham sandwich", "Iced tea", "Crisps, ready salted"],
            "change": money_f(cents("4.55")),
        },
        note=(
            "image.png is the upright receipt rotated 90 degrees counter-clockwise at "
            "storage time; request.json declares rotation: 90 (clockwise degrees to "
            "apply). api.py ClairImage.to_pil does rotate(-90, expand=True), so the "
            "runtime reads it upright and the ground truth equals the upright render."
        ),
    ),
    "case-06-table": dict(
        kind="table", rotate=False, ext="png", mime="image/png",
        spec=receipt_spec(
            merchant="Ironside Hardware", date="2026-12-08",
            rows=[
                {"item": "Nails, 60mm box", "qty": 50, "unit_price": "0.10", "amount": "5.00"},
                {"item": "Hinges, pair", "qty": 12, "unit_price": "1.25", "amount": "15.00"},
                {"item": "Screws, pack 100", "qty": 200, "unit_price": "0.02", "amount": "4.00"},
                {"item": "Tape, 48m", "qty": 6, "unit_price": "2.10", "amount": "12.60"},
            ],
            total_lines=[("Subtotal", "36.60"), ("Discount", "1.60"), ("Total", "35.00")],
        ),
        fields={
            "merchant": {"type": "text", "instructions": "The merchant name."},
            "date": {"type": "date", "instructions": "The printed date."},
            "rows": {
                "type": "list",
                "items": {
                    "type": "object",
                    "properties": {
                        "item": {"type": "text"},
                        "qty": {"type": "number", "integer": True},
                        "unit_price": {"type": "number", "decimals": 2},
                        "amount": {"type": "number", "decimals": 2},
                    },
                },
                "max_items": 6,
                "instructions": "Every row of the printed table, in printed order.",
            },
            "subtotal": {"type": "number", "decimals": 2, "instructions": "The printed subtotal."},
            "discount": {"type": "number", "decimals": 2, "instructions": "The printed discount."},
            "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
        },
        ground_truth={
            "merchant": "Ironside Hardware",
            "date": "2026-12-08",
            "rows": [
                {"item": "Nails, 60mm box", "qty": 50, "unit_price": 0.10, "amount": 5.00},
                {"item": "Hinges, pair", "qty": 12, "unit_price": 1.25, "amount": 15.00},
                {"item": "Screws, pack 100", "qty": 200, "unit_price": 0.02, "amount": 4.00},
                {"item": "Tape, 48m", "qty": 6, "unit_price": 2.10, "amount": 12.60},
            ],
            "subtotal": money_f(cents("36.60")),
            "discount": money_f(cents("1.60")),
            "total": money_f(cents("35.00")),
        },
        note="Table-shaped image: targets the image_rows / image_table_rows row heuristics.",
    ),
    "case-07-payments": dict(
        kind="receipt", rotate=False, ext="png", mime="image/png",
        spec=receipt_spec(
            merchant="Wheelwright Cycles", address="5 Abbey Gateway",
            date="2026-12-04", time="10:22",
            items=[
                {"name": "Service call, basic", "qty": 1, "amount": "45.00"},
                {"name": "Brake pads, pair", "qty": 1, "amount": "5.00"},
            ],
            total_lines=[("Subtotal", "50.00"), ("Total", "50.00")],
            payment_lines=["Paid by card 40.00", "Paid by cash 10.00", "Change: 0.00"],
        ),
        fields={
            "merchant": {"type": "text", "instructions": "The merchant name."},
            "date": {"type": "date", "instructions": "The receipt date."},
            "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
            "payments": {
                "type": "list", "items": "number", "source_only": True,
                "instructions": "Every separately printed payment received, in printed order.",
            },
            "change": {"type": "number", "decimals": 2, "instructions": "The printed change."},
            "items": {"type": "list", "items": "text", "max_items": 4, "instructions": "The purchased item names, in printed order."},
        },
        ground_truth={
            "merchant": "Wheelwright Cycles",
            "date": "2026-12-04",
            "total": money_f(cents("50.00")),
            "payments": [money_f(cents("40.00")), money_f(cents("10.00"))],
            "change": money_f(cents("0.00")),
            "items": ["Service call, basic", "Brake pads, pair"],
        },
        note=(
            "payments is source_only (reference: contracts.py allows source_only on "
            "number lists; PR #33729 rejected source_only outright - paladin follows "
            "the reference). source_only answers copy printed literals, so the list "
            "is deterministic."
        ),
    ),
}

STATE = "Read the attached receipt image."


def main() -> None:
    for case_id, case in SPECS.items():
        case_dir = CASES_DIR / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        if case["kind"] == "table":
            img = render_table_receipt(case["spec"])
        else:
            img = render_receipt(case["spec"], rotate90ccw=case["rotate"])

        image_path = case_dir / f"image.{case['ext']}"
        if case["ext"] == "png":
            img.save(image_path, "PNG")
        elif case["ext"] == "jpg":
            img.save(image_path, "JPEG", quality=92, subsampling=0)
        elif case["ext"] == "webp":
            img.save(image_path, "WEBP", lossless=True, method=6)
        else:
            raise AssertionError(case["ext"])

        data = image_path.read_bytes()
        image_obj = to_inline_image(case["mime"], data)
        if case.get("rotation"):
            image_obj["rotation"] = case["rotation"]

        request = {"state": STATE, "images": [image_obj], "fields": case["fields"]}
        write_json(case_dir / "request.json", request)

        expected = {
            "fixture": f"receipts/{case_id}",
            "expect": {"request": "accept", "answers": "golden pending oracle"},
            "ground_truth": case["ground_truth"],
            "basis": (
                "ground_truth entries are the render parameters of image.* : "
                "generators/gen_receipts.py drew exactly these strings and numbers. "
                "The oracle (deferred) compares paladin and reference outputs to these."
            ),
            "image": {
                "file": f"image.{case['ext']}",
                "format": case["mime"],
                "width": img.width,
                "height": img.height,
                "bytes": len(data),
            },
        }
        if case.get("note"):
            expected["note"] = case["note"]
        if case.get("rotation"):
            expected["rotation_flag"] = case["rotation"]
        write_json(case_dir / "expected.json", expected)
        print(f"{case_id}: {img.width}x{img.height} {case['ext']} {len(data)} bytes")


if __name__ == "__main__":
    main()