"""Builds the text-state field fixtures under fixtures/fields/.

One directory per document style; each request.json is a realistic state
document plus a fields schema; each expected.json records the values the
state uniquely determines (ground truth) and marks everything model-dependent
as "golden pending oracle" (the oracle is deferred by the operator).

The 13 paladin field types (plan G3) are covered across the set:
  head-read:  date, time, datetime, duration, compute, estimate, forecast, date-lists
  generative: text, number, boolean, enum, object

Run: python3 generators/gen_fields.py   (from the fixtures/ root)
"""

from __future__ import annotations

from common import FIXTURES, write_json

OUT = FIXTURES / "fields"

SCH = "clairic_runtime/clair_schema.py"
CON = "clairic_runtime/contracts.py"
API = "clairic_runtime/api.py"
README = "HF Cloudflare/clairic-flash README.md (input format)"
LISTS = "clairic_runtime/lists.py"

SPECS: dict[str, dict] = {}


def fixture(doc_style: str, state: str, fields: dict, truth: dict, basis: str, sources: list[str], note: str = "", reference_date: str = "") -> None:
    SPECS[doc_style] = dict(state=state, fields=fields, truth=truth, basis=basis, sources=sources, note=note, reference_date=reference_date)


# ------------------------------------------------------------------ invoices

fixture(
    "invoice-basic",
    (
        "Invoice from Northwind Supply. Issued 2026-09-02.\n"
        "Bill to: Acme Retail GmbH, 12 Market Street, Berlin.\n"
        "Invoice number: NW-2026-0917. Terms: net 30.\n"
        "Items:\n"
        "- Wireless keyboard, 3 at 45.00 each, 135.00\n"
        "- USB-C hub, 2 at 60.00 each, 120.00\n"
        "- Laptop stand, 1 at 85.00, 85.00\n"
        "Subtotal: 340.00 EUR\n"
        "VAT 19%: 64.60 EUR\n"
        "Total due: 404.60 EUR\n"
        "Due date: 2026-10-02.\n"
    ),
    {
        "vendor": {"type": "text", "instructions": "The invoice vendor."},
        "invoice_number": {"type": "text", "instructions": "The printed invoice number."},
        "issued": {"type": "date", "instructions": "The issue date."},
        "due": {"type": "date", "instructions": "The due date."},
        "subtotal": {"type": "number", "decimals": 2, "instructions": "The printed subtotal."},
        "total": {"type": "number", "decimals": 2, "instructions": "The printed total due."},
        "terms": {"type": "enum", "enum": ["net 15", "net 30", "net 60"], "instructions": "The payment terms."},
        "items": {"type": "list", "items": "text", "max_items": 5, "instructions": "The purchased item names, in order."},
    },
    {
        "vendor": "Northwind Supply",
        "invoice_number": "NW-2026-0917",
        "issued": "2026-09-02",
        "due": "2026-10-02",
        "subtotal": 340.00,
        "total": 404.60,
        "terms": "net 30",
        "items": ["Wireless keyboard", "USB-C hub", "Laptop stand"],
    },
    "Every ground-truth value appears verbatim in the state or is its printed arithmetic (340.00 + 64.60 = 404.60).",
    [README, SCH, CON],
)

fixture(
    "invoice-compute",
    (
        "Quotation from Bluepeak Components for the Acme order dated 2026-11-03.\n"
        "Unit prices: sensor array 120.00 EUR x 4 = 480.00 EUR; controller board 75.50 EUR x 6 = 453.00 EUR; "
        "cable set 12.25 EUR x 10 = 122.50 EUR.\n"
        "A 10% discount applies to the goods total.\n"
        "Shipping is a flat 18.40 EUR.\n"
        "VAT 19% applies to the discounted goods plus shipping.\n"
    ),
    {
        "goods_total": {"type": "compute", "decimals": 2, "instructions": "The sum of the three printed line amounts."},
        "discount": {"type": "compute", "decimals": 2, "instructions": "Ten percent of the goods total."},
        "goods_after_discount": {"type": "compute", "decimals": 2, "instructions": "The goods total minus the discount."},
        "shipping": {"type": "number", "decimals": 2, "instructions": "The printed flat shipping."},
        "vat": {"type": "compute", "decimals": 2, "instructions": "Nineteen percent of the discounted goods plus shipping, rounded half up."},
        "grand_total": {"type": "compute", "decimals": 2, "instructions": "The discounted goods plus shipping plus VAT."},
        "issued": {"type": "date", "instructions": "The order date."},
    },
    {
        "goods_total": 1055.50,
        "discount": 105.55,
        "goods_after_discount": 949.95,
        "shipping": 18.40,
        "vat": 183.99,
        "grand_total": 1152.34,
        "issued": "2026-11-03",
    },
    (
        "Arithmetic from the state: 480.00+453.00+122.50 = 1055.50; 10% = 105.55; "
        "1055.50-105.55 = 949.95; 949.95+18.40 = 968.35; 19% = 183.9865 -> 183.99 half-up; "
        "968.35+183.99 = 1152.34."
    ),
    [SCH, "llama.cpp PR #33729 (compute selects the typed numeric head)"],
    note="compute fields are worked out from the state; the arithmetic chain is deterministic.",
)

# ---------------------------------------------------------------- receipt text state

fixture(
    "receipt-text",
    (
        "RECEIPT - Daily Crumb Bakery, 14 Harrow Lane\n"
        "Date: 2026-12-01  Time: 08:45\n"
        "Register 2, Transaction 0173\n"
        "Sourdough loaf 7.50\n"
        "Butter croissant 3.20\n"
        "Orange juice 4.85\n"
        "Subtotal 15.55\n"
        "VAT 7% 1.09\n"
        "Total 16.64\n"
        "Paid by card. Change: 0.00\n"
        "The ovens ran 26 hours that day; the bakery opened at 06:00.\n"
    ),
    {
        "merchant": {"type": "text", "instructions": "The merchant name."},
        "date": {"type": "date", "instructions": "The receipt date."},
        "time": {"type": "time", "instructions": "The printed time of sale."},
        "subtotal": {"type": "number", "decimals": 2, "instructions": "The printed subtotal."},
        "vat": {"type": "number", "decimals": 2, "instructions": "The printed VAT."},
        "total": {"type": "number", "decimals": 2, "instructions": "The printed total."},
        "paid_card": {"type": "boolean", "instructions": "True if the receipt was paid by card."},
        "payment_method": {"type": "enum", "enum": ["cash", "card", "transfer"], "instructions": "How the receipt was paid."},
        "items": {"type": "list", "items": "text", "max_items": 5, "instructions": "The purchased item names, in printed order."},
        "oven_hours": {"type": "duration", "unit": "hours", "integer": True, "instructions": "How many hours the ovens ran."},
    },
    {
        "merchant": "Daily Crumb Bakery",
        "date": "2026-12-01",
        "time": "08:45:00",
        "subtotal": 15.55,
        "vat": 1.09,
        "total": 16.64,
        "paid_card": True,
        "payment_method": "card",
        "items": ["Sourdough loaf", "Butter croissant", "Orange juice"],
        "oven_hours": 26,
    },
    "Values verbatim in the state; times are answered as HH:MM:SS (clair_schema.format_time).",
    [README, SCH, CON],
)

# ---------------------------------------------------------------- financial statement

fixture(
    "financial-statement",
    (
        "Meridian Textiles AS - income statement, fiscal year 2025, audited.\n"
        "Revenue 4,820,000 EUR. Cost of goods sold 2,955,000 EUR. Gross profit 1,865,000 EUR.\n"
        "Operating expenses 1,204,500 EUR. Operating profit 660,500 EUR.\n"
        "Tax 147,800 EUR. Net profit 512,700 EUR.\n"
        "Audit opinion: unqualified.\n"
        "Balance sheet at 2025-12-31: current assets 2,310,000 EUR, non-current assets 4,150,000 EUR, "
        "total assets 6,460,000 EUR, equity 3,905,000 EUR, liabilities 2,555,000 EUR.\n"
        "Revenue guidance for the next quarter: growth between 2% and 8% over the prior-year quarter.\n"
        "Monthly revenue for October, November and December 2025: 412,000; 438,500; 451,200 EUR.\n"
        "Forecast the monthly revenue for January and February 2026.\n"
    ),
    {
        "revenue": {"type": "number", "instructions": "The printed revenue."},
        "cogs": {"type": "number", "instructions": "The printed cost of goods sold."},
        "gross_profit": {"type": "compute", "instructions": "Revenue minus cost of goods sold."},
        "operating_expenses": {"type": "number", "instructions": "The printed operating expenses."},
        "operating_profit": {"type": "compute", "instructions": "Gross profit minus operating expenses."},
        "net_profit": {"type": "compute", "instructions": "Operating profit minus tax."},
        "opinion": {"type": "enum", "enum": ["unqualified", "qualified", "adverse", "disclaimer"], "instructions": "The audit opinion."},
        "fiscal_year_end": {"type": "date", "instructions": "The balance sheet date."},
        "assets": {
            "type": "object",
            "properties": {
                "current": {"type": "number"},
                "noncurrent": {"type": "number"},
                "total": {"type": "number"},
            },
            "instructions": "The balance sheet asset rows.",
        },
        "growth_estimate": {"type": "estimate", "min": 0, "max": 20, "unit": "percent", "instructions": "Next-quarter revenue growth."},
        "monthly_revenue": {"type": "list", "items": "number", "max_items": 5, "instructions": "The three printed monthly revenues, in order."},
        "revenue_forecast": {"type": "forecast", "min": 300000, "max": 600000, "horizon": 2, "interval": "month", "instructions": "Monthly revenue for January and February 2026."},
    },
    {
        "revenue": 4820000,
        "cogs": 2955000,
        "gross_profit": 1865000,
        "operating_expenses": 1204500,
        "operating_profit": 660500,
        "net_profit": 512700,
        "opinion": "unqualified",
        "fiscal_year_end": "2025-12-31",
        "assets": {"current": 2310000, "noncurrent": 4150000, "total": 6460000},
        "monthly_revenue": [412000, 438500, 451200],
    },
    "Printed numbers verbatim; compute chain: 4820000-2955000=1865000; 1865000-1204500=660500; 660500-147800=512700; 2310000+4150000=6460000.",
    [SCH, CON, README],
    note="growth_estimate (estimate) and revenue_forecast (forecast -> 2 estimate steps) stay with the oracle.",
)

# ---------------------------------------------------------------- schedule

fixture(
    "schedule",
    (
        "Northline Rail - winter maintenance schedule, effective 2026-12-14.\n"
        "Inspection dates: 2026-12-20, 2026-12-27, 2027-01-03, 2027-01-10, 2027-01-17, 2027-01-24.\n"
        "Train 402 departs Kings Cross 07:12, arrives York 08:41. The journey takes 1 hour 29 minutes.\n"
        "Train 418 departs 09:05 and arrives York the same day at 10:52.\n"
        "Signal engineers on duty per night: between 6 and 9.\n"
        "The next full closure begins 2027-02-01 and lasts 96 hours.\n"
        "Night shift starts 22:00 and ends 06:00.\n"
        "On-time performance target: 92%. Service status: planned.\n"
    ),
    {
        "effective": {"type": "date", "instructions": "The schedule effective date."},
        "inspections": {"type": "list", "items": "date", "max_items": 8, "instructions": "Every inspection date, in printed order."},
        "departs": {"type": "time", "instructions": "The departure time of train 402."},
        "arrives": {"type": "time", "instructions": "The arrival time of train 402."},
        "journey": {"type": "duration", "unit": "minutes", "integer": True, "instructions": "The journey time of train 402 in minutes."},
        "arrival_418": {"type": "datetime", "instructions": "The arrival of train 418 on the reference date."},
        "crew": {"type": "estimate", "min": 4, "max": 12, "instructions": "Signal engineers on duty per night."},
        "closure_start": {"type": "date", "instructions": "The start of the next full closure."},
        "closure": {"type": "duration", "unit": "hours", "integer": True, "instructions": "How long the closure lasts."},
        "shift_start": {"type": "time", "instructions": "When the night shift starts."},
        "shift_end": {"type": "time", "instructions": "When the night shift ends."},
        "on_time_target": {"type": "number", "unit": "percent", "instructions": "The on-time performance target."},
        "status": {"type": "enum", "enum": ["planned", "delayed", "cancelled", "completed"], "instructions": "The service status."},
    },
    {
        "effective": "2026-12-14",
        "inspections": ["2026-12-20", "2026-12-27", "2027-01-03", "2027-01-10", "2027-01-17", "2027-01-24"],
        "departs": "07:12:00",
        "arrives": "08:41:00",
        "journey": 89,
        "arrival_418": "2026-12-14T10:52:00",
        "closure_start": "2027-02-01",
        "closure": 96,
        "shift_start": "22:00:00",
        "shift_end": "06:00:00",
        "on_time_target": 92,
        "status": "planned",
    },
    (
        "1 hour 29 minutes = 89 minutes; reference_date anchors arrival_418 to 2026-12-14; "
        "times answered as HH:MM:SS."
    ),
    [SCH, CON, API],
    note="request carries reference_date 2026-12-14; crew (estimate) stays with the oracle.",
    reference_date="2026-12-14",
)

# ---------------------------------------------------------------- table-shaped states

fixture(
    "table-pipe",
    (
        "Stock table, warehouse 4, counted 2026-12-10.\n"
        "| sku | name | qty | unit_price | amount |\n"
        "| A-101 | steel bolt m8 | 1200 | 0.35 | 420.00 |\n"
        "| A-102 | steel nut m8 | 2400 | 0.22 | 528.00 |\n"
        "| B-201 | copper pipe 1m | 85 | 14.90 | 1266.50 |\n"
        "| B-202 | pvc elbow | 310 | 1.15 | 356.50 |\n"
        "Amounts total 2571.00.\n"
    ),
    {
        "counted": {"type": "date", "instructions": "The count date."},
        "rows": {
            "type": "list",
            "items": {
                "type": "object",
                "properties": {
                    "sku": {"type": "text"},
                    "name": {"type": "text"},
                    "qty": {"type": "number", "integer": True},
                    "unit_price": {"type": "number", "decimals": 2},
                    "amount": {"type": "number", "decimals": 2},
                },
            },
            "max_items": 8,
            "instructions": "Every row of the stock table, in printed order.",
        },
        "total": {"type": "compute", "decimals": 2, "instructions": "The sum of the amount column."},
    },
    {
        "counted": "2026-12-10",
        "rows": [
            {"sku": "A-101", "name": "steel bolt m8", "qty": 1200, "unit_price": 0.35, "amount": 420.00},
            {"sku": "A-102", "name": "steel nut m8", "qty": 2400, "unit_price": 0.22, "amount": 528.00},
            {"sku": "B-201", "name": "copper pipe 1m", "qty": 85, "unit_price": 14.90, "amount": 1266.50},
            {"sku": "B-202", "name": "pvc elbow", "qty": 310, "unit_price": 1.15, "amount": 356.50},
        ],
        "total": 2571.00,
    },
    "Pipe-delimited table in the state; row values verbatim; 420.00+528.00+1266.50+356.50 = 2571.00.",
    [CON, "clairic_runtime/table_rows.py", "clairic_runtime/row_omission.py"],
    note="Table-shaped text state: targets the table_rows / row_omission heuristics.",
)

fixture(
    "table-html",
    (
        "<p>Payroll extract, week 50 of 2026.</p>\n"
        "<table>\n"
        "<tr><th>name</th><th>hours</th><th>rate</th><th>pay</th></tr>\n"
        "<tr><td>Ana Silva</td><td>38</td><td>21.50</td><td>817.00</td></tr>\n"
        "<tr><td>Bo Chen</td><td>41</td><td>19.75</td><td>809.75</td></tr>\n"
        "<tr><td>Cira Adams</td><td>36</td><td>24.00</td><td>864.00</td></tr>\n"
        "</table>\n"
        "<p>Week ends 2026-12-13.</p>\n"
    ),
    {
        "week_end": {"type": "date", "instructions": "The end of the payroll week."},
        "employees": {
            "type": "list",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "text"},
                    "hours": {"type": "number", "integer": True},
                    "rate": {"type": "number", "decimals": 2},
                    "pay": {"type": "number", "decimals": 2},
                },
            },
            "max_items": 5,
            "instructions": "Every payroll row, in printed order.",
        },
        "pay_total": {"type": "compute", "decimals": 2, "instructions": "The sum of the pay column."},
    },
    {
        "week_end": "2026-12-13",
        "employees": [
            {"name": "Ana Silva", "hours": 38, "rate": 21.50, "pay": 817.00},
            {"name": "Bo Chen", "hours": 41, "rate": 19.75, "pay": 809.75},
            {"name": "Cira Adams", "hours": 36, "rate": 24.00, "pay": 864.00},
        ],
        "pay_total": 2490.75,
    },
    "HTML table state; row values verbatim; 817.00+809.75+864.00 = 2490.75.",
    [CON, "clairic_runtime/html_rows.py"],
    note="HTML-shaped text state: targets the html_rows heuristic.",
)

fixture(
    "table-aligned",
    (
        "Ferry manifest, port of Kinsale, sailing 2026-12-11.\n"
        "VEHICLE        CLASS      WEIGHT_KG  FEE_EUR\n"
        "Car            standard    1450      32.00\n"
        "Van            standard    2300      48.50\n"
        "Motorcycle     light        260      18.00\n"
        "Bus            heavy       11800     95.00\n"
        "Fees total 193.50 EUR.\n"
    ),
    {
        "sailing": {"type": "date", "instructions": "The sailing date."},
        "vehicles": {
            "type": "list",
            "items": {
                "type": "object",
                "properties": {
                    "vehicle": {"type": "text"},
                    "klass": {"type": "text"},
                    "weight_kg": {"type": "number", "integer": True},
                    "fee": {"type": "number", "decimals": 2},
                },
            },
            "max_items": 6,
            "instructions": "Every manifest row, in printed order.",
        },
        "fee_total": {"type": "compute", "decimals": 2, "instructions": "The sum of the fee column."},
        "heaviest": {"type": "number", "integer": True, "instructions": "The largest printed weight."},
    },
    {
        "sailing": "2026-12-11",
        "vehicles": [
            {"vehicle": "Car", "klass": "standard", "weight_kg": 1450, "fee": 32.00},
            {"vehicle": "Van", "klass": "standard", "weight_kg": 2300, "fee": 48.50},
            {"vehicle": "Motorcycle", "klass": "light", "weight_kg": 260, "fee": 18.00},
            {"vehicle": "Bus", "klass": "heavy", "weight_kg": 11800, "fee": 95.00},
        ],
        "fee_total": 193.50,
        "heaviest": 11800,
    },
    "Whitespace-aligned column state; row values verbatim; 32.00+48.50+18.00+95.00 = 193.50.",
    [CON, "clairic_runtime/table_rows.py"],
    note="Fixed-width aligned columns: a third table style for the row heuristics.",
)

# ---------------------------------------------------------------- all 13 types

fixture(
    "all-types-13",
    (
        "Weekly operations report, week 50, Rivertown plant, covering 2026-12-07 to 2026-12-13.\n"
        "Plant manager: Dana Whitfield.\n"
        "Output: 12,450 units against a target between 11,000 and 14,000.\n"
        "Downtime: 3 hours 20 minutes on line 2, on Tuesday.\n"
        "The last inspection passed on 2026-12-12 at 15:40.\n"
        "Lines inspected and passed: 2026-12-08, 2026-12-10, 2026-12-12.\n"
        "Day shift runs 06:00 to 14:00; the night shift runs 22:00 to 06:00.\n"
        "Overtime was approved for the week.\n"
        "Quality rating: A.\n"
        "Scrap estimate for next week: between 1.5% and 3%.\n"
        "Forecast the weekly output for week 51 and week 52.\n"
        "Revenue this week: 268,400 EUR. Expenses: 191,250 EUR.\n"
        "The maintenance contract renews on 2027-01-15.\n"
    ),
    {
        "manager": {"type": "text", "instructions": "The plant manager."},
        "output": {"type": "number", "integer": True, "instructions": "The units produced."},
        "week_end": {"type": "date", "instructions": "The last day of the reported week."},
        "inspection": {"type": "datetime", "instructions": "When the last inspection passed."},
        "shift_start": {"type": "time", "instructions": "When the day shift starts."},
        "downtime": {"type": "duration", "unit": "minutes", "integer": True, "instructions": "The downtime on line 2 in minutes."},
        "passed_lines": {"type": "list", "items": "date", "max_items": 6, "instructions": "The dates of the inspections that passed."},
        "overtime": {"type": "boolean", "instructions": "True if overtime was approved."},
        "quality": {"type": "enum", "enum": ["A", "B", "C", "D"], "instructions": "The quality rating."},
        "scrap": {"type": "estimate", "min": 0, "max": 5, "unit": "percent", "instructions": "Next week's scrap rate."},
        "output_forecast": {"type": "forecast", "min": 10000, "max": 15000, "horizon": 2, "interval": "week", "instructions": "Weekly output for weeks 51 and 52."},
        "margin": {"type": "compute", "decimals": 2, "instructions": "Revenue minus expenses."},
        "plant": {
            "type": "object",
            "properties": {"name": {"type": "text"}, "manager": {"type": "text"}},
            "instructions": "The plant name and its manager.",
        },
    },
    {
        "manager": "Dana Whitfield",
        "output": 12450,
        "week_end": "2026-12-13",
        "inspection": "2026-12-12T15:40:00",
        "shift_start": "06:00:00",
        "downtime": 200,
        "passed_lines": ["2026-12-08", "2026-12-10", "2026-12-12"],
        "overtime": True,
        "quality": "A",
        "margin": 77150.00,
        "plant": {"name": "Rivertown", "manager": "Dana Whitfield"},
    },
    "One field per paladin field type: 3h20m = 200 minutes; 268400-191250 = 77150.00.",
    [SCH, CON, README],
    note="scrap (estimate) and output_forecast (forecast -> 2 estimate steps) stay with the oracle.",
)


def main() -> None:
    for name, spec in SPECS.items():
        request = {"state": spec["state"], "fields": spec["fields"]}
        if spec.get("reference_date"):
            request["reference_date"] = spec["reference_date"]
        case_dir = OUT / name
        write_json(case_dir / "request.json", request)
        expected = {
            "fixture": f"fields/{name}",
            "doc_style": name,
            "expect": {"request": "accept", "answers": "golden pending oracle"},
            "ground_truth": spec["truth"],
            "basis": spec["basis"],
            "contract_sources": spec["sources"],
        }
        if spec.get("note"):
            expected["note"] = spec["note"]
        if spec.get("reference_date"):
            expected["reference_date"] = spec["reference_date"]
        write_json(case_dir / "expected.json", expected)
        print(f"fields/{name}: {len(spec['fields'])} fields")


if __name__ == "__main__":
    main()