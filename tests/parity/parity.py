#!/usr/bin/env python3
"""S10 parity harness for paladin /v1/extraction.

Channels
--------
seed replay   The ported PR #33729 unit test (tests/test-server-component) consumes the
              PR-validated expected values verbatim: case-parse (query order, rows, spec
              derivation) and case-answers (synthetic head-row replays through
              format_answers). Exact-match gate. rows.json carries the machine-readable
              rows; the query order derived here is checked against it.
http contract Every fixture request POSTed to a live paladin (ship flags, see server_cmd).
              Per-case policy: gated status + response shape, ground-truth deltas where
              the fixture determines values by construction.
              GT mismatches are classified per model-error-agreement rule: paladin == oracle
              (model-error agreement) -> advisory REVIEW with provenance; paladin !=
              oracle -> hard FAIL.
decode parity ship decode vs PALADIN_EXTRACT_CPU_READOUT=1 server decode on the SAME
              artifact and backend (server restart between modes). Intra-backend
              decode-op tolerance: exact or f32 epsilon (<= 2.2e-7 relative).
cross backend CUDA-ship vs Vulkan-ship responses. Estimate/forecast point values
              pass the inter-backend gate inter-backend gate (decision-exact sub-gate +
              noise-scale sanity band + distribution-shape tolerance); every other
              value f32-exact; confidence and probability leaves report-only
              (unbounded at low margin).
goldens       paladin/tests/goldens/*.json (S9) when present: oracle contract-shaped
              responses + provenance. Schema-tolerant loader; absent directory is the
              harness-ready state, not a failure.

Tolerances (design D8 + dispatch constraints; S11 reclassification per D8)
---------------------------------------------
  value-exact quants (Q8_0, Q5_K_M)   numbers within f32 epsilon (2.2e-7 rel), strings exact
  functional tier (Q4_K_M and other   D8: "the full quant ladder = functional parity (serves,
    ladder quants)                    schema-valid, well-formed spans". Numeric comparisons
                                      in the golden + ground-truth channels are ADVISORY:
                                      deltas reported as DRIFT regardless of magnitude,
                                      never FAIL. Functional gates stay hard: status policy,
                                      error/answer shape, field presence, usage shape, spans,
                                      seed replay, decode-intra, cross-backend gate
                                      (inter-backend gate: decision-exact + sanity band +
                                      shape tolerance).
                                      Within-band numeric drift still reads 0.5%
                                      (compute/duration/number), 1.0% (estimate/forecast).
  GT channel: model-error-agreement   model-error-agreement rule (project criterion: the
    (fixture disagrees with BOTH)     binary "must functionally perform the same as the
                                      clairic python code"): a fixture ground-truth
                                      mismatch where paladin == oracle is model-level
                                      error, not paladin divergence -> advisory REVIEW
                                      class with provenance (case, field, expected,
                                      oracle, paladin), surfaced in reports, never a
                                      gate FAIL; paladin != oracle stays hard FAIL.
                                      Oracle evidence comes from the S9 golden records;
                                      a GT mismatch with no golden for the case/field
                                      stays hard (agreement unproven).
  accuracy floors                     documentation obligation, not a gate — Xylolabs
                                      accuracy-by-size.csv, Q4_K_M row verbatim: top1
                                      94.724%, mean_kl 0.029317, ppl 6.057086 (aggregate
                                      mixed chat + WikiText-2; ladder span Q8_0 97.952%
                                      top-1 -> Q2_K 86.366%). Aggregate accuracy bounds
                                      aggregate behavior only — never per-field: a
                                      single-field categorical swing (compute grand_total
                                      rel 0.879 oracle-vs-paladin) is model-level
                                      instability on a low-confidence compute field (S2
                                      precedent: the BF16 oracle itself missed human GT
                                      by ~90%). Sub-4.5 bpw IQ variants best-effort, not
                                      gated below Q4_K_M.
  intra-backend decode-op             exact or f32 epsilon (<= 2.2e-7)
  cross-backend: estimate/forecast    inter-backend gate (project ruling; FAIL 1
    point values                      adjudicated INHERENT distributional movement):
                                      decision-exact sub-gate (sign/exponent class —
                                      row-level bin/gate/margin classes land at S13,
                                      absent from HTTP responses) + point-value sanity
                                      band at noise scale (~5%), replacing the flat
                                      +/-0.25% bin-flip band from S6's 10-case
                                      observation
  cross-backend: distribution stats   estimate/forecast mean/median/p10/p90/quantiles are
    (mean/median/p10/p90)             shape-tolerance gated: |delta| <= 5% anchored to
                                      max(|q_a|,|q_b|, point-value magnitude) so
                                      floor-level quantiles do not false-FAIL; beyond
                                      = localized structural anomaly. Intra-backend
                                      decode parity keeps them report-only.
  cross-backend: every other field    f32 epsilon; a compute/duration flip is a FAIL
  confidence / p_null / p_below /     report-only: relative deltas unbounded at low
  p_above / null-field guess          margin; the guess of a null-valued field carries
                                      no decoded information
  usage.passes                        shape gate (keys, int, passes >= 1); value parity
                                      vs goldens report-only until D10 multi-pass (S12)

  exit codes                          0 clean; 1 parity-gate failure (replay, per-case
                                      status/shape, decode, cross-backend, usage);
                                      2 ground-truth-only failure (value-exact-tier numeric
                                      divergence, or non-numeric divergence at any tier —
                                      model-behavior signal; functional-tier numeric
                                      divergence is advisory DRIFT and never gates;
                                      model-error-agreement REVIEW rows never gate,
                                      model-error-agreement rule);
                                      3 blocker — Vulkan cannot bind the NVIDIA dGPU
                                      (the AMD iGPU is banned, device-pin rule; the Vulkan
                                      run pins VK_ICD_FILENAMES to the NVIDIA ICD)

Numbers are compared through the harvested Python-float-repr formatter (py_float)
so representation never disagrees with value.

usage: parity.py [--self-test] [--backend cuda|vulkan|both|none] [--only SUBSTR]
                 [--skip-replay] [--skip-decode-parity] [--skip-cross-backend]
                 [--fixtures DIR] [--goldens DIR] [--gguf PATH] [--mmproj PATH]
                 [--port BASE] [--json PATH] [--quiet]
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# constants — D8 tolerances and paladin's current contract state
# ---------------------------------------------------------------------------

TOL_F32_EPS = 2.2e-7        # intra-backend decode-op / value-exact-quant numeric band
# inter-backend gate: estimate/forecast tolerance across CUDA and Vulkan.
# The flat +/-0.25% bin-flip band (TOL_BIN_FLIP, S6 10-case observation) is REPLACED —
# FAIL 1 adjudicated INHERENT (distributional movement on a wide high-entropy prior,
# zero backend defect; /tmp/parity-diag-fail1/report.md). Semantics: decision-exact
# sub-gate (sign/exponent class; row-level bin/gate/margin classes land at S13 —
# absent from HTTP responses) + noise-scale sanity band on point values + shape
# tolerance on quantile vectors. Intra-backend decode-op band and GT channel unchanged.
TOL_POINT_SANITY = 0.05     # inter-backend estimate/forecast point-value sanity band
TOL_SHAPE_REL = 0.05        # quantile-vector tolerance, anchored to point magnitude
TOL_GT_NUM = 0.005          # ground-truth band, compute/duration/number (functional tier;
                            # beyond band = advisory DRIFT, D8 reclassification)
TOL_GT_EST = 0.01           # ground-truth band, estimate/forecast (S2 measured 0.4%
                            # BF16-vs-Q4_K_M; beyond band = advisory DRIFT)
VALUE_EXACT_QUANTS = ("Q8_0", "Q5_K_M")

HEAD_TYPES = {"date", "time", "datetime", "duration", "compute", "estimate", "forecast"}
HEAD_LIST_ITEMS = {"date"}

# Generated fields and media serving landed with the INT/G3/G5 integration; the
# harness classifies every served case through the real comparison channels. The
# only PENDING class left is the ship-flag capacity boundary.

# server ship flags (S7 serve note + S8 ship-flag correction + S11 #12 capacity fix):
#   -b 4096 + -ub 4096 REQUIRED (the head reads the whole prompt in one pass; default 512 < seed
#              prompts -> S8 admission-guard 400). The effective ubatch clamps to min(n_batch, -ub)
#              (src/llama-context.cpp), so -ub alone stays at the default n_batch 2048 and any
#              >2048-token one-pass input trips the guard - #12 (33-item list = 2563 tokens) was this
#   --parallel 4 -kvu --kv-unified-per-slot 4096 for multi-slot; NEVER -c (pins the pool,
#              kills kv_unified and clamps n_ctx_slot)
SERVER_FLAGS = ["--parallel", "4", "-kvu", "--kv-unified-per-slot", "4096", "-b", "4096", "-ub", "4096"]
# media chains (real invoices: head prompt > 4096/slot) need the 8192 floor
# (D-20261215-02 amended 2026-12-25); override the whole flag list when needed:
if os.environ.get("PALADIN_PARITY_SERVER_FLAGS"):
    SERVER_FLAGS = os.environ["PALADIN_PARITY_SERVER_FLAGS"].split()

DEFAULT_GGUF = os.path.expanduser("~/models/clairic-flash-Q4_K_M-clairic.gguf")  # override with --gguf or PALADIN_PARITY_GGUF
DEFAULT_MMPROJ = os.path.expanduser("~/.cache/s1-vulkan-smoke/mmproj-clairic-flash-Q8_0.gguf")  # override with --mmproj or PALADIN_PARITY_MMPROJ; an absent path keeps the without-mmproj 501 contract
DEFAULT_DISCOVER = {
    "cuda": "build/bin/paladin",
    "vulkan": "build/bin/paladin",
    "test": "build/bin/test-server-component",
}
GPU_FREE_MIB_NEEDED = 8000


# --- host portability: target-GPU vendor drives ICD pin, device ban, VRAM readout --------
# On hybrid-graphics NVIDIA workstations the AMD *iGPU* is banned (the desktop
# crashes under Vulkan load); discrete-AMD hosts are exempt. One vendor knob
# keeps the harness correct on both host kinds (NVIDIA dGPU vs AMD discrete).
# Env PALADIN_PARITY_VENDOR overrides detection.
_VENDOR_CACHE = None


def detect_vendor() -> str:
    global _VENDOR_CACHE
    if _VENDOR_CACHE is not None:
        return _VENDOR_CACHE
    ov = os.environ.get("PALADIN_PARITY_VENDOR", "").strip().lower()
    if ov in ("nvidia", "amd"):
        _VENDOR_CACHE = ov
        return ov
    try:  # an NVIDIA GPU present?
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                             timeout=5).stdout
        if re.search(r"GPU \d|NVIDIA", out, re.IGNORECASE):
            _VENDOR_CACHE = "nvidia"
            return "nvidia"
    except Exception:
        pass
    try:  # an AMD discrete GPU present (PCI vendor 0x1002)?
        for vf in sorted(Path("/sys/class/drm").glob("card*/device/vendor")):
            if vf.read_text(errors="replace").strip() == "0x1002":
                _VENDOR_CACHE = "amd"
                return "amd"
    except Exception:
        pass
    _VENDOR_CACHE = "unknown"
    return "unknown"


def default_gguf() -> str:
    return DEFAULT_GGUF


def default_discover() -> dict:
    if detect_vendor() == "amd":  # AMD host: one Vulkan build, no CUDA artifact
        b = "build/bin"
        return {"cuda": b + "/paladin-cuda-absent", "vulkan": b + "/paladin",
                "test": b + "/test-server-component"}
    return DEFAULT_DISCOVER

# leaves compared report-only (relative deltas unbounded at low margin)
REPORT_ONLY_LEAF_RE = re.compile(r"(confidence|confidences|p_null|p_nulls|p_below|p_above)$")
ESTIMATE_VALUE_KEYS = {"value"}  # point estimate — gated at the bin-flip band
ESTIMATE_STAT_KEYS = {"mean", "median", "p10", "p90", "quantiles"}  # distributional, report-only


def log(msg: str, quiet: bool = False):
    if not quiet:
        print(f"[parity {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# harvested Python-float-repr formatter (decision_py_float port)
# ---------------------------------------------------------------------------

def py_float(v: float) -> str:
    """repr() of a Python float: the shortest digits that read back the same, exponent
    form outside 1e-4 <= |v| < 1e16, trailing .0 on integers."""
    if v != v:
        return "nan"
    if v == float("inf"):
        return "inf"
    if v == float("-inf"):
        return "-inf"
    # the fewest digits that read back the same
    sci = None
    for prec in range(0, 17):
        cand = f"%.{prec}e" % v
        if float(cand) == v:
            sci = cand
            break
    assert sci is not None
    pos_e = sci.index("e")
    exp = int(sci[pos_e + 1:])
    sign = ""
    digits = ""
    for ch in sci[:pos_e]:
        if ch == "-":
            sign = "-"
        elif ch != ".":
            digits += ch
    n = len(digits)
    if exp < -4 or exp >= 16:
        return sign + digits[:1] + ("." + digits[1:] if n > 1 else "") + \
            "e" + ("-" if exp < 0 else "+") + f"{abs(exp):02d}"
    if exp >= n - 1:
        return sign + digits + "0" * (exp - (n - 1)) + ".0"
    if exp >= 0:
        return sign + digits[:exp + 1] + "." + digits[exp + 1:]
    return sign + "0." + "0" * (-exp - 1) + digits


def fmt(v) -> str:
    """canonical display of any JSON leaf; floats through py_float"""
    if isinstance(v, float):
        return py_float(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)


# ---------------------------------------------------------------------------
# comparison primitives
# ---------------------------------------------------------------------------

def rel_err(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1e-30)
    return abs(a - b) / scale


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def _decision_class(v: float) -> tuple:
    """Decision-exact class of a point value (inter-backend gate): (sign, exponent).
    Zero is its own sign class; exponent = floor(log10(|v|)) (None at zero) — the
    order-of-magnitude class. The diagnostic's row-level classes (bin argmax, gate
    side, top-2 margin ordering, GATE sigmoid) are absent from HTTP responses;
    S13 adds them at row level. Sign/exponent are the response-derivable ones."""
    if v == 0.0:
        return (0, None)
    return (1 if v > 0 else -1, math.floor(math.log10(abs(v))))


def _shape_anchor(fa: dict, fb: dict, k: str, va: float, vb: float) -> float:
    """Tolerance anchor for a distributional stat leaf (inter-backend gate): a stat and
    its field's point value share one scale (quantiles of the same decoded
    distribution), so anchor to max(|q_a|, |q_b|, |value_a|, |value_b|) — a p10 at
    a distribution floor must not false-FAIL on noise-scale jitter."""
    anchor = max(abs(va), abs(vb))
    path, last = k.rsplit(".", 1)
    m = re.search(r"\[(\d+)\]$", last)
    for flat in (fa, fb):
        if m:
            cands = (f"{path}.value[{m.group(1)}]", f"{path}.steps[{m.group(1)}].value",
                     f"{path}.value")
        else:
            cands = (f"{path}.value",)
        for ck in cands:
            v = flat.get(ck)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                anchor = max(anchor, abs(float(v)))
                break
    return anchor


def compare_leaves(fa: dict, fb: dict, tol_num: float, tol_est: float,
                   est_fields: set, extra_report_only: frozenset = frozenset(),
                   decision_gate: bool = False) -> dict:
    """compare two flattened payload dicts.

    Returns {"mismatches": [(key, a, b, rel, reason)], "reports": [(key, a, b, rel,
    reason)], "max_rel": float}. mismatches = hard failures; reports = tolerated
    deltas; reason names the gate that fired (None on legacy band paths).

    decision_gate=False (intra-backend decode parity, generic): tolerated classes
    are confidence/probability leaves, estimate/forecast distributional stats
    (mean/median/p10/p90/quantiles — bin-derived, the confidence class), null-value
    guesses, extra_report_only keys; the estimate point-estimate "value" leaf is
    gated at tol_est.

    decision_gate=True (inter-backend, inter-backend gate): estimate "value" leaves pass
    the decision-exact sub-gate (sign/exponent class — a flip is a mismatch at any
    delta) then tol_est as the noise-scale sanity band; distributional stats leaves
    are shape-tolerance gated (quantile vectors anchored to the field's point
    magnitude) instead of report-only. Localized structural anomalies still FAIL.
    """
    mismatches, reports = [], []
    max_rel = 0.0
    keys = sorted(set(fa) | set(fb))
    for k in keys:
        va, vb = fa.get(k, "<missing>"), fb.get(k, "<missing>")
        if va == vb and not (isinstance(va, float) and isinstance(vb, float)):
            continue
        leaf = k.rsplit(".", 1)[-1].split("[")[0]
        segs = k.split(".")
        field = (segs[1] if segs[0] == "answers" and len(segs) > 1 else segs[0]).split("[")[0]
        est_field = field in est_fields
        stats_leaf = est_field and leaf in ESTIMATE_STAT_KEYS
        shape_gated = decision_gate and stats_leaf
        if REPORT_ONLY_LEAF_RE.search(leaf) or k in extra_report_only or stats_leaf:
            if va == "<missing>" or vb == "<missing>":
                mismatches.append((k, va, vb, None, "presence diff"))  # shape gate
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)) \
                    and not isinstance(va, bool) and not isinstance(vb, bool):
                r = rel_err(float(va), float(vb))
                if va != vb:
                    if shape_gated:
                        if abs(float(va) - float(vb)) <= TOL_SHAPE_REL \
                                * _shape_anchor(fa, fb, k, float(va), float(vb)):
                            reports.append((k, va, vb, r, "within shape tolerance"))
                        else:
                            mismatches.append((k, va, vb, r, "beyond shape tolerance"))
                    else:
                        reports.append((k, va, vb, r, None))
                    max_rel = max(max_rel, r)
            elif va != vb:
                reports.append((k, va, vb, None, None))  # value diff in a report-only class
            continue
        if isinstance(va, bool) or isinstance(vb, bool):
            if va != vb:
                mismatches.append((k, va, vb, None, None))
            continue
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if va == vb:
                continue
            if decision_gate and est_field and leaf in ESTIMATE_VALUE_KEYS:
                ca, cb = _decision_class(float(va)), _decision_class(float(vb))
                r = rel_err(float(va), float(vb))
                max_rel = max(max_rel, r)
                if ca != cb:
                    mismatches.append((k, va, vb, r, f"decision-class flip {ca} vs {cb}"))
                elif r > tol_est:
                    mismatches.append((k, va, vb, r, "beyond sanity band"))
                else:
                    reports.append((k, va, vb, r, "within sanity band"))
                continue
            tol = tol_est if (est_field and leaf in ESTIMATE_VALUE_KEYS) else tol_num
            r = rel_err(float(va), float(vb))
            max_rel = max(max_rel, r)
            if r <= tol:
                reports.append((k, va, vb, r, None))
            else:
                mismatches.append((k, va, vb, r, None))
            continue
        if va != vb:
            mismatches.append((k, va, vb, None, None))
    return {"mismatches": mismatches, "reports": reports, "max_rel": max_rel}


def estimate_fields_of(request: dict) -> set:
    out = set()
    for name, spec in (request.get("fields") or {}).items():
        if spec.get("type") in ("estimate", "forecast"):
            out.add(name)
    return out


def null_value_guesses(flat: dict) -> frozenset:
    """the guess of a null-valued field carries no decoded information (the default
    artifact of a null decode) — report-only"""
    out = set()
    for k, v in flat.items():
        if k.endswith(".value") and v is None:
            g = k[: -len(".value")] + ".guess"
            if g in flat:
                out.add(g)
    return frozenset(out)


def field_context(flat_a: dict, flat_b: dict, mismatch_keys: list) -> list:
    """per mismatched field: value/confidence/p_null leaves from both sides — indexed
    leaves (answers.sales.value[1], answers.sales.steps[1].value) included; the margin
    context for adjudicating low-margin flips"""
    ctx, seen = [], set()
    for k, *_ in mismatch_keys:
        field = (k.split(".")[1] if k.startswith("answers.") else k.split(".")[0]).split("[")[0]
        if field in seen:
            continue
        seen.add(field)
        entry = {"field": field}
        for tag, flat in (("a", flat_a), ("b", flat_b)):
            row = {}
            for fk, fv in flat.items():
                if not fk.startswith(f"answers.{field}.") or isinstance(fv, (dict, list)):
                    continue
                rest = fk[len(f"answers.{field}."):]
                leaf = rest.rsplit(".", 1)[-1].split("[")[0]
                if leaf in ("value", "confidence", "p_null"):
                    row[fk] = fv
            entry[tag] = dict(sorted(row.items())[:16])
        ctx.append(entry)
    return ctx


# ---------------------------------------------------------------------------
# fixture loading
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Case:
    name: str                     # fixture-relative id, e.g. "fields/invoice-basic"
    kind: str                     # seed-parse|seed-answers|seed-invalid|field|receipt|boundary-accept|boundary-reject
    request: dict                 # expanded ($file -> base64)
    raw_request: dict             # on-disk form
    expected: dict | None
    media: list                   # [{path, content_type, bytes}]
    generative: bool              # any field the typed head cannot read (routed generatively)
    has_media: bool = False       # request carries images/documents
    body: dict | None = None      # seed-invalid: the raw body string to POST
    rows_file: dict | None = None # seed-answers: rows.json


def _resolve_payload(rel: str, bases: tuple) -> Path:
    """$file refs are boundary-relative per the generators' rule — both generators
    resolve them as FIXTURES/"boundary"/<ref> (the gen_boundaries sanity loop asserts
    every target exists at generation time); the manifest prose ("relative to the
    fixtures root") is wrong — the fixtures root has no payloads/. Bases are tried in
    order; a dangling ref is a hard error, never a basename guess."""
    for b in bases:
        p = b / rel
        if p.is_file():
            return p
    raise FileNotFoundError(f"$file {rel!r}: not found under bases {[str(b) for b in bases]}")


def expand_payloads(obj, root: Path, collected: list | None = None, bases: tuple = ()):
    """S9 convention: {"content_type": ..., "$file": "<rel path>"} expands to
    {"content_type": ..., "base64": ...}; collected (optional) records the expansion."""
    bs = tuple(bases) or (root,)
    if isinstance(obj, dict):
        if "$file" in obj:
            path = _resolve_payload(obj["$file"], bs)
            data = path.read_bytes()
            out = {k: v for k, v in obj.items() if k != "$file"}
            out["base64"] = base64.b64encode(data).decode()
            if collected is not None:
                collected.append({
                    "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                    "content_type": out.get("content_type"), "bytes": len(data)})
            return out
        return {k: expand_payloads(v, root, collected, bs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_payloads(v, root, collected, bs) for v in obj]
    return obj


def is_head_field(spec: dict) -> bool:
    t = spec.get("type")
    if t in HEAD_TYPES:
        return True
    if t == "list":
        items = spec.get("items")
        return isinstance(items, str) and items in HEAD_LIST_ITEMS
    return False


def derive_queries(fields: dict) -> list:
    """query order per server-extraction.cpp: the fields in order (a forecast becomes its
    horizon steps in place, a list keeps its own row-less query), then the list items
    appended at the end (max_items + 1 of them)."""
    queries, items = [], []
    for name, spec in fields.items():
        t = spec.get("type")
        if t == "forecast":
            for i in range(1, int(spec.get("horizon", 1)) + 1):
                queries.append(f"{name}.{i}")
        elif t == "list":
            queries.append(name)
            for i in range(1, int(spec.get("max_items", 0)) + 2):
                items.append(f"{name}.item{i}")
        else:
            queries.append(name)
    return queries + items


def load_cases(root: Path) -> tuple[list, dict]:
    manifest = json.loads((root / "manifest.json").read_text())
    cases: list[Case] = []
    file_count = sum(1 for p in root.rglob("*") if p.is_file())
    for req_path in sorted(root.rglob("request.json")):
        cdir = req_path.parent
        rel = cdir.relative_to(root).as_posix()
        raw = json.loads(req_path.read_text())
        exp_path = cdir / "expected.json"
        expected = json.loads(exp_path.read_text()) if exp_path.exists() else None
        media: list = []
        request = expand_payloads(raw, root, media, (root / "boundary", cdir, cdir.parent))
        has_media = bool(request.get("images")) or bool(request.get("documents"))
        fields = request.get("fields") or {}
        generative = any(not is_head_field(spec) for spec in fields.values()
                         if isinstance(spec, dict))
        if rel == "seed-pr33729/case-parse":
            kind = "seed-parse"
        elif rel == "seed-pr33729/case-answers":
            kind = "seed-answers"
        elif rel.startswith("fields/"):
            kind = "field"
        elif rel.startswith("receipts/"):
            kind = "receipt"
        elif rel.startswith("boundary/"):
            kind = "boundary-reject" if (expected or {}).get("expect", {}).get("request") == "reject" \
                else "boundary-accept"
        else:
            kind = "other"
        case = Case(name=rel, kind=kind, request=request, raw_request=raw, expected=expected,
                    media=media, generative=generative, has_media=has_media)
        if kind == "seed-answers":
            rows_path = cdir / "rows.json"
            if rows_path.exists():
                case.rows_file = json.loads(rows_path.read_text())
        cases.append(case)
    # seed case-invalid: the 18 PR-invalid bodies, POSTed verbatim
    invalid_dir = root / "seed-pr33729" / "case-invalid"
    cases_json = invalid_dir / "cases.json"
    if cases_json.exists():
        cj = json.loads(cases_json.read_text())
        for b in cj.get("bodies", []):
            cases.append(Case(
                name=f"seed-pr33729/case-invalid#{b['id']}",
                kind="seed-invalid",
                request={}, raw_request={}, expected=cj,
                media=[], generative=False,
                body=b.get("body"),
            ))
    return cases, {"manifest": manifest, "file_count": file_count}


def subset_request(request: dict) -> dict | None:
    """the head-type-only subset of a request (S6 harness convention): generated types and
    non-date lists dropped; None when the full request is already head-only or nothing remains"""
    fields = request.get("fields") or {}
    if not any(not is_head_field(s) for s in fields.values() if isinstance(s, dict)):
        return None
    subset = {k: v for k, v in fields.items() if isinstance(v, dict) and is_head_field(v)}
    if not subset or len(subset) == len(fields):
        return None
    out = dict(request)
    out["fields"] = subset
    return out


# ---------------------------------------------------------------------------
# per-case policy — what paladin must do with each request today
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Policy:
    verdict: str        # PASS | FAIL | PENDING | REPORT
    detail: str
    compare_gt: bool    # compare answers against expected.json ground_truth
    compare_shape: bool # contract-shape gate (status, error/answer structure, usage)


def policy_for(case: Case, variant: str, status: int, body: dict) -> Policy:
    """variant: "full" | "subset" | "body" (seed-invalid raw body)"""
    if case.kind in ("seed-invalid", "boundary-reject"):
        if status != 400:
            return Policy("FAIL", f"expected 400, got {status}", True, True)
        err = (body or {}).get("error")
        if not isinstance(err, dict) or not isinstance(err.get("message"), str) \
                or not isinstance(err.get("type"), str):
            return Policy("FAIL", f"error body shape: {fmt(body)[:120]}", False, True)
        # the reference-contract message vs paladin's own wording (D1: paladin defines
        # its error strings): status + shape are the gate, the message is reported
        return Policy("PASS", f"400 + error shape; paladin: {err['message'][:90]}", False, True)

    if status != 200:
        msg = str(((body or {}).get("error") or {}).get("message", ""))
        # capacity findings: the live guards are the S8 admission ("too large to
        # process in one pass") and the typed-context gate ("must fit one complete
        # context"); the S8-era "exceeds the available context size" wording stays
        # matched for the ported-message contract. A boundary-legal schema above
        # the ship-flag context is a capacity finding, never a parity break.
        if status == 400 and ("exceeds the available context size" in msg
                              or "too large to process in one pass" in msg
                              or "must fit one complete context" in msg):
            return Policy("PENDING", f"capacity: prompt exceeds ship-flag context — {msg[:100]}",
                          False, True)
        return Policy("FAIL", f"unexpected status {status}: {fmt(body)[:160]}", False, True)

    # 200 responses
    if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
        return Policy("FAIL", "200 without an answers object", False, True)
    gt = (case.expected or {}).get("ground_truth")
    if case.kind in ("seed-parse", "seed-answers"):
        # placeholder state: PR-validated values are consumed by the replay channel, not here
        return Policy("PASS", "200 contract shape; values via seed replay", False, True)
    if gt is None:
        return Policy("PASS", "200 contract shape (no ground truth)", False, True)
    return Policy("PASS", "200 + ground-truth comparison", True, True)


# Golden-aware reject classification (S9 handoff rule 3): paladin's 400 vs the golden
# error truth — code substring + message equality. D1 still owns the gate (status +
# shape make it a pass); the golden match classifies the message outcome.
# server-extraction.cpp — historical note: the pre-boundary "images/documents are
# not supported" short-circuit and the later serving-gate wording are both dead
# (zero hits in tools/ + src/); generated types and media are routed and served.


def _chain_verbatim(msg: str):
    """(code, verbatim) out of a pydantic chain message: '... <verbatim> [type=<code>, input_value=...]'"""
    m = re.search(r"\n\s*(.+?) \[type=([A-Za-z0-9_]+),", msg)
    return (m.group(2), m.group(1).strip()) if m else (None, msg.strip())


def _msg_norm(s: str) -> str:
    """quote/whitespace normalization for message equality — D1: paladin owns its
    wording, so '"fields" must...' vs 'fields must...' is the same message"""
    return re.sub(r"\s+", " ", s.replace("'", "").replace('"', "")).strip()


def reject_parity(status: int, body: dict, golden: dict) -> tuple:
    """(verdict, detail) — paladin's result vs the golden reject/accept truth"""
    gstatus = golden.get("status")
    err = (body or {}).get("error") or {}
    pmsg = str(err.get("message", ""))
    if gstatus == "accept":
        if status == 200:
            return "PASS", "runtime accepts; paladin accepts"
        return "REPORT", (f"divergence vs runtime truth: golden=accept paladin=HTTP {status} "
                          f"({pmsg[:70]}) — runtime truth is the golden record (S9)")
    if status != 400:
        return "FAIL", f"golden rejects; paladin HTTP {status}"
    exp = golden.get("expected") or {}
    gcode = exp.get("error_code")
    gmsg = _msg_norm(str(exp.get("error_message", "")))
    chain = (golden.get("error") or {}).get("chain") or []
    if not isinstance(chain, list):
        chain = []
    verbatims = [_msg_norm(_chain_verbatim(c.get("message", ""))[1])
                 for c in chain if isinstance(c, dict)]
    pn = _msg_norm(pmsg)
    if gmsg and (gmsg in pn or pn in gmsg):
        return "PASS", f"message parity (code {gcode})"
    if any(v and (v in pn or pn in v) for v in verbatims):
        return "PASS", f"verbatim message parity (code {gcode})"
    if gcode and gcode in pmsg:
        return "PASS", f"code substring in paladin message ({gcode})"
    return "REPORT", (f"message divergence (both 400): paladin {pmsg[:70]!r} vs golden "
                      f"{str(exp.get('error_message', ''))[:70]!r} (code {gcode}) — D1 wording ownership")


# ---------------------------------------------------------------------------
# ground-truth comparison (fixture-determined values vs paladin answers)
# ---------------------------------------------------------------------------

def compare_ground_truth(case: Case, body: dict, tier_exact: bool,
                         variant_fields: set | None = None) -> list:
    """per-field rows: {field, type, expected, actual, delta_abs, delta_rel, status}

    variant_fields: the field-name set the variant actually POSTed (the subset
    variant POSTs the head-only subset). Ground-truth rows for fields outside
    that set are skipped — a subset response legitimately lacks them, and
    comparing them would manufacture "field missing from answers" FAILs."""
    rows = []
    gt = (case.expected or {}).get("ground_truth") or {}
    answers = body.get("answers") or {}
    fields = case.request.get("fields") or {}
    for fname, gtv in gt.items():
        if variant_fields is not None and fname not in variant_fields:
            continue
        spec = fields.get(fname) or {}
        ftype = spec.get("type") or (answers.get(fname) or {}).get("type") or "?"
        ans = answers.get(fname)
        if ans is None:
            rows.append({"field": fname, "type": ftype, "expected": gtv, "actual": None,
                         "status": "FAIL", "detail": "field missing from answers",
                         "missing": True})
            continue
        actual = ans.get("value") if isinstance(ans, dict) and "value" in ans else ans
        status, detail, da, dr = _compare_gt_value(ftype, gtv, actual, tier_exact)
        rows.append({"field": fname, "type": ftype, "expected": gtv, "actual": actual,
                     "status": status, "detail": detail,
                     "delta_abs": da, "delta_rel": dr})
    return rows


def _compare_gt_value(ftype: str, expected, actual, tier_exact: bool):
    """returns (status, detail, delta_abs, delta_rel)"""
    if expected is None or actual is None:
        if expected == actual:
            return ("PASS", "both null", None, None)
        return ("FAIL", f"null mismatch expected={fmt(expected)} actual={fmt(actual)}", None, None)
    if isinstance(expected, bool) or isinstance(actual, bool):
        return ("PASS" if expected == actual else "FAIL",
                "" if expected == actual else f"expected={fmt(expected)} actual={fmt(actual)}",
                None, None)
    if isinstance(expected, str) or isinstance(actual, str):
        ok = expected == actual
        if ok:
            return ("PASS", "", None, None)
        if tier_exact:
            return ("FAIL", f"expected={fmt(expected)} actual={fmt(actual)}", None, None)
        return ("FAIL", f"string mismatch expected={fmt(expected)} actual={fmt(actual)}", None, None)
    if isinstance(expected, list) or isinstance(actual, list):
        if not (isinstance(expected, list) and isinstance(actual, list)):
            return ("FAIL", f"list mismatch expected={fmt(expected)} actual={fmt(actual)}", None, None)
        if len(expected) != len(actual):
            return ("FAIL", f"list length expected={len(expected)} actual={len(actual)}", None, None)
        if expected == actual:
            return ("PASS", "", 0.0, 0.0)
        # element-wise: numbers take the type's band (forecast/estimate the wider one),
        # everything else exact — a date list must match exactly
        tol = TOL_GT_EST if ftype in ("estimate", "forecast") else TOL_GT_NUM
        if tier_exact:
            tol = TOL_F32_EPS
        worst_r, worst_a = 0.0, 0.0
        for i, (e, a) in enumerate(zip(expected, actual)):
            if isinstance(e, (int, float)) and not isinstance(e, bool) \
                    and isinstance(a, (int, float)) and not isinstance(a, bool):
                r = rel_err(float(e), float(a))
                if r > worst_r:
                    worst_r, worst_a = r, float(a) - float(e)
            elif e != a:
                return ("FAIL", f"list item {i} mismatch expected={fmt(e)} actual={fmt(a)}", None, None)
        if tier_exact:
            return ("FAIL" if worst_r > tol else "PASS",
                    "" if worst_r <= tol else f"value-exact tier: rel {py_float(worst_r)} > {tol}",
                    worst_a, worst_r)
        if worst_r <= tol:
            return ("PASS", f"drift {py_float(worst_r)} within {tol}", worst_a, worst_r)
        # D8 functional tier: numeric divergence is advisory — reported, never gated
        return ("DRIFT", f"advisory (functional tier): rel {py_float(worst_r)} beyond band {tol}"
                f" — delta reported, not gated (D8)", worst_a, worst_r)
    if isinstance(expected, dict) or isinstance(actual, dict):
        if not (isinstance(expected, dict) and isinstance(actual, dict)):
            return ("FAIL", f"object mismatch expected={fmt(expected)} actual={fmt(actual)}", None, None)
        if set(expected.keys()) != set(actual.keys()):
            return ("FAIL", f"object keys expected={fmt(sorted(expected))} actual={fmt(sorted(actual))}",
                    None, None)
        # per-field recursion: strings exact, numerics the type's band (the
        # children compare under the parent's ftype), nested objects recurse,
        # a child FAIL propagates with its detail. Without this branch object
        # fields fell through to "type mismatch" even when byte-identical -
        # the assets false-FAIL of 2026-12-22.
        worst_r = 0.0
        worst_a = None
        drifted = []
        for k in expected:
            st, dt, da, dr = _compare_gt_value(ftype, expected[k], actual[k], tier_exact)
            if st == "FAIL":
                return ("FAIL", f"object field {k}: {dt}", None, None)
            if dr is not None:
                if dr > worst_r:
                    worst_r, worst_a = dr, da
                if st == "DRIFT":
                    drifted.append(f"{k}: {dt}")
        if drifted:
            return ("DRIFT", "advisory (functional tier): " + "; ".join(drifted)
                    + " — delta reported, not gated (D8)", worst_a, worst_r)
        if worst_r:
            return ("PASS", f"drift {py_float(worst_r)} within band", worst_a, worst_r)
        return ("PASS", "", None, None)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if expected == actual:
            return ("PASS", "", 0.0, 0.0)
        r = rel_err(float(expected), float(actual))
        a = float(actual) - float(expected)
        tol = TOL_GT_EST if ftype in ("estimate", "forecast") else TOL_GT_NUM
        if tier_exact:
            return ("FAIL" if r > TOL_F32_EPS else "PASS",
                    "" if r <= TOL_F32_EPS else f"value-exact tier: rel {py_float(r)} > {TOL_F32_EPS}",
                    a, r)
        if r <= tol:
            return ("PASS", f"drift {py_float(r)} within {tol}", a, r)
        # D8 functional tier: numeric divergence is advisory — reported, never gated
        return ("DRIFT", f"advisory (functional tier): rel {py_float(r)} beyond band {tol}"
                f" — delta reported, not gated (D8)", a, r)
    return ("FAIL", f"type mismatch expected={fmt(expected)} actual={fmt(actual)}", None, None)


# ---------------------------------------------------------------------------
# model-error-agreement rule: model-error-agreement reclassification (GT channel)
# ---------------------------------------------------------------------------

def _golden_response(gd: dict):
    """the oracle response body out of a golden record (schema-tolerant, S9):
    the first recognized response key, else the golden itself when it IS a
    response body. Shared by load_goldens and the reclassification index."""
    for key in ("response", "expected_response", "oracle_response", "expected", "golden"):
        if isinstance(gd.get(key), dict) and ("answers" in gd[key] or "usage" in gd[key]):
            return gd[key]
    if isinstance(gd.get("answers"), dict):
        return gd  # the golden IS the response body
    return None


def _golden_answers(gd: dict) -> dict:
    """field -> oracle answer value out of a golden record ({} when absent);
    mirrors load_goldens' value extraction ({"value": ...} unwrap)"""
    response = _golden_response(gd)
    if not response:
        return {}
    out = {}
    for fname, oans in (response.get("answers") or {}).items():
        out[fname] = oans.get("value") if isinstance(oans, dict) and "value" in oans else oans
    return out


def reclassify_gt_rows(rows: list, case_name: str, oracle_answers: dict,
                       tier_exact: bool) -> None:
    """model-error-agreement rule (project criterion: the trimmed-down binary
    "must functionally perform the same as the clairic python code shipped in
    the HF repo"): a fixture ground-truth mismatch where paladin == oracle is
    model-level error agreement, not paladin divergence — reclassified from
    hard FAIL to the advisory REVIEW class, with provenance (fixture case,
    expected value, oracle value, paladin value) for the report. A GT mismatch
    where paladin != oracle stays hard FAIL (the criterion's teeth: real
    functional divergence). No oracle evidence for the case/field (golden
    absent) -> agreement unproven -> stays FAIL. A missing-from-answers field
    is a shape divergence, never value agreement — stays FAIL.
    Mutates rows in place; only FAIL rows are touched."""
    for row in rows:
        if row.get("status") != "FAIL" or row.get("missing"):
            continue
        field = row["field"]
        if field not in oracle_answers:
            continue
        oracle_value = oracle_answers[field]
        paladin_value = row.get("actual")
        st, _, _, _ = _compare_gt_value(row.get("type") or "?", oracle_value,
                                        paladin_value, tier_exact)
        if st != "PASS":
            continue  # paladin != oracle within the harness's own comparison: FAIL
        row["status"] = "REVIEW"
        row["review"] = {"class": "model-error-agreement", "ruling": "model-error-agreement rule",
                         "case": case_name, "field": field,
                         "expected": row.get("expected"), "oracle": oracle_value,
                         "paladin": paladin_value}
        row["detail"] = (f"advisory/review (model-error-agreement rule model-error-agreement): "
                         f"fixture={fmt(row.get('expected'))} oracle={fmt(oracle_value)} "
                         f"paladin={fmt(paladin_value)} — paladin matches the reference "
                         f"runtime; the human fixture expectation diverges from both")


# ---------------------------------------------------------------------------
# usage.passes shape assertion
# ---------------------------------------------------------------------------

USAGE_KEYS = {"state_tokens", "image_tokens", "schema_tokens", "input_tokens",
              "output_tokens", "passes"}


def check_usage(body: dict) -> list:
    """shape gate on every 200 response; returns failure strings (empty = pass)"""
    fails = []
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return ["usage missing or not an object"]
    missing = USAGE_KEYS - set(usage)
    if missing:
        fails.append(f"usage keys missing: {sorted(missing)}")
    for k in USAGE_KEYS & set(usage):
        v = usage[k]
        if isinstance(v, bool) or not isinstance(v, int):
            fails.append(f"usage.{k} not an int: {fmt(v)}")
        elif k != "passes" and v < 0:
            fails.append(f"usage.{k} negative: {v}")
    if isinstance(usage.get("passes"), int) and usage["passes"] < 1:
        fails.append(f"usage.passes must be >= 1, got {usage['passes']}")
    st, it = usage.get("state_tokens"), usage.get("input_tokens")
    if isinstance(st, int) and isinstance(it, int) and it < st:
        fails.append(f"usage.input_tokens {it} < state_tokens {st}")
    if "truncated" not in body or not isinstance(body.get("truncated"), bool):
        fails.append("truncated missing or not a bool")
    return fails


# ---------------------------------------------------------------------------
# seed replay channel — the ported PR unit test consumes the PR-validated values
# ---------------------------------------------------------------------------

def run_seed_replay(test_bin: Path, quiet: bool) -> dict:
    test_bin = test_bin.resolve()
    if not test_bin.exists():
        return {"status": "PENDING", "detail": f"test binary absent: {test_bin}"}
    env = dict(os.environ)
    # pre-8dfdbb5 binaries need the env set externally; later ones set/restore it themselves
    env["PALADIN_EXTRACT_CPU_READOUT"] = "1"
    env["LLAMA_TEST_VERBOSE"] = "1"
    try:
        proc = subprocess.run([str(test_bin)], env=env, cwd=str(test_bin.parent),
                              capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "detail": "test binary timed out"}
    out = proc.stdout + proc.stderr
    results = []
    for m in re.finditer(r"^\s*([\w.]+)\s*(?:\((.*)\))?\s+\[(PASS|FAIL|SKIP)\]\s*$", out, re.M):
        results.append({"test": m.group(1), "detail": (m.group(2) or "").strip(),
                        "status": m.group(3)})
    summary = {}
    for key in ("tests", "assertions", "failures", "exceptions", "skipped"):
        m = re.search(rf"^{key}\s*:\s*(\d+)\s*$", out, re.M)
        if m:
            summary[key] = int(m.group(1))
    assertion_failures = len(re.findall(r"ASSERT(?:ION| EQUAL) FAILED", out))
    ok = proc.returncode == 0 and summary.get("failures") == 0 and assertion_failures == 0 \
        and bool(results) and all(r["status"] == "PASS" for r in results)
    log(f"seed replay: {'PASS' if ok else 'FAIL'} ({summary.get('assertions', '?')} assertions, "
        f"{summary.get('failures', '?')} failures, rc={proc.returncode})", quiet)
    return {"status": "PASS" if ok else "FAIL", "tests": results, "summary": summary,
            "assertion_failures": assertion_failures, "returncode": proc.returncode,
            "detail": "" if ok else out[-2000:]}


def derive_rows(request: dict) -> list:
    """[(query_name, row)] — the list field itself keeps row -1, every other query takes
    the next row in query order (server-extraction.cpp: a row to every query whose spec
    type is not 'list', in query order)"""
    fields = request.get("fields") or {}
    rows = []
    n = 0
    for q in derive_queries(fields):
        spec = fields.get(q)
        if spec is not None and spec.get("type") == "list":
            rows.append((q, -1))
        else:
            rows.append((q, n))
            n += 1
    return rows


def row_bearing_queries(request: dict) -> list:
    """queries that own a head row, in order — the rows.json convention"""
    return [q for q, r in derive_rows(request) if r >= 0]


def check_rows_consistency(cases: list, root: Path) -> list:
    """offline consistency of the replay inputs: the derived query/row order of the seed
    requests == what case-parse/expected.json and case-answers/rows.json record"""
    fails = []
    by_name = {c.name: c for c in cases}
    parse = by_name.get("seed-pr33729/case-parse")
    if parse is not None and parse.expected:
        derived = dict(derive_rows(parse.request))
        for q in parse.expected.get("queries", []):
            if derived.get(q["name"]) != q["row"]:
                fails.append(f"case-parse row of {q['name']}: expected {q['row']}, "
                             f"derived {derived.get(q['name'])}")
    answers = by_name.get("seed-pr33729/case-answers")
    if answers is not None and answers.rows_file:
        derived_rows = row_bearing_queries(answers.request)
        want = [r["query"] for r in answers.rows_file.get("rows_in_query_order", [])]
        if derived_rows != want:
            fails.append(f"case-answers row order {derived_rows} != rows.json {want}")
    return fails


# ---------------------------------------------------------------------------
# HTTP runner
# ---------------------------------------------------------------------------

def http_json(port: int, path: str, body=None, timeout: int = 120):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {"error": "unparsable"}


def gpu_free_mib() -> int:
    """Free VRAM (MiB) on the target discrete GPU. NVIDIA: nvidia-smi. AMD: sysfs
    mem_info_vram_total - mem_info_vram_used (amdgpu exposes no mem_info_vram_free)."""
    if detect_vendor() == "amd":
        try:
            best = None
            for card in sorted(Path("/sys/class/drm").glob("card*/device")):
                try:
                    if (card / "vendor").read_text(errors="replace").strip() != "0x1002":
                        continue
                    total = int((card / "mem_info_vram_total").read_text().strip())
                    used = int((card / "mem_info_vram_used").read_text().strip())
                except Exception:
                    continue
                free = (total - used) // (1024 * 1024)
                best = free if best is None else max(best, free)
            return best if best is not None else -1
        except Exception:
            return -1
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return min(int(x) for x in out.split())
    except Exception:
        return -1


def wait_gpu(quiet: bool = False) -> bool:
    for i in range(3):
        free = gpu_free_mib()
        if free >= GPU_FREE_MIB_NEEDED:
            return True
        log(f"gpu free {free} MiB < {GPU_FREE_MIB_NEEDED}, retry {i + 1}/3", quiet)
        time.sleep(15)
    return False


@dataclasses.dataclass
class ServerRun:
    proc: subprocess.Popen
    logf: object
    port: int
    tag: str

    def stop(self):
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            self.proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                self.proc.wait(timeout=10)
            except Exception:
                pass
        self.logf.close()
        time.sleep(2)


def start_server(binary: Path, gguf: Path, port: int, device: str | None,
                 cpu_readout: bool, outdir: Path, tag: str, quiet: bool,
                 env_extra: dict | None = None,
                 forbid_device_re: str | None = None,
                 mmproj: Path | None = None) -> ServerRun:
    if not wait_gpu(quiet):
        raise RuntimeError("GPU free-VRAM guard failed")
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    if cpu_readout:
        env["PALADIN_EXTRACT_CPU_READOUT"] = "1"
    cmd = [str(binary), "-m", str(gguf), "--port", str(port)] + SERVER_FLAGS
    if mmproj is not None:
        cmd += ["--mmproj", str(mmproj)]
    if device:
        cmd += ["--device", device]
    logf = (outdir / f"server-{tag}.log").open("wb")

    def spawn(c):
        return subprocess.Popen(c, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True)

    p = spawn(cmd)
    t0 = time.time()
    up = False
    while time.time() - t0 < 300:
        if p.poll() is not None:
            if device:
                log(f"{tag}: --device {device} failed (rc={p.returncode}), retrying device-auto", quiet)
                logf.close()
                logf = (outdir / f"server-{tag}.log").open("ab")
                p = spawn(cmd[:cmd.index("--device")] + cmd[cmd.index("--device") + 2:])
                t0 = time.time()
                device = None
                continue
            raise RuntimeError(f"server died rc={p.returncode}, see {logf.name}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    up = True
                    break
        except Exception:
            time.sleep(2)
    if not up:
        raise RuntimeError(f"server never became ready ({tag})")

    if forbid_device_re:
        txt = Path(logf.name).read_text(errors="replace")
        m = re.search(forbid_device_re, txt, re.IGNORECASE)
        if m:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
            raise RuntimeError(f"BLOCKER ({tag}): serve log shows a forbidden device "
                               f"({m.group(0)!r}) — the AMD iGPU is banned, device-pin rule")
    log(f"{tag}: up in {time.time() - t0:.0f}s (device={'auto' if device is None else device}, "
        f"cpu_readout={cpu_readout})", quiet)
    return ServerRun(proc=p, logf=logf, port=port, tag=tag)


def run_http_suite(binary: Path, gguf: Path, port: int, device: str | None,
                   cpu_readout: bool, cases: list, outdir: Path, tag: str,
                   quiet: bool, env_extra: dict | None = None,
                   forbid_device_re: str | None = None,
                   mmproj: Path | None = None) -> dict:
    """POST every case (full + subset variants) to a freshly started server"""
    results = {}
    srv = start_server(binary, gguf, port, device, cpu_readout, outdir, tag, quiet,
                       env_extra, forbid_device_re, mmproj)
    try:
        for case in cases:
            variants = {}
            if case.kind == "seed-invalid":
                status, body = http_json(port, "/v1/extraction", json.loads(case.body))
                variants["body"] = {"status": status, "body": body}
            else:
                to = 900 if case.has_media else 120
                status, body = http_json(port, "/v1/extraction", case.request, timeout=to)
                variants["full"] = {"status": status, "body": body}
                sub = subset_request(case.request)
                if sub is not None:
                    status2, body2 = http_json(port, "/v1/extraction", sub, timeout=to)
                    variants["subset"] = {"status": status2, "body": body2}
            results[case.name] = variants
            st = "/".join(f"{v}:{r['status']}" for v, r in variants.items())
            log(f"{tag}: {case.name} -> {st}", quiet)
    finally:
        srv.stop()
    return results


# ---------------------------------------------------------------------------
# comparison channels
# ---------------------------------------------------------------------------

def compare_decode_parity(ship: dict, cpu: dict, cases: list, quiet: bool) -> dict:
    """intra-backend: ship decode vs CPU-readout decode on the same artifact"""
    out = {}
    by_name = {c.name: c for c in cases}
    for case in cases:
        if case.name not in ship:
            continue
        for variant, sr in ship[case.name].items():
            cr = cpu.get(case.name, {}).get(variant)
            if cr is None:
                continue
            entry = {"ship_status": sr["status"], "cpu_status": cr["status"]}
            if sr["status"] != cr["status"]:
                entry["parity"] = "FAIL"
                entry["detail"] = f"status {sr['status']} vs {cr['status']}"
            elif sr["status"] != 200:
                entry["parity"] = "PASS"
                entry["detail"] = "non-200: no answers to compare"
            else:
                est = estimate_fields_of(case.request)
                fa = flatten(sr["body"])
                fb = flatten(cr["body"])
                extra = null_value_guesses(fa) | null_value_guesses(fb)
                cmp = compare_leaves(fa, fb, TOL_F32_EPS, TOL_F32_EPS, est, extra)
                entry["parity"] = "PASS" if not cmp["mismatches"] else "FAIL"
                entry["max_rel"] = cmp["max_rel"]
                entry["mismatches"] = _fmt_diffs(cmp["mismatches"])
                if cmp["mismatches"]:
                    entry["context"] = field_context(fa, fb, cmp["mismatches"])
                entry["tolerated"] = _fmt_diffs(cmp["reports"])
            out[f"{case.name}/{variant}"] = entry
            if entry["parity"] != "PASS" and not quiet:
                log(f"decode parity FAIL {case.name}/{variant}: {entry.get('detail', entry.get('mismatches'))}", quiet)
    return out


def compare_cross_backend(cuda: dict, vulkan: dict, cases: list, quiet: bool) -> dict:
    out = {}
    by_name = {c.name: c for c in cases}
    for case in cases:
        if case.name not in cuda or case.name not in vulkan:
            continue
        for variant, sr in cuda[case.name].items():
            vr = vulkan[case.name].get(variant)
            if vr is None:
                continue
            entry = {"cuda_status": sr["status"], "vulkan_status": vr["status"]}
            if sr["status"] != vr["status"]:
                entry["parity"] = "FAIL"
                entry["detail"] = f"status {sr['status']} vs {vr['status']}"
            elif sr["status"] != 200:
                entry["parity"] = "PASS"
                entry["detail"] = "non-200: no answers to compare"
            else:
                est = estimate_fields_of(case.request)
                fa = flatten(sr["body"])
                fb = flatten(vr["body"])
                extra = null_value_guesses(fa) | null_value_guesses(fb)
                cmp = compare_leaves(fa, fb, TOL_F32_EPS, TOL_POINT_SANITY, est, extra,
                                     decision_gate=True)
                entry["parity"] = "PASS" if not cmp["mismatches"] else "FAIL"
                entry["max_rel"] = cmp["max_rel"]
                entry["mismatches"] = _fmt_diffs(cmp["mismatches"])
                if cmp["mismatches"]:
                    entry["context"] = field_context(fa, fb, cmp["mismatches"])
                entry["tolerated"] = _fmt_diffs(cmp["reports"])
            out[f"{case.name}/{variant}"] = entry
            if entry["parity"] != "PASS" and not quiet:
                log(f"cross-backend FAIL {case.name}/{variant}: {entry.get('detail', entry.get('mismatches'))}", quiet)
    return out


def _fmt_diffs(diffs) -> list:
    out = []
    for k, a, b, r, why in diffs[:60]:
        d = {"key": k, "a": fmt(a), "b": fmt(b), "rel": None if r is None else py_float(r)}
        if why:
            d["reason"] = why
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# goldens consumer (S9) — schema-tolerant
# ---------------------------------------------------------------------------

def quant_tier(gguf_path: Path) -> str:
    name = gguf_path.name.upper()
    for q in VALUE_EXACT_QUANTS:
        if q in name:
            return "value-exact"
    return "functional"


def load_goldens(goldens: Path, cases: list, ship: dict, gguf: Path, quiet: bool) -> dict:
    if not goldens.is_dir():
        return {"status": "harness-ready", "detail": f"{goldens} absent — S9 goldens pending"}
    files = sorted(goldens.glob("*.json"))
    if not files:
        return {"status": "harness-ready", "detail": f"{goldens} empty — S9 goldens pending"}
    by_name = {c.name: c for c in cases}
    raw_by_name = {c.name: c.raw_request for c in cases}
    exp_by_name = {c.name: c.request for c in cases}
    fields_of = {c.name: (c.request.get("fields") or {}) for c in cases}
    tier = quant_tier(gguf)
    results, unrecognized = [], []
    metadata_skipped = 0
    for gf in files:
        try:
            g = json.loads(gf.read_text())
        except Exception as e:
            unrecognized.append({"file": gf.name, "detail": f"unparsable: {e}"})
            continue
        if not isinstance(g, dict):
            unrecognized.append({"file": gf.name, "detail": "top level is not an object"})
            continue
        name = g.get("fixture") or g.get("id") or g.get("case") or gf.stem
        if isinstance(g.get("bodies"), list):
            # body-level bonus golden (seed-pr33729/case-invalid): consumed by the
            # per-case policy path (reject_parity), not by value comparison
            results.append({"file": gf.name, "fixture": name, "status": "REPORT",
                            "detail": f"body-level golden ({len(g['bodies'])} bodies) — compared in per-case policy"})
            continue
        if "fixture" not in g:
            metadata_skipped += 1  # summary.json / provenance.json — corpus metadata
            continue
        response = _golden_response(g)  # schema-tolerant; shared with the D-06 oracle index
        if response is None:
            unrecognized.append({"file": gf.name, "keys": sorted(g.keys())[:12],
                                 "detail": "response not recognized — schema review"})
            continue
        provenance = g.get("provenance") or g.get("prov")
        # match against a paladin run result
        target = ship.get(name)
        match_how = "name"
        if target is None:
            h_exp = hashlib.sha256(json.dumps(exp_by_name.get(name), sort_keys=True).encode()).hexdigest()
            h_raw = hashlib.sha256(json.dumps(raw_by_name.get(name), sort_keys=True).encode()).hexdigest()
            gh = hashlib.sha256(json.dumps(g.get("request"), sort_keys=True).encode()).hexdigest() \
                if g.get("request") is not None else None
            if gh in (h_exp, h_raw):
                match_how = "request-hash"
            else:
                unrecognized.append({"file": gf.name, "detail": f"no paladin result for '{name}'"})
                continue
        variant_results = target if isinstance(target, dict) else {}
        entry = {"file": gf.name, "fixture": name, "match": match_how,
                 "provenance": provenance, "fields": [], "usage": None}
        oracle_answers = response.get("answers") or {}
        pal_answers = None
        for v in ("full", "subset", "body"):
            r = variant_results.get(v)
            if isinstance(r, dict) and r.get("status") == 200:
                pal_answers = (r.get("body") or {}).get("answers") or {}
                entry["variant"] = v
                break
        if pal_answers is None:
            entry["status"] = "PENDING"
            entry["detail"] = ("no 200 paladin result to compare — capacity boundary "
                               "(ship-flag context) or runtime error; see per-case policy")
            results.append(entry)
            continue
        for fname, oans in oracle_answers.items():
            pans = pal_answers.get(fname)
            if pans is None:
                entry["fields"].append({"field": fname, "status": "FAIL",
                                        "detail": "missing from paladin answers"})
                continue
            ov = oans.get("value") if isinstance(oans, dict) and "value" in oans else oans
            pv = pans.get("value") if isinstance(pans, dict) and "value" in pans else pans
            ftype = (oans.get("type") if isinstance(oans, dict) else None) or \
                    (pans.get("type") if isinstance(pans, dict) else None) or "?"
            st, detail, da, dr = _compare_gt_value(ftype, ov, pv, tier == "value-exact")
            entry["fields"].append({"field": fname, "type": ftype, "expected": ov,
                                    "actual": pv, "status": st, "detail": detail,
                                    "delta_abs": da, "delta_rel": dr})
        entry["usage"] = {"oracle": response.get("usage"), "shape_ok": not check_usage(response)}
        fails = [f for f in entry["fields"] if f["status"] == "FAIL"]
        drifts = [f for f in entry["fields"] if f["status"] == "DRIFT"]
        shape_bad = not entry["usage"]["shape_ok"]
        entry["status"] = "FAIL" if fails or shape_bad else ("DRIFT" if drifts else "PASS")
        if entry["status"] != "PASS":
            bits = []
            if fails:
                bits.append(f"{len(fails)} FAIL: " + "; ".join(
                    f"{f['field']} ({str(f.get('detail'))[:60]})" for f in fails[:3]))
            if drifts:
                bits.append(f"{len(drifts)} DRIFT advisory (numeric deltas reported, not "
                            f"gated — D8): " + "; ".join(
                                f"{f['field']} ({str(f.get('detail'))[:60]})" for f in drifts[:3]))
            if shape_bad:
                bits.append("golden usage shape invalid")
            entry["detail"] = " | ".join(bits)
        results.append(entry)
    log(f"goldens: {len(results)} consumed, {len(unrecognized)} unrecognized, "
        f"{metadata_skipped} metadata skipped", quiet)
    return {"status": "consumed" if results or not unrecognized else "harness-ready",
            "tier": tier, "goldens": results, "unrecognized": unrecognized,
            "metadata_skipped": metadata_skipped}


# ---------------------------------------------------------------------------
# self-test (offline)
# ---------------------------------------------------------------------------

def self_test(root: Path, quiet: bool) -> bool:
    fails = []

    def check(name, cond, detail=""):
        if not cond:
            fails.append(f"{name}: {detail}")

    # 1. py_float == Python repr for edge + random doubles
    edges = [0.0, -0.0, 1.0, -1.0, 0.1, 123.0, 1080.455, -0.25, 29.6, 1e16, 9.999999e15,
             1e-4, 1e-5, 5e-324, 1.7976931348623157e308, 2.2250738585072014e-308,
             1e15, 999999.999999, 0.000123, 3.0e-11, 123456789012345.0]
    rng = random.Random(20261215)
    for _ in range(3000):
        edges.append(rng.uniform(-1e6, 1e6) * 10 ** rng.randint(-12, 12))
        edges.append(float(rng.randint(-10 ** 9, 10 ** 9)) / rng.randint(1, 10 ** 6))
    for v in edges:
        try:
            got = py_float(v)
        except Exception as e:
            check("py_float", False, f"{v!r} raised {e}")
            continue
        check("py_float", got == repr(v), f"{v!r}: {got} != {repr(v)}")
    check("py_float -0.0", py_float(-0.0) == "-0.0")
    check("py_float int-ish", py_float(30.0) == "30.0")

    # 2. $file expansion
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "payloads").mkdir()
        (tdp / "payloads" / "x.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
        collected = []
        out = expand_payloads({"images": [{"content_type": "image/png", "$file": "payloads/x.png"}],
                               "fields": {"a": {"type": "date"}}}, tdp, collected)
        check("expand base64", out["images"][0]["base64"] == base64.b64encode(
            (tdp / "payloads" / "x.png").read_bytes()).decode())
        check("expand content_type", out["images"][0]["content_type"] == "image/png")
        check("expand collected", collected and collected[0]["bytes"] == 108)
        check("expand keeps siblings", "$file" not in out["images"][0])

    # 2b. boundary $file refs resolve per the generators' rule (boundary-relative):
    # one accept + one reject payload, byte sizes pinned by the corpus
    try:
        p_acc = _resolve_payload("payloads/pad-4mib.png", (root / "boundary",))
        p_rej = _resolve_payload("payloads/pdf-over-4mib.pdf", (root / "boundary",))
        check("$file accept resolves", p_acc.stat().st_size == 4194304, str(p_acc))
        check("$file reject resolves", p_rej.stat().st_size == 4500613, str(p_rej))
    except FileNotFoundError as e:
        check("$file boundary refs", False, str(e))

    # 3. query derivation vs the seed fixtures' own expectations
    cases, info = load_cases(root)
    by_name = {c.name: c for c in cases}
    parse = by_name.get("seed-pr33729/case-parse")
    check("fixture count", info["file_count"] >= 149, f"only {info['file_count']} files")
    check("case count", len(cases) >= 62, f"only {len(cases)} cases")
    if parse:
        derived_rows = dict(derive_rows(parse.request))
        want = {q["name"]: q["row"] for q in parse.expected["queries"]}
        check("case-parse rows derivation", derived_rows == want,
              f"{derived_rows} != {want}")
    answers = by_name.get("seed-pr33729/case-answers")
    if answers and answers.rows_file:
        want = [r["query"] for r in answers.rows_file["rows_in_query_order"]]
        got = row_bearing_queries(answers.request)
        check("case-answers row order", got == want, f"{got} != {want}")
    check("rows consistency", not check_rows_consistency(cases, root),
          str(check_rows_consistency(cases, root)))

    # 4. subset rule
    all13 = by_name.get("fields/all-types-13")
    if all13:
        sub = subset_request(all13.request)
        check("subset exists", sub is not None)
        if sub:
            check("subset fields", set(sub["fields"]) == {"week_end", "inspection", "shift_start",
                                                          "downtime", "passed_lines", "scrap",
                                                          "output_forecast", "margin"},
                  str(sorted(sub["fields"])))
    head_only = by_name.get("seed-pr33729/case-answers")
    if head_only:
        check("subset None for head-only", subset_request(head_only.request) is None)

    # 5. comparator: exact, f32 eps boundary, beyond, strings, legacy est band, conf report-only
    fa = {"answers": {"total": {"value": 1080.46}, "users": {"value": 100.5, "confidence": 0.9}}}
    fb = {"answers": {"total": {"value": 1080.46}, "users": {"value": 100.5, "confidence": 0.9}}}
    est = {"users"}
    cmp = compare_leaves(flatten(fa), flatten(fb), TOL_F32_EPS, TOL_F32_EPS, est)
    check("cmp exact", not cmp["mismatches"])
    fb2 = json.loads(json.dumps(fb)); fb2["answers"]["total"]["value"] = 1080.46 * (1 + 1e-8)
    cmp = compare_leaves(flatten(fa), flatten(fb2), TOL_F32_EPS, TOL_F32_EPS, est)
    check("cmp f32-eps pass", not cmp["mismatches"] and len(cmp["reports"]) == 1)
    fb3 = json.loads(json.dumps(fb)); fb3["answers"]["total"]["value"] = 1080.46 * (1 + 1e-5)
    cmp = compare_leaves(flatten(fa), flatten(fb3), TOL_F32_EPS, TOL_F32_EPS, est)
    check("cmp beyond-eps fail", len(cmp["mismatches"]) == 1)
    fb4 = json.loads(json.dumps(fb)); fb4["answers"]["users"]["confidence"] = 0.3
    cmp = compare_leaves(flatten(fa), flatten(fb4), TOL_F32_EPS, 0.0025, est)
    check("cmp confidence report-only", not cmp["mismatches"] and len(cmp["reports"]) == 1)
    fb5 = json.loads(json.dumps(fb)); fb5["answers"]["users"]["value"] = 100.5 * (1 + 0.002)
    cmp = compare_leaves(flatten(fa), flatten(fb5), TOL_F32_EPS, 0.0025, est)
    check("cmp legacy est band within passes", not cmp["mismatches"])
    fb6 = json.loads(json.dumps(fb)); fb6["answers"]["users"]["value"] = 100.5 * (1 + 0.003)
    cmp = compare_leaves(flatten(fa), flatten(fb6), TOL_F32_EPS, 0.0025, est)
    check("cmp legacy est band beyond fails", len(cmp["mismatches"]) == 1)
    fb7 = json.loads(json.dumps(fb)); fb7["answers"]["total"]["value"] = 1080.46
    fb7["answers"]["start"] = {"value": "2028-02-29T15:30:00"}
    fa8 = json.loads(json.dumps(fa)); fa8["answers"]["start"] = {"value": "2028-02-29T15:30:01"}
    cmp = compare_leaves(flatten(fa8), flatten(fb7), TOL_F32_EPS, 0.0025, est)
    check("cmp string exact", len(cmp["mismatches"]) == 1)

    # 5a2. inter-backend gate inter-backend gate: decision-exact + sanity band + shape tolerance
    faD = {"answers": {"sales": {"value": 2.0, "median": 1.95, "p10": 0.02},
                       "dec": {"value": 9.99}}}
    fbD = {"answers": {"sales": {"value": 2.04, "median": 2.0, "p10": 0.0205},
                       "dec": {"value": 10.01}}}
    estD = {"sales", "dec"}
    cmp = compare_leaves(flatten(faD), flatten(fbD), TOL_F32_EPS, TOL_POINT_SANITY, estD,
                         decision_gate=True)
    check("d05 sanity-band within passes",
          not any(m[0] == "answers.sales.value" for m in cmp["mismatches"]), str(cmp["mismatches"]))
    check("d05 shape within reported",
          any(r[0] == "answers.sales.median" for r in cmp["reports"])
          and not any(m[0] == "answers.sales.median" for m in cmp["mismatches"]))
    # exponent-class flip at 0.2% rel: the sanity band alone would pass; decision-exact fails
    check("d05 exponent flip fails",
          any(m[0] == "answers.dec.value" and (m[4] or "").startswith("decision-class")
              for m in cmp["mismatches"]), str(cmp["mismatches"]))
    fbE = json.loads(json.dumps(fbD)); fbE["answers"]["sales"]["value"] = 2.0 * 1.06
    fbE["answers"]["sales"]["median"] = 1.0
    cmp = compare_leaves(flatten(faD), flatten(fbE), TOL_F32_EPS, TOL_POINT_SANITY, estD,
                         decision_gate=True)
    check("d05 beyond sanity fails",
          any(m[0] == "answers.sales.value" for m in cmp["mismatches"]))
    check("d05 shape beyond fails",
          any(m[0] == "answers.sales.median" for m in cmp["mismatches"]))
    fbF = json.loads(json.dumps(fbD)); fbF["answers"]["sales"]["value"] = -2.04
    cmp = compare_leaves(flatten(faD), flatten(fbF), TOL_F32_EPS, TOL_POINT_SANITY, estD,
                         decision_gate=True)
    check("d05 sign flip fails",
          any(m[0] == "answers.sales.value" and (m[4] or "").startswith("decision-class")
              for m in cmp["mismatches"]))

    # 5b. distributional stats + null-guess report-only (legacy mode); est value gated
    fa2 = {"answers": {"sales": {"value": 2.0, "median": 1.95, "p10": 0.02},
                       "none": {"value": None, "guess": "15:10:00"}}}
    fb2 = {"answers": {"sales": {"value": 2.0, "median": 2.0, "p10": 0.0205},
                       "none": {"value": None, "guess": "15:00:00"}}}
    est2 = {"sales", "none"}
    extra2 = null_value_guesses(flatten(fa2)) | null_value_guesses(flatten(fb2))
    cmp = compare_leaves(flatten(fa2), flatten(fb2), TOL_F32_EPS, 0.0025, est2, extra2)
    check("cmp est stats report-only", not cmp["mismatches"] and len(cmp["reports"]) >= 2,
          str(cmp["mismatches"]))
    fb3 = json.loads(json.dumps(fb2))
    fb3["answers"]["sales"]["value"] = 2.0 * 1.005
    cmp = compare_leaves(flatten(fa2), flatten(fb3), TOL_F32_EPS, 0.0025, est2, extra2)
    check("cmp legacy est value beyond band fails",
          any(m[0] == "answers.sales.value" for m in cmp["mismatches"]))
    # 5c. reject policy: 400 + error shape passes (message reported, not compared)
    rc = Case(name="x", kind="boundary-reject", request={}, raw_request={}, expected=None,
              media=[], generative=False)
    pol = policy_for(rc, "full", 400, {"error": {"code": 400, "message": "m",
                                                 "type": "invalid_request_error"}})
    check("policy reject 400 pass", pol.verdict == "PASS", pol.detail)
    pol = policy_for(rc, "full", 200, {"answers": {}})
    check("policy reject 200 fail", pol.verdict == "FAIL")
    # 5d. capacity finding: boundary-legal schema above the ship-flag context
    cap = Case(name="x", kind="boundary-accept", request={}, raw_request={}, expected=None,
               media=[], generative=False)
    pol = policy_for(cap, "subset", 400, {"error": {
        "message": "request (7442 tokens) exceeds the available context size (4096 tokens)"}})
    check("policy capacity pending", pol.verdict == "PENDING", pol.detail)
    # 5d2. media/generated non-capacity failures are regressions, never pending
    media_case = Case(name="x", kind="boundary-accept", request={}, raw_request={},
                      expected=None, media=[{"bytes": 1}], generative=False, has_media=True)
    gen_case = Case(name="x", kind="field", request={}, raw_request={}, expected=None,
                    media=[], generative=True)
    err501 = {"error": {"message": "media extraction requires an mmproj; this server runs without one",
                        "type": "not_supported_error"}}
    pol = policy_for(media_case, "full", 501, err501)
    check("policy media 501 fails (serving landed)", pol.verdict == "FAIL", pol.detail)
    pol = policy_for(gen_case, "full", 400, {"error": {
        "message": "field a: the type text is not supported", "type": "invalid_request_error"}})
    check("policy generated-type 400 fails (routing landed)", pol.verdict == "FAIL", pol.detail)
    # 5d3. generated-type ground truth compares values (no pending class left)
    gen_gt = Case(name="x", kind="field",
                  request={"fields": {"manager": {"type": "text"},
                                      "due": {"type": "date"}}},
                  raw_request={}, expected={"ground_truth": {"manager": "Dana",
                                                             "due": "2026-12-13"}},
                  media=[], generative=True)
    rows = compare_ground_truth(gen_gt, {"answers": {
        "manager": {"value": "Dana", "type": "text"},
        "due": {"value": "2026-12-13", "type": "date"}}}, False)
    check("gt generated answer compares",
          all(r["status"] == "PASS" for r in rows), str(rows))
    rows = compare_ground_truth(gen_gt, {"answers": {
        "manager": {"value": "Dana", "type": "text"},
        "due": {"value": "2026-12-14", "type": "date"}}}, False)
    check("gt generated mismatch fails",
          rows[1]["status"] == "FAIL", str(rows))
    rows = compare_ground_truth(gen_gt, {"answers": {
        "due": {"value": "2026-12-13", "type": "date"}}}, False)
    check("gt generated missing fails", rows[0]["status"] == "FAIL" and rows[0].get("missing"),
          str(rows))
    # subset restriction: gt rows for fields the variant did not POST are skipped
    rows = compare_ground_truth(gen_gt, {"answers": {
        "due": {"value": "2026-12-13", "type": "date"}}}, False, {"due"})
    check("gt subset skips unposted fields",
          len(rows) == 1 and rows[0]["status"] == "PASS", str(rows))

    # 5e. golden list comparison: element-wise band (forecast drift within band passes)
    st, _, _, dr = _compare_gt_value("forecast", [100.0, 200.0], [100.02, 200.04], False)
    check("cmp forecast list drift within band", st == "PASS", f"{st} rel={dr}")
    st, _, _, dr = _compare_gt_value("forecast", [100.0], [105.0], False)
    check("cmp forecast list beyond band advisory-drift", st == "DRIFT" and dr is not None,
          f"{st} rel={dr}")
    st, _, _, _ = _compare_gt_value("forecast", [100.0], [105.0], True)
    check("cmp forecast list value-exact tier fails", st == "FAIL", st)
    st, _, _, _ = _compare_gt_value("list", ["a", "2026-01-01"], ["a", "2026-01-02"], False)
    check("cmp date list exact", st == "FAIL", st)
    # 5e2. golden object comparison: per-field recursion (the assets false-FAIL, 2026-12-22)
    st, _, _, _ = _compare_gt_value("object", {"current": 2310000, "total": 6460000},
                                    {"current": 2310000, "total": 6460000}, False)
    check("cmp object identical passes", st == "PASS", st)
    st, _, _, _ = _compare_gt_value("object", {"current": 2310000}, {"current": 2400000}, False)
    check("cmp object numeric child beyond band advisory", st == "DRIFT", st)
    st, _, _, _ = _compare_gt_value("object", {"current": 2310000, "total": 1},
                                    {"current": 2310000}, False)
    check("cmp object key set fails", st == "FAIL", st)
    st, _, _, _ = _compare_gt_value("object", {"name": "Rivertown plant"},
                                    {"name": "Other plant"}, False)
    check("cmp object string child exact", st == "FAIL", st)
    st, _, _, _ = _compare_gt_value("object", {"a": {"x": 1}}, {"a": {"x": 2}}, True)
    check("cmp object nested value-exact fails", st == "FAIL", st)
    # 5f. reject parity classification (golden-aware, S9 handoff rule 3/4)
    gd_rej = {"status": "reject",
              "expected": {"error_code": "empty_fields",
                           "error_message": "fields must declare at least one field"},
              "error": {"chain": [{"type": "ValidationError",
                                   "message": "1 validation error for PredictRequest\n"
                                              "  fields must declare at least one field "
                                              "[type=empty_fields, input_value={}, input_type=dict]"}]}}
    v, d = reject_parity(400, {"error": {"message": '"fields" must declare at least one field'}}, gd_rej)
    check("reject msg parity (quote-normalized)", v == "PASS", f"{v} {d}")
    v, d = reject_parity(400, {"error": {"message": "field a: the type text is not supported"}},
                         {"status": "accept"})
    check("reject golden-accept divergence reports", v == "REPORT", f"{v} {d}")
    gd_media = {"status": "reject",
                "expected": {"error_code": "invalid_image", "error_message": "image payload is empty"},
                "error": {"chain": []}}
    # serving landed: the old serving-gate and pre-flip wordings are dead code in
    # paladin; if they ever reappear on a golden-reject they classify as divergence
    v, d = reject_parity(400, {"error": {"message":
        "media serving is not supported yet; images and documents are validated "
        "at the boundary only"}}, gd_media)
    check("reject serving-gate wording reports (dead code)", v == "REPORT", f"{v} {d}")
    v, d = reject_parity(400, {"error": {"message": "images are not supported"}}, gd_media)
    check("reject dead pre-flip wording reports", v == "REPORT", f"{v} {d}")
    v, d = reject_parity(400, {"error": {"message": "something else entirely"}}, gd_media)
    check("reject wording divergence reports", v == "REPORT", f"{v} {d}")
    v, d = reject_parity(200, {}, gd_rej)
    check("reject golden-reject paladin-200 fails", v == "FAIL", f"{v} {d}")

    # 6. usage shape
    good = {"usage": {"state_tokens": 601, "image_tokens": 0, "schema_tokens": 600,
                      "input_tokens": 1201, "output_tokens": 0, "passes": 1},
            "truncated": False}
    check("usage ok", not check_usage(good))
    bad = json.loads(json.dumps(good)); del bad["usage"]["passes"]
    check("usage missing passes", len(check_usage(bad)) >= 1)
    bad2 = json.loads(json.dumps(good)); bad2["usage"]["passes"] = 0
    check("usage passes 0", any("passes" in f for f in check_usage(bad2)))
    bad3 = json.loads(json.dumps(good)); bad3["usage"]["input_tokens"] = 10
    check("usage input<state", any("input_tokens" in f for f in check_usage(bad3)))

    # 7. ground-truth comparator bands
    st, _, _, _ = _compare_gt_value("date", "2026-09-02", "2026-09-02", False)
    check("gt date exact", st == "PASS")
    st, _, _, _ = _compare_gt_value("date", "2026-09-02", "2026-09-03", False)
    check("gt date mismatch fails", st == "FAIL")
    st, _, _, _ = _compare_gt_value("compute", 340.0, 340.02, False)
    check("gt numeric drift within band", st == "PASS")
    st, det, da, dr = _compare_gt_value("compute", 340.0, 350.0, False)
    check("gt numeric beyond band advisory-drift (D8)", st == "DRIFT" and da is not None
          and dr is not None, f"{st} {det}")
    st, _, _, _ = _compare_gt_value("compute", 340.0, 340.02, True)
    check("gt numeric value-exact tier fails on drift", st == "FAIL")
    st, _, _, _ = _compare_gt_value("estimate", 100.5, 100.9, False)
    check("gt estimate 0.4% band", st == "PASS")

    # 7b. model-error-agreement rule model-error-agreement reclassification (GT channel).
    # Synthetic signed-style case (the real corpus instance): fixture expects
    # 2026-12-12, oracle AND paladin both return the anchor 2026-12-15.
    rows_mea = [{"field": "signed", "type": "date", "expected": "2026-12-12",
                 "actual": "2026-12-15", "status": "FAIL",
                 "detail": "string mismatch expected=2026-12-12 actual=2026-12-15",
                 "delta_abs": None, "delta_rel": None}]
    reclassify_gt_rows(rows_mea, "boundary/cases/accept-reference-date",
                       {"signed": "2026-12-15"}, False)
    check("d06 model-error-agreement reclassified", rows_mea[0]["status"] == "REVIEW",
          str(rows_mea[0]))
    rv = rows_mea[0].get("review") or {}
    check("d06 provenance complete",
          rv.get("class") == "model-error-agreement"
          and rv.get("ruling") == "model-error-agreement rule"
          and rv.get("case") == "boundary/cases/accept-reference-date"
          and rv.get("field") == "signed"
          and rv.get("expected") == "2026-12-12"
          and rv.get("oracle") == "2026-12-15"
          and rv.get("paladin") == "2026-12-15", str(rv))
    # paladin != oracle -> stays hard FAIL (the criterion's teeth)
    rows_div = [{"field": "signed", "type": "date", "expected": "2026-12-12",
                 "actual": "2026-12-16", "status": "FAIL", "detail": "x",
                 "delta_abs": None, "delta_rel": None}]
    reclassify_gt_rows(rows_div, "boundary/cases/accept-reference-date",
                       {"signed": "2026-12-15"}, False)
    check("d06 paladin!=oracle stays FAIL", rows_div[0]["status"] == "FAIL",
          str(rows_div[0]))
    # no golden for the case -> agreement unproven -> stays FAIL
    rows_nogd = [{"field": "signed", "type": "date", "expected": "2026-12-12",
                  "actual": "2026-12-15", "status": "FAIL", "detail": "x",
                  "delta_abs": None, "delta_rel": None}]
    reclassify_gt_rows(rows_nogd, "fields/invoice-basic", {}, False)
    check("d06 no-oracle-evidence stays FAIL", rows_nogd[0]["status"] == "FAIL",
          str(rows_nogd[0]))
    # numeric agreement in the value-exact tier: fixture 100.0, oracle AND
    # paladin both 105.0 (model error beyond the fixture band, bit-identical
    # to the reference) -> REVIEW; paladin off-oracle -> stays FAIL
    rows_num = [{"field": "grand_total", "type": "compute", "expected": 100.0,
                 "actual": 105.0, "status": "FAIL", "detail": "x",
                 "delta_abs": None, "delta_rel": None}]
    reclassify_gt_rows(rows_num, "x", {"grand_total": 105.0}, True)
    check("d06 numeric agreement (value-exact tier) -> REVIEW",
          rows_num[0]["status"] == "REVIEW", str(rows_num[0]))
    rows_num2 = [{"field": "grand_total", "type": "compute", "expected": 100.0,
                  "actual": 105.001, "status": "FAIL", "detail": "x",
                  "delta_abs": None, "delta_rel": None}]
    reclassify_gt_rows(rows_num2, "x", {"grand_total": 105.0}, True)
    check("d06 numeric divergence from oracle stays FAIL",
          rows_num2[0]["status"] == "FAIL", str(rows_num2[0]))
    # missing-from-answers is a shape divergence, never value agreement
    rows_miss = [{"field": "signed", "type": "date", "expected": "2026-12-12",
                  "actual": None, "status": "FAIL",
                  "detail": "field missing from answers", "missing": True,
                  "delta_abs": None, "delta_rel": None}]
    reclassify_gt_rows(rows_miss, "x", {"signed": None}, False)
    check("d06 missing-field never reclassifies", rows_miss[0]["status"] == "FAIL",
          str(rows_miss[0]))

    if fails:
        for f in fails:
            print(f"SELF-TEST FAIL: {f}", file=sys.stderr)
        return False
    print(f"self-test: PASS ({len(edges)} formatter values, loader, subset, comparator, usage, gt bands)",
          flush=True)
    return True


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def discover_binary(env_key: str, default: str) -> Path | None:
    p = os.environ.get(env_key, default)
    path = Path(p)
    return path if path.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="offline checks, no server")
    ap.add_argument("--backend", choices=["cuda", "vulkan", "both", "none"], default="both")
    ap.add_argument("--only", default=None, help="substring filter on case names")
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--skip-decode-parity", action="store_true")
    ap.add_argument("--skip-cross-backend", action="store_true")
    ap.add_argument("--fixtures", default=None)
    ap.add_argument("--goldens", default=None)
    ap.add_argument("--gguf", default=os.environ.get("PALADIN_PARITY_GGUF", default_gguf()))
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--json", default=None, help="report path (default /tmp/paladin-parity/report-<ts>.json)")
    ap.add_argument("--mmproj", default=os.environ.get("PALADIN_PARITY_MMPROJ", DEFAULT_MMPROJ),
                    help="vision mmproj GGUF (absent path = the without-mmproj 501 contract)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    fixtures = Path(args.fixtures) if args.fixtures else here.parent / "fixtures"
    goldens = Path(args.goldens) if args.goldens else here.parent / "goldens"
    gguf = Path(args.gguf)
    mmproj = Path(args.mmproj) if args.mmproj else None
    quiet = args.quiet

    report = {"meta": {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "fixtures": str(fixtures),
                       "goldens": str(goldens), "gguf": str(gguf),
                       "tier": quant_tier(gguf), "server_flags": SERVER_FLAGS,
                       "tolerances": {"f32_eps": TOL_F32_EPS, "point_sanity": TOL_POINT_SANITY,
                                      "shape_rel": TOL_SHAPE_REL,
                                      "gt_numeric": TOL_GT_NUM, "gt_estimate": TOL_GT_EST}}}

    if args.self_test:
        ok = self_test(fixtures, quiet)
        report["self_test"] = "PASS" if ok else "FAIL"
        print(json.dumps(report, indent=1, default=str)[:2000])
        sys.exit(0 if ok else 1)

    if not fixtures.is_dir():
        print(f"fixtures absent: {fixtures}", file=sys.stderr)
        sys.exit(2)
    cases, info = load_cases(fixtures)
    if args.only:
        cases = [c for c in cases if args.only in c.name]
    report["meta"]["cases"] = len(cases)
    report["meta"]["fixture_files"] = info["file_count"]
    log(f"{len(cases)} cases, {info['file_count']} fixture files, tier={report['meta']['tier']}", quiet)

    if not gguf.exists():
        print(f"GGUF absent: {gguf}", file=sys.stderr)
        sys.exit(2)

    # --- channel 1: seed replay (PR-validated expected values) ----------------
    if not args.skip_replay:
        test_bin = discover_binary("PALADIN_PARITY_TEST_BIN", default_discover()["test"])
        report["seed_replay"] = run_seed_replay(test_bin, quiet) if test_bin \
            else {"status": "PENDING", "detail": "test-server-component binary not found"}
    # the rows consistency check is offline (fixture-vs-expected cross-check,
    # no server, no binary): it runs even under --skip-replay so the summary
    # never tallies a spurious rows_consistency FAIL for a missing key
    cons = check_rows_consistency(cases, fixtures)
    report["seed_rows_consistency"] = "PASS" if not cons else {"FAIL": cons}

    # --- channels 2-4: HTTP contract + decode parity + cross backend ---------
    binaries = {}
    devices = {"cuda": "CUDA0", "vulkan": "Vulkan0"}  # Vulkan0 = the pinned dGPU (ICD per vendor, preflight below)
    if args.backend in ("cuda", "both"):
        b = discover_binary("PALADIN_PARITY_BIN_CUDA", default_discover()["cuda"])
        if b:
            binaries["cuda"] = b
        else:
            log("CUDA binary not found — report pending", quiet)
    if args.backend in ("vulkan", "both"):
        b = discover_binary("PALADIN_PARITY_BIN_VULKAN", default_discover()["vulkan"])
        if b:
            binaries["vulkan"] = b
        else:
            log("Vulkan binary not found — report pending", quiet)

    # Device pin + enumeration guard: on NVIDIA hosts pin Vulkan to the dGPU
    # (the AMD iGPU is banned on hybrid desktops); on discrete-AMD hosts pin
    # RADV and require the AMD device. Verify the enumeration before any run.
    vendor = detect_vendor()
    vk_env = None
    if "vulkan" in binaries:
        if vendor == "amd":
            icd = Path("/usr/share/vulkan/icd.d/radeon_icd.json")
            if icd.is_file():
                vk_env = {"VK_ICD_FILENAMES": str(icd)}
            want, ban = r"AMD|Radeon|RADV", r"NVIDIA|CUDA"
        else:
            icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
            if not icd.is_file():
                print(f"BLOCKER: NVIDIA Vulkan ICD absent ({icd}) — cannot pin Vulkan to the "
                      f"the discrete GPU; the AMD iGPU is banned on hybrid desktops (device-pin rule)", file=sys.stderr)
                sys.exit(3)
            vk_env = {"VK_ICD_FILENAMES": str(icd)}
            want, ban = r"NVIDIA", r"AMD|Radeon|RADV"
        lst = subprocess.run([str(binaries["vulkan"]), "--list-devices"],
                             env={**os.environ, **(vk_env or {})}, capture_output=True,
                             text=True, timeout=60)
        listing = (lst.stdout + lst.stderr).strip()
        if not re.search(want, listing, re.IGNORECASE) or re.search(ban, listing, re.IGNORECASE):
            print(f"BLOCKER: Vulkan enumeration ({vendor}) want={want!r} ban={ban!r}:\n"
                  f"{listing}", file=sys.stderr)
            sys.exit(3)
        report["meta"]["vulkan_devices"] = listing
        log(f"vulkan enumeration vendor={vendor} want={want!r}: {listing!r}", quiet)

    if mmproj is not None and not mmproj.exists():
        log(f"mmproj absent ({mmproj}) — media cases run the without-mmproj 501 contract", quiet)
        mmproj = None
    runs, parity = {}, {}
    outdir = Path("/tmp/paladin-parity")
    outdir.mkdir(exist_ok=True)
    port = args.port
    for backend, binary in binaries.items():
        env_extra = vk_env if backend == "vulkan" else None
        forbid = r"RADV|Radeon|AMD" if (backend == "vulkan" and vendor != "amd") else None
        ship = run_http_suite(binary, gguf, port, devices[backend], False, cases,
                              outdir, f"{backend}-ship", quiet, env_extra, forbid, mmproj)
        runs[f"{backend}-ship"] = ship
        port += 1
        if not args.skip_decode_parity:
            cpu = run_http_suite(binary, gguf, port, devices[backend], True, cases,
                                 outdir, f"{backend}-cpu", quiet, env_extra, forbid, mmproj)
            runs[f"{backend}-cpu"] = cpu
            parity[f"decode-intra-{backend}"] = compare_decode_parity(ship, cpu, cases, quiet)
            port += 1

    if not args.skip_cross_backend and "cuda-ship" in runs and "vulkan-ship" in runs:
        parity["cross-backend"] = compare_cross_backend(runs["cuda-ship"], runs["vulkan-ship"],
                                                        cases, quiet)

    # --- per-case policy + ground-truth deltas on every ship run -------------
    # golden index for reject-parity refinement (S9 handoff rules 3/4): the bonus
    # body-level golden + per-case goldens; the golden reject/accept truth refines
    # the fixture-only 400-shape policy for the two reject kinds
    golden_by_fixture, bonus_by_id = {}, {}
    if goldens.is_dir():
        for gf in sorted(goldens.glob("*.json")):
            try:
                gd = json.loads(gf.read_text())
            except Exception:
                continue
            if not isinstance(gd, dict):
                continue
            if isinstance(gd.get("bodies"), list):
                for b in gd["bodies"]:
                    if isinstance(b, dict) and isinstance(b.get("id"), int):
                        bonus_by_id[b["id"]] = {"status": b.get("status"), "expected": {},
                                                "error": {"chain": b.get("error") or []}}
            elif isinstance(gd.get("fixture"), str):
                golden_by_fixture[gd["fixture"]] = gd
    # model-error-agreement rule: oracle answer values per fixture case — GT-channel
    # model-error-agreement reclassification evidence (paladin == oracle -> REVIEW)
    oracle_answers_by_fixture = {fx: _golden_answers(gd)
                                 for fx, gd in golden_by_fixture.items()}
    review_rows = []
    per_case = {}
    for backend in binaries:
        ship = runs[f"{backend}-ship"]
        case_report = {}
        for case in cases:
            variants = ship.get(case.name)
            if not variants:
                continue
            for variant, r in variants.items():
                pol = policy_for(case, variant, r["status"], r.get("body"))
                if case.kind in ("seed-invalid", "boundary-reject"):
                    gk = (bonus_by_id.get(int(case.name.rsplit("#", 1)[-1]))
                          if case.kind == "seed-invalid" and "#" in case.name
                          else golden_by_fixture.get(case.name))
                    if gk is not None:
                        v2, d2 = reject_parity(r["status"], r.get("body"), gk)
                        pol = Policy(v2, d2, pol.compare_gt, pol.compare_shape)
                entry = {"status": r["status"], "verdict": pol.verdict, "detail": pol.detail,
                         "usage_shape": check_usage(r["body"]) if r["status"] == 200 else None}
                if r["status"] == 200 and pol.compare_gt and (case.expected or {}).get("ground_truth"):
                    tier_exact = report["meta"]["tier"] == "value-exact"
                    # the subset variant POSTs the head-only subset (subset_request):
                    # its ground-truth rows are restricted to those fields
                    vfields = (set((subset_request(case.request) or case.request)
                                   .get("fields") or {})
                               if variant == "subset" else None)
                    entry["ground_truth"] = compare_ground_truth(case, r["body"],
                                                                 tier_exact, vfields)
                    # model-error-agreement rule: fixture-vs-paladin mismatches where paladin ==
                    # oracle are model-error agreement -> advisory REVIEW, never FAIL
                    reclassify_gt_rows(entry["ground_truth"], case.name,
                                       oracle_answers_by_fixture.get(case.name, {}),
                                       tier_exact)
                    review_rows.extend({"backend": backend, **row["review"]}
                                       for row in entry["ground_truth"] if row.get("review"))
                case_report.setdefault(case.name, {})[variant] = entry
        per_case[backend] = case_report
    report["per_case"] = per_case
    report["parity"] = parity
    # responses only — requests carry multi-MiB media payloads, the report stays small
    report["runs"] = {run: {c: {v: {"status": r["status"], "body": r.get("body")}
                              for v, r in vs.items()} for c, vs in cv.items()}
                      for run, cv in runs.items()}

    # --- goldens -------------------------------------------------------------
    first_ship = next((runs[f"{b}-ship"] for b in ("cuda", "vulkan") if f"{b}-ship" in runs), {})
    report["goldens"] = load_goldens(goldens, cases, first_ship, gguf, quiet)

    # --- summary --------------------------------------------------------------
    summary = {"PASS": 0, "FAIL": 0, "PENDING": 0, "DRIFT": 0, "REPORT": 0, "REVIEW": 0}
    parity_fails, gt_fails = [], []

    def tally(verdict, where, gt=False):
        summary[verdict] = summary.get(verdict, 0) + 1
        if verdict == "FAIL":
            (gt_fails if gt else parity_fails).append(where)

    if "seed_replay" in report:
        tally(report["seed_replay"]["status"], "seed_replay")
    if isinstance(report.get("seed_rows_consistency"), str):
        tally(report["seed_rows_consistency"], "rows_consistency")
    else:
        tally("FAIL", "rows_consistency")
    for backend, case_report in per_case.items():
        for case_name, variants in case_report.items():
            for variant, entry in variants.items():
                tally(entry["verdict"], f"{backend}:{case_name}/{variant}")
                if entry.get("usage_shape"):
                    tally("FAIL", f"{backend}:{case_name}/{variant} usage-shape")
                for row in entry.get("ground_truth", []):
                    tally({"PASS": "PASS", "DRIFT": "DRIFT", "FAIL": "FAIL",
                           "PENDING": "PENDING", "REVIEW": "REVIEW"}.get(row["status"], "REPORT"),
                          f"{backend}:{case_name}/{variant} gt:{row['field']}", gt=True)
    for chan, entries in parity.items():
        for key, entry in entries.items():
            tally(entry.get("parity", "FAIL"), f"{chan}:{key}")
    for g in report["goldens"].get("goldens", []):
        tally(g.get("status", "REPORT"), f"golden:{g.get('file')}")

    pending_backends = [b for b in ("cuda", "vulkan")
                        if args.backend in ("cuda", "vulkan", "both") and b not in binaries]
    report["summary"] = summary
    report["parity_failures"] = parity_fails
    report["gt_failures"] = gt_fails
    # model-error-agreement rule: model-error-agreement advisory list (never gate-FAIL)
    report["model_error_agreement"] = review_rows
    report["pending_backends"] = pending_backends
    report["harness_state"] = ("complete" if not pending_backends and
                               report["goldens"]["status"] != "harness-ready"
                               else "harness-ready" + ("; backends pending: " + ",".join(pending_backends) if pending_backends else ""))

    out_json = Path(args.json) if args.json else outdir / f"report-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_json.write_text(json.dumps(report, indent=1, default=str))

    # human summary
    print()
    print("=" * 78)
    print(f"paladin parity — tier={report['meta']['tier']} cases={len(cases)} "
          f"backends={','.join(binaries) or 'none'}")
    print(f"summary: {summary}")
    for chan, entries in parity.items():
        n_pass = sum(1 for e in entries.values() if e.get("parity") == "PASS")
        print(f"  {chan}: {n_pass}/{len(entries)} pass")
    for backend, case_report in per_case.items():
        print(f"  -- {backend} --")
        for case_name in sorted(case_report):
            for variant, entry in sorted(case_report[case_name].items()):
                line = f"  {case_name}/{variant}: HTTP {entry['status']} -> {entry['verdict']}"
                if entry["detail"]:
                    line += f" ({entry['detail'][:80]})"
                print(line)
                for row in entry.get("ground_truth", []):
                    mark = {"PASS": "ok", "FAIL": "FAIL", "DRIFT": "drift",
                            "PENDING": "pend", "REVIEW": "review"}.get(row["status"], "?")
                    d = ""
                    if row.get("delta_rel") is not None:
                        d = f" delta={py_float(row['delta_abs'])} rel={py_float(row['delta_rel'])}"
                    print(f"      {mark:5} {row['field']}: expected={fmt(row['expected'])} "
                          f"actual={fmt(row['actual'])}{d} {row.get('detail', '')}")
    print(f"goldens: {report['goldens']['status']} — {report['goldens'].get('detail', '')}")
    shown = 0
    for g in report["goldens"].get("goldens", []):
        if g.get("status") in ("FAIL", "PENDING", "DRIFT", "REPORT") and shown < 25:
            shown += 1
            print(f"  golden {g.get('status'):7} {g.get('file')}: {str(g.get('detail'))[:140]}")
    if parity_fails:
        print(f"PARITY FAILURES ({len(parity_fails)}):")
        for f in parity_fails[:40]:
            print(f"  - {f}")
    if gt_fails:
        print(f"GROUND-TRUTH FAILURES ({len(gt_fails)}):")
        for f in gt_fails[:40]:
            print(f"  - {f}")
    if review_rows:
        print(f"MODEL-ERROR-AGREEMENT advisory/review ({len(review_rows)}) — model-error-agreement rule:"
              f" paladin == oracle, the human fixture expectation diverges from both;"
              f" surfaced for review, never gate-FAIL:")
        for m in review_rows[:40]:
            print(f"  - {m['backend']}:{m['case']} field {m['field']}: "
                  f"expected={fmt(m['expected'])} oracle={fmt(m['oracle'])} "
                  f"paladin={fmt(m['paladin'])}")
    print(f"report: {out_json}")
    print(f"harness state: {report['harness_state']}")
    sys.exit(1 if parity_fails else (2 if gt_fails else 0))


if __name__ == "__main__":
    main()