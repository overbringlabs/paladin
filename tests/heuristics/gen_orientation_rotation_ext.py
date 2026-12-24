#!/usr/bin/env python3
"""T-20261216-01 golden extension - non-zero-rotation outcomes for the
vision-pipeline "orientation" section.

The committed orientation corpus (20 cases from the S12a gen_vision_pipeline
run) has rotation=0 on every case: the PDF renders carry exactly one
qualifying stem+dot pair each (recorded votes <= 1), far below the gate's
winner thresholds (orientation.py:71-79 - votes >= 12, >= 3*max(1, runner),
>= 0.7*(winner+runner)), so the vote->winner->rotate(-rotation, expand=True)
chain never replayed against a non-zero winner.

This generator builds a synthetic "tittle grid" page - 60 glyph-like
components on a 640x512 white page (10 cols x 6 rows; per glyph a 6x6 dot,
6 gap rows, a 6x24 stem below it) - engineered to satisfy every gate with
margin (all reference line refs @ provenance orientation.py sha):

  - 120 components, within (0, 12000] (26-27); 60 stems (26-27: long 24 in
    [9,60], long >= 2.5*short=15, area 144 >= 8) and 60 dots (w/h <= 12,
    area 36 in [2,100]), stems <= 1200, dots <= 2400 (32-33).
  - per stem, the aligned dot votes: |dx-center| = 0 <= max(1.5, thin*0.6)
    (42-44); dot height 6 <= length*0.4 = 9.6 (43-44); dot width 6 <=
    max(3, thin*2) = 12 (45); dot area 36 < stem area*0.7 = 100.8 (46);
    gap 6 rows <= length*0.45 = 10.8 (47-54).
  - letter gate (61-63): 120 >= 80 (stem 6x24: long <= 4*short is exactly
    24 <= 24; dot 6x6 inside); aspect = median(60x 6/24, 60x 6/6) = 0.625
    < 0.8 -> directions (0,2) upright (64-70).
  - winner thresholds (71-79): the dominant slot carries 60 >= 12,
    >= 3*max(1, 0), >= 0.7*60.

The four recorded cases rotate that base exactly like the PDF fixtures
(base.rotate(deg, expand=True), PIL NEAREST):

  r0   dots above vertical stems      votes [60,0,0,0] -> rotation 0
       (strong-evidence winner=0 threshold-pass; the committed set's
       rotation-0 cases all exit degenerate/tiny-vote)
  r90  dots left of horizontal stems  votes [0,60,0,0] -> rotation 90
  r180 dots below vertical stems      votes [0,0,60,0] -> rotation 180
  r270 dots right of horizontal stems votes [0,0,0,60] -> rotation 270

Because the gate is a correction mechanism, orient_document(-rotation)
converges every case onto the upright base: all four out_sha256 equal the
base pixel sha (asserted in record mode) and every out is the exact
clockwise-winner permutation of its rotated input - the version-
independence argument of the committed set unchanged (integer gate
outcomes + 90-multiple NEAREST permutation, replayable on any Pillow).

Record mode runs inside the clairic reference environment (cv2 lives only
there; no-download rule), SAME stack as the committed provenance
(py3.13.5 / PIL 13.0.0 / cv2 5.1.0 / numpy 2.5.5):

  python3 gen_orientation_rotation_ext.py \
      --ref /path/to/clairic_runtime \
      --out-dir /tmp/t20261216-ext

Writes <out-dir>/orientation-rotation-ext.json ({"provenance": {...},
"cases": [4 orientation-section records, key order identical to the
committed set]}) + <out-dir>/inputs/orient-synth-tittles-r{0,90,180,270}.png.

Splice mode runs locally against the committed golden (stdlib only):

  python3 tests/heuristics/gen_orientation_rotation_ext.py \
      --splice <orientation-rotation-ext.json> \
      --golden tests/goldens/vision-pipeline.json

Appends the 4 cases to the "orientation" section (the committed 20 records
stay byte-identical) and adds the provenance fragment under
provenance.orientation_rotation_extension (every existing provenance key
stays byte-identical; all other sections untouched). The splice refuses to
write unless the reserialized untouched parts are byte-identical (the
committed file is exactly json.dumps(indent=1) + "\\n" - asserted first).
"""

import argparse
import hashlib
import json
import os
import sys
import types
from datetime import datetime, timezone

# --- design constants (gate margins in the module docstring) ----------------
PAGE_W, PAGE_H = 640, 512
COLS, ROWS = 10, 6
DOT, STEM_W, STEM_H, GAP = 6, 6, 24, 6
X0, Y0, PX, PY = 40, 40, 48, 64
DEGS = (0, 90, 180, 270)
EXPECTED = {
    0:   {"rotation": 0,   "votes": (60, 0, 0, 0), "dims": (PAGE_W, PAGE_H)},
    90:  {"rotation": 90,  "votes": (0, 60, 0, 0), "dims": (PAGE_H, PAGE_W)},
    180: {"rotation": 180, "votes": (0, 0, 60, 0), "dims": (PAGE_W, PAGE_H)},
    270: {"rotation": 270, "votes": (0, 0, 0, 60), "dims": (PAGE_H, PAGE_W)},
}
BASE_CASES = 20  # the committed orientation section length


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_runtime(refdir):
    if "clairic_runtime" not in sys.modules:
        pkg = types.ModuleType("clairic_runtime")
        pkg.__path__ = [refdir]
        sys.modules["clairic_runtime"] = pkg


def record(refdir, out_dir):
    import numpy as np
    from PIL import Image

    load_runtime(refdir)
    from clairic_runtime.orientation import document_rotation, orient_document

    import cv2
    import PIL

    inputs_dir = os.path.join(out_dir, "inputs")
    os.makedirs(inputs_dir, exist_ok=True)

    arr = np.full((PAGE_H, PAGE_W, 3), 255, np.uint8)
    for row in range(ROWS):
        for col in range(COLS):
            x = X0 + col * PX
            y = Y0 + row * PY
            arr[y:y + DOT, x:x + DOT] = 0
            arr[y + DOT + GAP:y + DOT + GAP + STEM_H, x:x + STEM_W] = 0
    base = Image.fromarray(arr, "RGB")
    base_sha = sha256_bytes(np.asarray(base.convert("RGB")).tobytes())

    cases = []
    for deg in DEGS:
        im = base.rotate(deg, expand=True) if deg else base
        name = "orient-synth-tittles-r%d" % deg
        rotation, votes = document_rotation(im)
        out = orient_document(im)
        want = EXPECTED[deg]
        assert int(rotation) == want["rotation"], (name, rotation)
        assert tuple(int(v) for v in votes) == want["votes"], (name, votes)
        assert list(im.size) == list(want["dims"]), (name, im.size)
        # correction converges: the upright base comes back for every deg
        assert list(out.size) == [PAGE_W, PAGE_H], (name, out.size)
        out_sha = sha256_bytes(np.asarray(out.convert("RGB")).tobytes())
        assert out_sha == base_sha, (name, out_sha, base_sha)
        path = os.path.join(inputs_dir, name + ".png")
        im.save(path, "PNG")
        cases.append({
            "case": name,
            "dims": list(im.size),
            "rotation": int(rotation),
            "votes": [int(v) for v in votes],
            "out_dims": list(out.size),
            "out_sha256": out_sha,
            "input": {"path": "fixtures/vision/inputs/" + name + ".png",
                      "sha256": sha256_file(path)},
        })

    fragment = {
        "provenance": {
            "generator": "tests/heuristics/gen_orientation_rotation_ext.py",
            "generator_sha256": sha256_file(os.path.abspath(__file__)),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "oracle": {
                "python": sys.version.split()[0],
                "pillow": PIL.__version__,
                "cv2": cv2.__version__,
                "numpy": np.__version__,
            },
            "reference_sha256": {
                "orientation.py": sha256_file(os.path.join(refdir, "orientation.py")),
            },
            "note": (
                "T-20261216-01 extension: 4 synthetic tittle-grid cases "
                "appended to the orientation section (base 20 records + all "
                "other sections byte-identical). The gate is a correction "
                "mechanism: orient_document(-rotation) converges every case "
                "onto the upright base, so all four out_sha256 equal the "
                "base pixel sha by design. Version-independence argument "
                "unchanged: integer gate outcomes + 90-multiple NEAREST "
                "permutation."
            ),
        },
        "cases": cases,
    }
    frag_path = os.path.join(out_dir, "orientation-rotation-ext.json")
    with open(frag_path, "w") as f:
        json.dump(fragment, f, indent=1)
        f.write("\n")
    print("wrote", frag_path, sha256_file(frag_path))
    for c in cases:
        print(" ", c["case"], "rotation", c["rotation"], "votes", c["votes"],
              "dims", c["dims"], "out_dims", c["out_dims"],
              "out_sha256", c["out_sha256"][:16])
    return 0


def splice(frag_path, golden_path):
    with open(frag_path) as f:
        frag = json.load(f)
    with open(golden_path, "rb") as f:
        raw = f.read()
    golden = json.loads(raw)
    # reserialization determinism: the committed file must be exactly what
    # json.dumps(indent=1) produces, so the splice only moves intended lines
    assert (json.dumps(golden, indent=1) + "\n").encode() == raw, \
        "golden reserialization drift - refusing to splice"

    base_cases = golden["orientation"]
    assert len(base_cases) == BASE_CASES, len(base_cases)
    new_cases = frag["cases"]
    assert len(new_cases) == 4, len(new_cases)
    names = [c["case"] for c in new_cases]
    assert len(set(names)) == 4 and not (set(names) & {c["case"] for c in base_cases})

    before = {k: json.dumps(v, indent=1) for k, v in golden.items()}
    prov_before = {k: json.dumps(v, indent=1) for k, v in golden["provenance"].items()}

    golden["orientation"] = base_cases + new_cases
    golden["provenance"]["orientation_rotation_extension"] = frag["provenance"]

    after_raw = (json.dumps(golden, indent=1) + "\n").encode()
    after = json.loads(after_raw)

    # immutability gates: every section but orientation/provenance, the base
    # 20 records, and every pre-existing provenance key stay byte-identical
    for k, v in before.items():
        if k in ("orientation", "provenance"):
            continue
        assert json.dumps(after[k], indent=1) == v, "section moved: " + k
    for i in range(BASE_CASES):
        assert json.dumps(after["orientation"][i], indent=1) == \
            json.dumps(base_cases[i], indent=1), "base case moved: %d" % i
    for k, v in prov_before.items():
        assert json.dumps(golden["provenance"][k], indent=1) == v, \
            "provenance key moved: " + k

    with open(golden_path, "wb") as f:
        f.write(after_raw)
    print("spliced", golden_path, sha256_file(golden_path))
    print("orientation cases:", BASE_CASES, "->", len(after["orientation"]),
          "(+%d)" % len(new_cases))
    print("appended:", ", ".join(names))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", help="clairic_runtime reference dir (record mode)")
    ap.add_argument("--out-dir", help="record-mode output dir")
    ap.add_argument("--splice", help="fragment json (splice mode)")
    ap.add_argument("--golden", help="committed vision-pipeline.json (splice mode)")
    args = ap.parse_args()
    if args.splice:
        if not args.golden:
            ap.error("--splice requires --golden")
        return splice(args.splice, args.golden)
    if args.ref and args.out_dir:
        return record(args.ref, args.out_dir)
    ap.error("record mode needs --ref + --out-dir; splice mode needs --splice + --golden")


if __name__ == "__main__":
    sys.exit(main())