#!/usr/bin/env python3
"""D7 ph3 S11 Cluster C goldens for the paladin media_cache port.

The reference module (clairic_runtime/media_cache.py) is the golden oracle:
this generator imports it (local python3.10 - the module's runtime imports
are stdlib-only; api/documents/model/PIL sit behind TYPE_CHECKING) and
records outputs for a fixed battery. There is no torch locally, so the
reference's tensor walk (media_cache.py:69-73) never fires and every
recorded size is the retained-image formula - exactly the port's domain
(the header contract documents the reduction).

Stubs mirror the reference's duck-typed reads (the schema-callable pattern):
  - key() reads .base64 / getattr(.content_type, "image") /
    getattr(.rotation, 0) / getattr(.model_fields_set, ()) (46-49) - the
    Source stand-in below carries exactly that surface, including the
    attribute-absent ClairDocument shape (documents.py:19-23: no rotation
    field) so the getattr defaults are exercised.
  - put() takes an EncodedMedia-shaped object with a .media dict
    (model.py:314-321); the Media stand-in mirrors ids/media/expansion and
    copy.copy semantics.

tests/test-media-cache.cpp replays the same battery in C++ against
tools/server/server-media-cache.{h,cpp}.

Regenerate after any reference change (the reference tree is ephemeral; the
golden file is the committed artifact and records its provenance in meta):

    python3 tests/heuristics/gen_media_cache.py \
        --ref /tmp/clairic-ref/clairic_runtime \
        [--out tests/goldens/media-cache.json]

Battery sections:
  - key: ImageCache.key over source unions - defaults, explicit vs implicit
    rotation (the flag byte), the document-shaped stub (getattr defaults),
    content types, the empty union, multi-item order, a 300-char base64
    (length-prefix boundary) and a UTF-8 content type.
  - scenarios: put/get/find/clear sequences over named bitmaps (object
    identity by name - the shared_ptr mapping): LRU move-to-end + find
    without touch + eviction order under max_entries, duplicate-key re-put,
    identity dedup of shared images/source_images, byte-cap eviction
    (strict >), the size == max_bytes boundary, oversized entries returned
    uncached, the zero-cap edge, clear() reset, and the pixel_values
    replacement gates (swap on both-sides-carry; no-swap on empty media /
    payload length / missing keys; input media never mutated).
  - format: the uuid4().hex shape (32 lowercase hex) + uniqueness of the
    per-instance namespace and the per-entry salt.

Known port reductions (documented in the module header, not gated):
- torch tensor accounting (72-73): json values never carry numel - sizes
  are the retained-image formula on both sides.
- uuid4 version/variant nibbles: consumers treat the value as an opaque
  unique hex string; the port draws plain random hex.
- reference aliasing (entry.images IS the caller list, 90-92): the port
  stores copies preserving element identity (pointers).
- put with media.media None: the reference's tensor walk raises
  AttributeError on None.values() - out of domain (encode_media always
  produces a dict); the divergence belongs to the header contract, never
  to the goldens (standing rule), so no case records it.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image
import PIL

HERE = Path(__file__).resolve().parent
GOLDENS = HERE.parent / "goldens"

HEX32 = re.compile(r"^[0-9a-f]{32}$")

# ---------------------------------------------------------------- reference load

def load_ref(ref_dir: Path) -> Any:
    """Import clairic_runtime.media_cache (stdlib-only runtime imports)."""
    sys.path.insert(0, str(ref_dir.parent))
    return importlib.import_module("clairic_runtime.media_cache")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- stubs

class Source:
    """The key() duck-type surface (ClairImage | ClairDocument stand-in).

    with_rotation/with_fields False mirror the ClairDocument shape (no
    rotation field, no pydantic model_fields_set) so the getattr defaults
    at media_cache.py:48-49 execute.
    """

    def __init__(self, base64: str, content_type: str = "image",
                 rotation: int = 0, explicit: bool = False,
                 with_rotation: bool = True, with_fields: bool = True) -> None:
        self.base64 = base64
        self.content_type = content_type
        if with_rotation:
            self.rotation = rotation
        if with_fields:
            self.model_fields_set = {"rotation"} if explicit else set()

    def as_json(self) -> dict[str, Any]:
        # The port-side cache_source view (all four fields, defaults
        # resolved) - what the battery constructs.
        return {
            "base64": self.base64,
            "content_type": getattr(self, "content_type", "image"),
            "rotation": getattr(self, "rotation", 0),
            "rotation_explicit": "rotation" in getattr(
                self, "model_fields_set", ()),
        }


class Media:
    """The EncodedMedia stand-in (model.py:314-321 shape)."""

    def __init__(self, ids: list, media: Any, expansion: int = 0) -> None:
        self.ids = ids
        self.media = media
        self.expansion = expansion


# ---------------------------------------------------------------- sections

def section_key(mc: Any) -> list:
    cases = []

    def case(name: str, sources: list) -> None:
        cases.append({
            "name": name,
            "sources": [s.as_json() for s in sources],
            "key": mc.ImageCache.key(sources),
        })

    case("key-default", [Source("QUJDREVG")])
    case("key-explicit-rotation-90",
         [Source("QUJDREVG", rotation=90, explicit=True)])
    case("key-implicit-rotation-90",
         [Source("QUJDREVG", rotation=90, explicit=False)])
    case("key-rotation-zero-explicit",
         [Source("QUJDREVG", rotation=0, explicit=True)])
    case("key-document-like",
         [Source("JVBERi0", content_type="application/pdf",
                 with_rotation=False, with_fields=False)])
    case("key-empty-union", [])
    case("key-multi-order",
         [Source("QUJD"), Source("RVVGRw", "application/pdf"),
          Source("SElJ", rotation=270, explicit=True)])
    case("key-multi-reversed",
         [Source("SElJ", rotation=270, explicit=True), Source("RVVGRw",
         "application/pdf"), Source("QUJD")])
    case("key-long-base64", [Source("QUJDREVG" * 60)])  # 300 chars
    case("key-unicode-content-type",
         [Source("QUJD", content_type="image/日本語")])
    return cases


def _names(objs: list, id_to_name: dict) -> list:
    return [id_to_name[id(x)] for x in objs]


def _run_put(cache: Any, key: str, images: list, media: Any, payload: list,
             source_images: Any, id_to_name: dict, expect: dict) -> dict:
    entry = cache.put(key, images, media, payload, source_images=source_images)
    out = {
        "op": "put",
        "key": key,
        "images": _names(images, id_to_name),
        "source_images": None if source_images is None
        else _names(source_images, id_to_name),
        "media_input": {
            "ids": list(media.ids),
            "media": copy.deepcopy(media.media)
            if media.media is not None else None,
            "expansion": media.expansion,
        },
        "payload": copy.deepcopy(payload),
        "expect": {
            "size": entry.size,
            "salt_hex32": bool(HEX32.match(entry.salt)),
            "cached": key in cache.entries,
            "entries": list(cache.entries.keys()),
            "cache_size": cache.size,
            "returned_images": _names(entry.images, id_to_name),
            "returned_source_images": None if entry.source_images is None
            else _names(entry.source_images, id_to_name),
            "returned_media": copy.deepcopy(entry.media.media),
            "returned_ids": list(entry.media.ids),
            "returned_expansion": entry.media.expansion,
            "returned_payload": copy.deepcopy(entry.payload),
            "input_media_after": copy.deepcopy(media.media)
            if media.media is not None else None,
        },
    }
    expect.update(out["expect"])
    return out


def _run_get(cache: Any, key: str, id_to_name: dict) -> dict:
    entry = cache.get(key)
    hit = entry is not None
    return {
        "op": "get",
        "key": key,
        "expect": {
            "hit": hit,
            "entries": list(cache.entries.keys()),
            "cache_size": cache.size,
            "returned_images": None if not hit
            else _names(entry.images, id_to_name),
        },
    }


def _run_find(cache: Any, key: str) -> dict:
    entry = cache.entries.get(key)  # the backend.py:570 access pattern
    return {
        "op": "find",
        "key": key,
        "expect": {
            "hit": entry is not None,
            "entries": list(cache.entries.keys()),
            "cache_size": cache.size,
        },
    }


def _run_clear(cache: Any) -> dict:
    cache.clear()
    return {
        "op": "clear",
        "expect": {
            "entries": list(cache.entries.keys()),
            "cache_size": cache.size,
        },
    }


def _scenario(mc: Any, name: str, max_bytes: int, max_entries: int,
              bitmap_dims: dict, ops: list) -> dict:
    """Run one scenario against the reference; record ops + expectations.

    ops: list of ("put", key, image_names, source_names|None, media_json,
    payload_json) | ("get", key) | ("find", key) | ("clear",).
    """
    cache = mc.ImageCache(max_bytes=max_bytes, max_entries=max_entries)
    bitmaps = {n: Image.new("RGB", (w, h)) for n, (w, h) in bitmap_dims.items()}
    id_to_name = {id(img): n for n, img in bitmaps.items()}
    recorded = []
    for op in ops:
        if op[0] == "put":
            _, key, names, source_names, media_json, payload_json = op
            images = [bitmaps[n] for n in names]
            source_images = None if source_names is None \
                else [bitmaps[n] for n in source_names]
            media = Media(list(media_json["ids"]),
                          copy.deepcopy(media_json["media"]),
                          media_json["expansion"])
            payload = copy.deepcopy(payload_json)
            recorded.append(_run_put(cache, key, images, media, payload,
                                     source_images, id_to_name, {}))
        elif op[0] == "get":
            recorded.append(_run_get(cache, op[1], id_to_name))
        elif op[0] == "find":
            recorded.append(_run_find(cache, op[1]))
        elif op[0] == "clear":
            recorded.append(_run_clear(cache))
        else:
            raise AssertionError(op[0])
    return {
        "name": name,
        "max_bytes": max_bytes,
        "max_entries": max_entries,
        "bitmaps": {n: list(d) for n, d in bitmap_dims.items()},
        "ops": recorded,
    }


def section_scenarios(mc: Any) -> list:
    A, B, C = (2, 3), (4, 5), (1, 1)  # 18, 60, 3 raw bytes (w*h*3)
    dims = {"a": A, "b": B, "c": C}
    big = 128 * 1024 * 1024
    media_plain = {"ids": [1], "media": {"pixel_values": "PV", "other": 7},
                   "expansion": 2}
    payload_plain = [{"pixel_values": "PV2", "extra": 9}]
    scenarios = []

    scenarios.append(_scenario(mc, "lru-order", big, 2, dims, [
        ("put", "k1", ["a"], None, media_plain, payload_plain),
        ("put", "k2", ["b"], None, media_plain, payload_plain),
        ("get", "k1"),            # hit -> move_to_end: [k2, k1]
        ("find", "k1"),           # hit, no touch: still [k2, k1]
        ("get", "k2"),            # hit -> [k1, k2]
        ("put", "k3", ["a"], None, media_plain, payload_plain),
        # len 2 >= max_entries -> evict front k1: [k2, k3]
        ("put", "k1", ["a"], None, media_plain, payload_plain),
        # k1 was evicted; len 2 >= 2 -> evict k2: [k3, k1]
        ("get", "k2"),            # miss (evicted)
        ("clear",),
    ]))

    scenarios.append(_scenario(mc, "dup-key", big, 8, dims, [
        ("put", "k1", ["a"], None, media_plain, payload_plain),
        ("put", "k1", ["b"], ["a", "b"], media_plain, payload_plain),
        # old k1 popped (18 subtracted), b inserted at the MRU end
        ("get", "k1"),            # hit: the new entry (60)
        ("put", "k1", ["a"], None, media_plain, payload_plain),
    ]))

    scenarios.append(_scenario(mc, "dedup-shared", big, 8, dims, [
        ("put", "k1", ["a", "b"], ["a", "b"], media_plain, payload_plain),
        # fully shared -> each bitmap counted once: 18 + 60
        ("put", "k2", ["a", "b"], ["a", "c"], media_plain, payload_plain),
        # partial sharing -> {a, b, c}: 18 + 60 + 3
        ("put", "k3", ["a"], None, media_plain, payload_plain),
        # source_images None -> resolves to images -> dedup: 18
        ("put", "k4", [], [], media_plain, payload_plain),
        # empty union -> size 0
    ]))

    scenarios.append(_scenario(mc, "cap-bytes", 40, 8, dims, [
        ("put", "k1", ["a"], None, media_plain, payload_plain),  # 18
        ("put", "k2", ["a"], None, media_plain, payload_plain),  # 36 <= 40
        ("put", "k3", ["a"], None, media_plain, payload_plain),
        # 36 + 18 > 40 -> evict k1: [k2, k3] 36
        ("put", "k4", ["b"], None, media_plain, payload_plain),
        # 60 > 40 -> oversized: returned, NOT cached
    ]))

    scenarios.append(_scenario(mc, "cap-strict-eq", 36, 8, dims, [
        ("put", "k1", ["a"], None, media_plain, payload_plain),  # 18
        ("put", "k2", ["a"], None, media_plain, payload_plain),
        # 18 + 18 == 36, strict > -> cached: [k1, k2]
        ("put", "k3", ["a"], None, media_plain, payload_plain),
        # 36 + 18 > 36 -> evict k1 -> 18 + 18 == 36 -> [k2, k3]
    ]))

    scenarios.append(_scenario(mc, "zero-cap", 0, 8, dims, [
        ("put", "k1", [], None, media_plain, payload_plain),
        # size 0 > 0 false -> cached (the empty-entry edge)
        ("put", "k2", ["a"], None, media_plain, payload_plain),
        # 18 > 0 -> oversized, not cached
    ]))

    scenarios.append(_scenario(mc, "replace-on", big, 8, dims, [
        ("put", "k1", ["a"], None, media_plain, payload_plain),
        # both sides carry pixel_values -> the entry media swaps in
        # payload[0]'s value; ids/expansion/other keys kept; the input
        # media dict is NOT mutated (copy.copy at 85).
    ]))

    scenarios.append(_scenario(mc, "replace-gates", big, 8, dims, [
        ("put", "k1", ["a"], None,
         {"ids": [1], "media": {}, "expansion": 0}, payload_plain),
        # media.media {} falsy -> no swap
        ("put", "k2", ["b"], None, media_plain,
         [{"pixel_values": "P1"}, {"pixel_values": "P2"}]),
        # len(payload) != 1 -> no swap
        ("put", "k3", ["c"], None,
         {"ids": [1], "media": {"other": 7}, "expansion": 0},
         [{"extra": 9}]),
        # neither side carries the key -> no swap
        ("put", "k4", ["a"], None,
         {"ids": [1], "media": {"pixel_values": "OLD"}, "expansion": 0},
         [{"extra": 9}]),
        # only media side carries it -> no swap
    ]))

    scenarios.append(_scenario(mc, "clear-reset", big, 8, dims, [
        ("put", "k1", ["a"], None, media_plain, payload_plain),
        ("put", "k2", ["b"], None, media_plain, payload_plain),
        ("clear",),
        ("get", "k1"),            # miss after clear
    ]))
    return scenarios


def section_format(mc: Any) -> dict:
    namespaces = [mc.ImageCache().namespace for _ in range(3)]
    cache = mc.ImageCache()
    img = Image.new("RGB", (1, 1))
    salts = []
    for i in range(20):
        entry = cache.put(f"k{i}", [img], Media([1], {"pixel_values": "PV"}, 0),
                          [{"pixel_values": "PV"}])
        salts.append(entry.salt)
    return {
        "hex32_pattern": HEX32.pattern,
        "namespace_instances": len(namespaces),
        "namespace_all_hex32": all(HEX32.match(n) for n in namespaces),
        "namespace_unique": len(set(namespaces)) == len(namespaces),
        "salt_entries": len(salts),
        "salt_all_hex32": all(HEX32.match(s) for s in salts),
        "salt_unique": len(set(salts)) == len(salts),
    }


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="/tmp/clairic-ref/clairic_runtime")
    ap.add_argument("--out", default=str(GOLDENS / "media-cache.json"))
    args = ap.parse_args()
    ref_dir = Path(args.ref)
    if not ref_dir.is_dir():
        print(f"ref dir missing: {ref_dir}", file=sys.stderr)
        return 2
    mc = load_ref(ref_dir)
    golden = {
        "meta": {
            "module": "clairic_runtime/media_cache.py",
            "ref_sha256": sha256_file(ref_dir / "media_cache.py"),
            "python": platform.python_version(),
            "pillow": PIL.__version__,
            "notes": "stdlib-only reference (no torch locally): the tensor "
                     "walk (69-73) never fires, every recorded size is the "
                     "retained-image width*height*3 formula - the port's "
                     "documented domain. Source/Media are duck-type stubs "
                     "mirroring the reference's getattr/attribute reads "
                     "(including the attribute-absent ClairDocument shape). "
                     "Bitmap identity is by name (the shared_ptr mapping); "
                     "put with media.media None raises AttributeError in "
                     "the reference (out of domain - header contract, never "
                     "goldens). Salt/namespace are opaque uuid4().hex "
                     "strings - format + uniqueness only.",
        },
        "key": section_key(mc),
        "scenarios": section_scenarios(mc),
        "format": section_format(mc),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=1) + "\n")
    counts = {k: (len(v) if isinstance(v, list) else 1)
              for k, v in golden.items()}
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    print("sections:", json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())