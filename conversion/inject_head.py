#!/usr/bin/env python3
"""Head injection: backbone-only GGUF + clair head weights -> clairic-arch GGUF.

The Xylolabs-style community GGUFs ship the qwen35 backbone without the typed
extraction head (general.architecture = qwen35, zero clair_head/decision
tensors), so paladin's /v1/extraction route answers 501: server-extraction.cpp
gates on the general.architecture string being "clairic". This module rewrites
such a backbone GGUF into a clairic-arch GGUF without touching the backbone:

- every backbone tensor is copied with its original name, file-order shape,
  type and data bytes (the writer reverses dims to file order, so passing the
  reader's arrays back reproduces the tensors byte-for-byte)
- every "<backbone_arch>." KV key is renamed to "clairic." (the C++ loader
  resolves KV keys with the model's arch string, llama-arch.cpp llm_kv())
- general.architecture is set to "clairic"; the head keys are added:
  clairic.decision.block_count / clairic.decision.head_count (from
  clair_head_config.json), clairic.attention.layer_norm_epsilon (the head norm
  eps of the reference conversion, conversion/clairic.py _HEAD_NORM_EPS) and
  clairic.decision.type ("clairic", read by common_get_decision_type)
- the head tensors are packed exactly as the full-checkpoint reconvert path
  packs them (conversion/clairic.py: clairic_pack_head fuses the readouts,
  merges the learned gates into the weights they scale, and multiplies out the
  low-rank slot/lexical products, all in float64 then cast to float32), mapped
  through the CLAIRIC tensor map, and written in the layout src/models/clairic.cpp
  and its graph expect: torch [out, in] order, which the writer reverses into
  the [in, out] file order that ggml_mul_mat contracts over (ne[0] fastest)

- the head's nine pointer tensors (token_norm, span_key, copy_query, copy_gate,
  length_bias) ride along verbatim as F32: the CLAIRIC tensor map does not name
  them, so the names and the file-order shapes are the ones
  src/models/clairic.cpp create_tensor builds (S6's make_pointer_gguf.py
  documented them first; the output is the full-head GGUF, plan D1)

One command, any backbone quant (run from the paladin/ tree root):

    python3 -m conversion.inject_head \
        --backbone /path/to/backbone-only.gguf \
        --head     /path/to/clair_head.safetensors \
        [--head-config /path/to/clair_head_config.json] \
        [--out /path/to/out.gguf]

Defaults: --head-config = clair_head_config.json next to --head;
          --out = <backbone stem>-clairic.gguf next to --backbone.

The other way to a clairic-arch GGUF is the full reconvert: point
convert_hf_to_gguf.py at the HF checkpoint directory (config.json +
clair_head_config.json + the BF16 shards + clair_head.safetensors are
auto-detected by conversion/clairic.py). This module is the head-injection way
for backbone-only files (plan C7/D3); the sidecar path (head loaded alongside
the model at serve time) is not implemented here - it needs loader and server
changes outside the conversion tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_PALADIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PALADIN_ROOT / "gguf-py") not in sys.path:
    sys.path.insert(1, str(_PALADIN_ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf.constants import GGUFValueType  # noqa: E402

# the head norm eps of the reference conversion (conversion/clairic.py)
HEAD_NORM_EPS = 1e-5

# KV keys the loader (src/models/clairic.cpp) and the route read besides the renamed backbone keys
HEAD_KV_TYPE = "decision.type"
HEAD_KV_BLOCK_COUNT = "decision.block_count"
HEAD_KV_HEAD_COUNT = "decision.head_count"
HEAD_KV_NORM_EPS = "attention.layer_norm_epsilon"

# The trained head's pointer tensors: bare top-level F32 names in clair_head.safetensors,
# unpacked and not carried by the CLAIRIC tensor map (gguf-py). (gguf_name, safetensors
# name, file-order shape src/models/clairic.cpp create_tensor builds). First documented
# by S6's make_pointer_gguf.py; 512 = 2 * CLAIRIC_POINTER_WIDTH (256); the 4096 literals
# are this model's n_embd, which inject() already ties to the backbone embedding_length.
POINTER_TENSORS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("decision.token_norm.weight", "token_norm.weight", (4096,)),
    ("decision.token_norm.bias", "token_norm.bias", (4096,)),
    ("decision.span_key.weight", "span_key.weight", (4096, 512)),
    ("decision.span_key.bias", "span_key.bias", (512,)),
    ("decision.copy_query.weight", "copy_query.weight", (4096, 512)),
    ("decision.copy_query.bias", "copy_query.bias", (512,)),
    ("decision.copy_gate.weight", "copy_gate.weight", (4096, 1)),
    ("decision.copy_gate.bias", "copy_gate.bias", (1,)),
    ("decision.length_bias", "length_bias", (64,)),
)


def _import_pack_head():
    """clairic_pack_head from conversion/clairic.py - the single source of truth for the packing."""
    if __package__:
        from .clairic import clairic_pack_head
    else:
        if str(_PALADIN_ROOT) not in sys.path:
            sys.path.insert(0, str(_PALADIN_ROOT))
        from conversion.clairic import clairic_pack_head
    return clairic_pack_head


def _scalar_value(field: Any) -> Any:
    return field.contents()


def _copy_kv(reader: Any, writer: Any, backbone_arch: str) -> tuple[int, int]:
    """Rename the backbone arch prefix to clairic and copy every other KV entry as-is."""
    n_renamed = n_copied = 0
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue  # the writer emits these itself
        if key.startswith(backbone_arch + "."):
            key = "clairic." + key[len(backbone_arch) + 1:]
            n_renamed += 1
        else:
            n_copied += 1
        val = _scalar_value(field)
        types = [t.name for t in field.types]
        if types[0] == "STRING":
            writer.add_key_value(key, val, GGUFValueType.STRING)
        elif types[0] == "ARRAY":
            writer.add_key_value(key, val, GGUFValueType.ARRAY, sub_type=GGUFValueType[types[-1]])
        else:
            writer.add_key_value(key, val, GGUFValueType[types[0]])
    return n_renamed, n_copied


def _pack_head(state: dict[str, Any], tmap: Any) -> dict[str, Any]:
    """Pack + map the head weights the way ClairicModel.get_tensors/modify_tensors do."""
    import numpy as np
    clairic_pack_head = _import_pack_head()

    packed: dict[str, Any] = {}
    for name, data in clairic_pack_head(state):
        data = data.float()
        full = "clair_head." + name

        # nn.MultiheadAttention keeps q, k, v in one tensor (ClairicModel.modify_tensors)
        chunks = None
        for suffix in ("weight", "bias"):
            if full.endswith(".in_proj_" + suffix):
                prefix = full[:-len("in_proj_" + suffix)]
                chunks = [(prefix + x + "." + suffix, part) for x, part in zip("qkv", data.chunk(3, dim=0))]
                break

        for mapped_name, tensor in (chunks or [(full, data)]):
            gguf_name = tmap.get_name(mapped_name, try_suffixes=(".weight", ".bias"))
            if gguf_name is None:
                raise ValueError(f"the CLAIRIC tensor map has no entry for {mapped_name!r}")
            if gguf_name in packed:
                raise ValueError(f"duplicate head tensor {gguf_name!r}")
            packed[gguf_name] = np.ascontiguousarray(tensor.numpy())
    return packed


def _pack_pointers(state: dict[str, Any], packed: dict[str, Any]) -> dict[str, Any]:
    """The head's pointer tensors verbatim: F32 torch arrays in [out, in] order, no packing.

    The writer's dim reversal turns them into the file-order shapes the loader builds
    (src/models/clairic.cpp create_tensor); the literal shapes are S6's make_pointer_gguf.py
    table, cross-checked here against the tensors actually in the head file.
    """
    import numpy as np

    pointers: dict[str, Any] = {}
    for gguf_name, st_name, want_shape in POINTER_TENSORS:
        if st_name not in state:
            raise ValueError(f"the head file has no {st_name!r} pointer tensor")
        if gguf_name in packed:
            raise ValueError(f"pointer tensor {gguf_name!r} collides with a packed head tensor")
        t = state[st_name]
        torch_shape = tuple(int(x) for x in t.shape)
        file_shape = tuple(reversed(torch_shape))
        if file_shape != want_shape:
            raise ValueError(f"{st_name!r} torch shape {torch_shape} -> file order {file_shape}, loader expects {want_shape}")
        pointers[gguf_name] = np.ascontiguousarray(t.float().numpy())
    return pointers


def _expected_head_shapes(packed: dict[str, Any], n_embd: int, route_layers: int, route_heads: int) -> dict[str, tuple[int, ...]]:
    """The file-order shapes src/models/clairic.cpp create_tensor expects, derived from the packed tensors."""

    n_embd_h = packed["decision.proj_memory.weight"].shape[0]
    n_ff_h   = packed["dec.blk.0.ffn_up.weight"].shape[0]
    n_kind   = packed["token_types.weight"].shape[0]
    n_slot = packed["decision.slot.weight"].shape[0]
    n_readout = packed["decision.readout.weight"].shape[0]

    if n_embd_h % route_heads != 0:
        raise ValueError(f"route_width {n_embd_h} is not divisible by route_heads {route_heads}")
    if n_kind < 10:
        raise ValueError(f"the kind embedding has {n_kind} rows, the head reads at least 10 kinds")

    expected: dict[str, tuple[int, ...]] = {}
    for il in range(route_layers):
        b = f"dec.blk.{il}."
        for part in ("attn_norm", "cross_attn_norm", "ffn_norm"):
            expected[b + part + ".weight"] = (n_embd_h,)
            expected[b + part + ".bias"] = (n_embd_h,)
        for part in ("attn", "cross_attn"):
            for qkv in ("q", "k", "v", "o"):
                expected[b + part + "_" + qkv + ".weight"] = (n_embd_h, n_embd_h)
                expected[b + part + "_" + qkv + ".bias"] = (n_embd_h,)
        expected[b + "ffn_up.weight"] = (n_embd_h, n_ff_h)
        expected[b + "ffn_up.bias"] = (n_ff_h,)
        expected[b + "ffn_down.weight"] = (n_ff_h, n_embd_h)
        expected[b + "ffn_down.bias"] = (n_embd_h,)
    expected["dec.output_norm.weight"] = (n_embd_h,)
    expected["dec.output_norm.bias"] = (n_embd_h,)
    expected["decision.hidden_norm.weight"] = (n_embd,)
    expected["decision.hidden_norm.bias"] = (n_embd,)
    expected["decision.query_norm.weight"] = (n_embd,)
    expected["decision.query_norm.bias"] = (n_embd,)
    expected["decision.proj_memory.weight"] = (n_embd, n_embd_h)
    expected["decision.proj_question.weight"] = (n_embd, n_embd_h)
    expected["token_types.weight"] = (n_embd_h, n_kind)
    expected["decision.route_out.weight"] = (n_embd_h, n_embd)
    expected["decision.route_out.bias"] = (n_embd,)
    expected["decision.readout.weight"] = (n_embd, n_readout)
    expected["decision.readout.bias"] = (n_readout,)
    expected["decision.group_up.weight"] = (packed["decision.group_up.weight"].shape[1], packed["decision.group_up.weight"].shape[0])
    expected["decision.group_up.bias"] = (packed["decision.group_up.bias"].shape[0],)
    expected["decision.slot.weight"] = (n_embd, n_slot)
    expected["decision.slot_residual.weight"] = (n_embd_h, n_slot)
    expected["decision.slot_residual.bias"] = (n_slot,)
    expected["decision.lexical.weight"] = (n_embd, n_slot)

    for gguf_name, _, want_shape in POINTER_TENSORS:
        expected[gguf_name] = want_shape

    missing = set(expected) - set(packed)
    extra = set(packed) - set(expected)
    if missing or extra:
        raise ValueError(f"head tensor set mismatch: missing {sorted(missing)}, unexpected {sorted(extra)}")
    return expected


def inject(backbone_path: Path, head_path: Path, head_config_path: Path, out_path: Path) -> None:
    from safetensors.torch import load_file

    reader = gguf.GGUFReader(str(backbone_path))
    backbone_arch = str(reader.fields["general.architecture"].contents())
    if backbone_arch == "clairic":
        raise ValueError(f"{backbone_path} already declares general.architecture = clairic; injection is for backbone-only GGUFs")

    head_config = json.loads(head_config_path.read_text(encoding="utf-8"))
    route_layers = int(head_config["route_layers"])
    route_heads = int(head_config["route_heads"])

    block_count = int(reader.fields[f"{backbone_arch}.block_count"].contents())
    n_embd = int(reader.fields[f"{backbone_arch}.embedding_length"].contents())
    if "hidden_size" in head_config and int(head_config["hidden_size"]) != n_embd:
        raise ValueError(f"head config hidden_size {head_config['hidden_size']} != backbone embedding_length {n_embd}")
    if route_layers > block_count:
        raise ValueError(f"route_layers {route_layers} > backbone block_count {block_count}")

    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.CLAIRIC, block_count)
    state = load_file(str(head_path))
    packed = _pack_head(state, tmap)
    packed.update(_pack_pointers(state, packed))
    if "route_width" in head_config and packed["decision.proj_memory.weight"].shape[0] != int(head_config["route_width"]):
        raise ValueError(f"head config route_width {head_config['route_width']} != memory_in rows {packed['decision.proj_memory.weight'].shape[0]}")
    expected_shapes = _expected_head_shapes(packed, n_embd, route_layers, route_heads)

    writer = gguf.GGUFWriter(str(out_path), arch="clairic")

    n_renamed, n_copied = _copy_kv(reader, writer, backbone_arch)
    writer.add_key_value(f"clairic.{HEAD_KV_TYPE}", "clairic", GGUFValueType.STRING)
    writer.add_key_value(f"clairic.{HEAD_KV_BLOCK_COUNT}", route_layers, GGUFValueType.UINT32)
    writer.add_key_value(f"clairic.{HEAD_KV_HEAD_COUNT}", route_heads, GGUFValueType.UINT32)
    writer.add_key_value(f"clairic.{HEAD_KV_NORM_EPS}", HEAD_NORM_EPS, GGUFValueType.FLOAT32)

    for t in reader.tensors:
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type if t.tensor_type not in (
            gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16) else None)
    for name in packed:
        writer.add_tensor(name, packed[name])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"injected {len(packed) - len(POINTER_TENSORS)} packed + {len(POINTER_TENSORS)} pointer head tensors "
          f"into {len(reader.tensors)} backbone tensors")
    print(f"KV: {n_renamed} keys renamed {backbone_arch}. -> clairic., {n_copied} keys copied, "
          f"4 head keys added ({HEAD_KV_TYPE}, {HEAD_KV_BLOCK_COUNT}={route_layers}, "
          f"{HEAD_KV_HEAD_COUNT}={route_heads}, {HEAD_KV_NORM_EPS}={HEAD_NORM_EPS})")
    print(f"wrote {out_path} ({out_path.stat().st_size / 2**30:.2f} GiB)")

    _verify(out_path, reader, packed, expected_shapes, backbone_arch)


def _digest(arr: Any) -> bytes:
    h = hashlib.sha256()
    mv = memoryview(arr).cast("B")  # the reader's views are contiguous
    step = 1 << 26
    for i in range(0, mv.nbytes, step):
        h.update(mv[i:i + step])
    return h.digest()

def _verify(out_path: Path, reader: Any, packed: dict[str, Any], expected_shapes: dict[str, tuple[int, ...]],
            backbone_arch: str) -> None:
    """Re-read the output: backbone byte-identical, head shapes as the loader expects, KV renamed."""
    out = gguf.GGUFReader(str(out_path))

    if str(out.fields["general.architecture"].contents()) != "clairic":
        raise ValueError("output general.architecture is not clairic")
    leftover = [k for k in out.fields if k.startswith(backbone_arch + ".")]
    if leftover:
        raise ValueError(f"output still has {backbone_arch}. KV keys: {leftover[:5]}")
    for key in (f"clairic.{HEAD_KV_BLOCK_COUNT}", f"clairic.{HEAD_KV_HEAD_COUNT}", f"clairic.{HEAD_KV_NORM_EPS}", f"clairic.{HEAD_KV_TYPE}"):
        if key not in out.fields:
            raise ValueError(f"output is missing {key}")

    by_name = {t.name: t for t in out.tensors}
    if len(out.tensors) != len(reader.tensors) + len(packed):
        raise ValueError(f"tensor count {len(out.tensors)} != {len(reader.tensors)} backbone + {len(packed)} head")

    for t in reader.tensors:
        o = by_name.get(t.name)
        if o is None:
            raise ValueError(f"backbone tensor {t.name!r} missing from the output")
        if tuple(int(x) for x in o.shape) != tuple(int(x) for x in t.shape) or o.tensor_type != t.tensor_type:
            raise ValueError(f"backbone tensor {t.name!r} shape/type changed: {o.shape} {o.tensor_type} != {t.shape} {t.tensor_type}")
        if _digest(o.data) != _digest(t.data):
            raise ValueError(f"backbone tensor {t.name!r} data differs")

    for name, shape in expected_shapes.items():
        o = by_name.get(name)
        if o is None:
            raise ValueError(f"head tensor {name!r} missing from the output")
        if tuple(int(x) for x in o.shape) != shape:
            raise ValueError(f"head tensor {name!r} has shape {tuple(o.shape)}, the loader expects {shape}")
        if o.tensor_type != gguf.GGMLQuantizationType.F32:
            raise ValueError(f"head tensor {name!r} is {o.tensor_type}, expected F32")

    print(f"verified: {len(reader.tensors)} backbone tensors byte-identical, "
          f"{len(expected_shapes)} head tensors with loader-expected shapes, KV renamed + head keys present")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m conversion.inject_head",
        description="Inject the clair extraction head into a backbone-only GGUF (see the module docstring).",
    )
    ap.add_argument("--backbone", required=True, type=Path, help="backbone-only GGUF (general.architecture != clairic)")
    ap.add_argument("--head", required=True, type=Path, help="clair_head.safetensors from the model repo")
    ap.add_argument("--head-config", type=Path, default=None, help="clair_head_config.json (default: next to --head)")
    ap.add_argument("--out", type=Path, default=None, help="output GGUF (default: <backbone stem>-clairic.gguf next to --backbone)")
    args = ap.parse_args(argv)

    head_config = args.head_config or args.head.parent / "clair_head_config.json"
    if not head_config.is_file():
        ap.error(f"no head config at {head_config}; pass --head-config")
    out = args.out or args.backbone.with_name(args.backbone.stem + "-clairic.gguf")

    inject(args.backbone, args.head, head_config, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())