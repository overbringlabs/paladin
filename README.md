# paladin

A standalone runtime for [Cloudflare's clairic-flash](https://huggingface.co/Cloudflare/clairic-flash):
a pruned [llama.cpp](https://github.com/ggml-org/llama.cpp) variant that loads
[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) quantizations and serves the full
`/v1/extraction` API natively — single binary, CUDA + Vulkan + CPU, multi-slot, no Python.

clairic-flash is a 9B System One **extraction** model
([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) open weights): given a
document state, a JSON field schema, and optional images/PDFs, it returns per-field typed
answers with confidences. The reference runtime is Python; paladin implements the same wire
contract against GGUF artifacts — the typed extraction head, the generative AR path, and
image/document/PDF media serving. Upstream llama.cpp support
([PR #33729](https://github.com/ggml-org/llama.cpp/pull/33729)) is text-only and
still pending; this is the full-media runtime available today.

## Build

Prerequisites: [CMake](https://cmake.org/) ≥ 3.14, a C++17 compiler, `python3` (tests +
conversion). Optional: [CUDA toolkit](https://developer.nvidia.com/cuda-toolkit) for
`-dev CUDA*`, [Vulkan SDK](https://vulkan.lunarg.com/) + loader for `-dev Vulkan*`.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DGGML_VULKAN=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build -j
ctest --test-dir build          # 68 tests; run serial — the definitive gate
```

The build produces `build/bin/paladin` (server + CLI) and `build/bin/llama-quantize`.

**PDF support** comes from vendored PDFium shared libraries — `vendor/pdfium/libpdfium.so`
(linux-x64) and `vendor/pdfium/libpdfium-aarch64.so` (linux-arm64), both copied verbatim
from the same `pypdfium2` 5.15.2 release (PDFIUM_INFO 159.0.8149.0) the reference runtime
uses, so the renderer matches it byte for byte. Both files are git-tracked — the
`.gitignore` `*.so` rule deliberately does not ignore them — so a normal clone builds
with PDF support and no wheel is needed. Each file's sha256 is enforced at configure
time, and on the supported platforms a missing file is a hard configure error: without
it `mtmd` would compile with `MTMD_NO_PDFIUM` and document requests would fail while
the build and the suite stay green. Other platforms (macOS, etc.) keep the
`MTMD_NO_PDFIUM` path by design and answer document requests with an explicit
"PDF support is not available on this platform" message.

## Model artifacts

The extraction route gates on the GGUF architecture string `clairic`. Community GGUFs
([Xylolabs/clairic-flash-GGUF](https://huggingface.co/Xylolabs/clairic-flash-GGUF)) ship
the bare `qwen35` backbone **without the typed head**, and `/v1/extraction` answers 501 for
them. Two ways to get a clairic-arch GGUF (run from the repo root):

**1. Head injection** — graft the extraction head onto any backbone quant:

```bash
python3 -m conversion.inject_head \
    --backbone clairic-flash-Q5_K_M.gguf \
    --head     clair_head.safetensors \
    --head-config clair_head_config.json     # optional, defaults to next to --head
# -> clairic-flash-Q5_K_M-clairic.gguf
```

[`clair_head.safetensors`](https://huggingface.co/Cloudflare/clairic-flash/blob/main/clair_head.safetensors) +
[`clair_head_config.json`](https://huggingface.co/Cloudflare/clairic-flash/blob/main/clair_head_config.json)
come from the [HF model repo](https://huggingface.co/Cloudflare/clairic-flash).

**2. Full reconvert** — from the [HF checkpoint directory](https://huggingface.co/Cloudflare/clairic-flash) (auto-detected):

```bash
python3 convert_hf_to_gguf.py /path/to/Cloudflare/clairic-flash --outtype f16
./build/bin/llama-quantize clairic-flash-f16.gguf clairic-flash-Q5_K_M.gguf Q5_K_M
```

**Vision projector** (required for image/document input):

```bash
python3 convert_hf_to_gguf.py /path/to/Cloudflare/clairic-flash --mmproj --outtype f16
# -> mmproj-clairic-flash-f16.gguf; quantize to Q8_0 with llama-quantize for serving
```

## Serve

```bash
build/bin/paladin -m clairic-flash-Q5_K_M-clairic.gguf \
    --mmproj mmproj-clairic-flash-Q8_0.gguf \
    -dev CUDA0 -ngl 99 --parallel 4 \
    -kvu --kv-unified-per-slot 8192 -b 8192 -ub 8192 \
    --host 127.0.0.1 --port 18941
```

**Flags that must not be shrunk.** Two serve flags govern size failures, and both fail
loudly with a 400 that names the fix — the wire-level media bounds at the end of this
section are the other family. Pick all of them up front:

- `-b` / `-ub` (effective ubatch = `min(-b, -ub)`): the extraction head prompt is ~7.6k
  tokens on a 3-page A4 invoice (≈2k image-pad tokens per page + schema + state), so
  `-b 4096 -ub 4096` answers **400 on any multi-page PDF or 4-image request**. Use
  `-b 8192 -ub 8192` whenever documents or images are in the workload — that is the
  measured media-chain floor.
- `-c` / `--kv-unified-per-slot`: two gates read the served context. The head prompt
  (~7.6k on a 3-page A4 invoice) must fit the per-slot context, and the AR admission gate
  checks the largest per-field prompt (schema + state + document text) against `n_ctx`.
  `--kv-unified-per-slot 4096 -c 16384` (4 slots = 16384 total) is the shape that passed
  the measured 4x 18-field PDF gate — with essentially zero headroom, since the widest
  per-field prompt on that fixture ran ~16k tokens. A wider schema or longer state 400s
  at it, so raise `-c` (or per-slot KV) before the contract grows.

Text-only input (plain text, Markdown, `pdftotext -layout` output in `state`) carries no
image pad run, which is the biggest single contributor to the head prompt — but the same
floors apply when the text itself is long: the ubatch gate counts schema + state + text
regardless of modality, and the state rides in every per-field prompt, so a large
document plus a wide schema 400s ("AR input exceeds the model context") just like a
media chain does. Size `-b`/`-ub` by total head prompt, not by modality.
Pre-converting PDFs to text with `pdftotext -layout` is a legitimate fast path — it
skips the ViT entirely; the trade-off is that typed fields reading visual layout
(tables, stamps, signatures) lose their source.
Wire-level media bounds close the family: ≤ 4 images, ≤ 4 MiB each / ≤ 8 MiB combined,
≤ 4 PDF documents ≤ 4 pages, PNG/JPEG/WebP, aspect ratio < 200 — enforced at the wire
and pinned by boundary fixtures, oversized input is a 400 with the exact limit named,
never a silent truncation.

**Devices.**

- Check enumeration first: `build/bin/paladin --list-devices`.
- **Hybrid-graphics desktops:** Vulkan enumerates the iGPU first and it can crash the
  desktop under load. Pin the discrete GPU's ICD
  ([loader docs](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/loader/README.md)):
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json build/bin/paladin -dev Vulkan0 ...`
- **CPU-only:** use `--device none`. (`-ngl 0` alone keeps weights on CPU but still
  reserves GPU compute buffers.)

**VRAM.** Q5_K_M ≈ 6.7 GB weights + ≈ 0.6 GB mmproj + KV (`--kv-unified-per-slot` ×
slots; 8192×4 doubles the KV of the 4096×4 shape the table below measured, +≈1.7 GiB):
the command above fits a 12 GB card at `--parallel 4`. For co-resident deployments
(embedding/rerank/chat models on the same GPU) use Q4_K_M (≈ 5.4 GB). See the benchmark
table below for measured totals.

### Caches

Two decode caches ship on by default. Both are paladin additions with no
reference-runtime counterpart; both are output-neutral by construction and by gate — the
grammar cache memoizes accept sets (an equivalence probe verifies bitwise-identical
masked logits), the document cache restores exact state bytes (the same snapshot
mechanism a chain already uses between its fields). Answers are byte-identical with
either cache on or off.

- **Grammar accept-set cache.** Constrained AR decode walks a GBNF automaton per output
  token to build the token mask. Recurrent states — digit loops, literal prefixes,
  repeated schema fragments — hit a memo and skip the walk: measured 19.6 → 0.9 ms per
  decode step on an 18-field invoice. `PALADIN_GRAMMAR_CACHE=0` disables;
  `PALADIN_GRAMMAR_CACHE_MB=<n>` overrides the default 256 MB FIFO budget.
- **Cross-request document cache.** A repeat, retry, or second-schema request for a
  document the server has already seen skips the vision encode and the capture prefill
  entirely: prepared rasters and the shared prefix KV are keyed by content hash and
  restored by exact state copy. `PALADIN_DOC_CACHE_MB=<n>` sets the host-RAM budget
  (default 1024 MB; `0` disables).

Measured on an 18-field PDF invoice (4070 SUPER, CUDA): ~88 s before the caches,
~50–56 s with both, same-document repeats at the low end.
`PALADIN_PERF_DUMP=1` logs per-phase timing lines to stderr for deployment tuning.

## Performance — 12 GB desktop GPU, CUDA vs Vulkan

Measured with the release binary on an **RTX 4070 SUPER** (12 GB) across both artifact paths — **Q4_K_M / Q5_K_M** built by
full reconversion from [Cloudflare's safetensors](https://huggingface.co/Cloudflare/clairic-flash)
(`convert_hf_to_gguf.py` + `llama-quantize`), **Q6_K / Q8_0** built from the
[Xylolabs/clairic-flash-GGUF](https://huggingface.co/Xylolabs/clairic-flash-GGUF)
backbone ladder with the typed head injected via `conversion/inject_head.py` — using
`mmproj-clairic-flash-Q8_0`, the 4096-batch serve flags (`--parallel 4 -kvu
--kv-unified-per-slot 4096 -b 4096 -ub 4096` — these fixtures are single-field-schema
text/PDF cases that stay under the floor; multi-page PDF workloads need the 8192 shape
above), and Vulkan pinned to the discrete GPU via
 `VK_ICD_FILENAMES` (the NVIDIA proprietary Vulkan driver on this card — see the
 driver note below). Median of 3 runs, wall-clock per `/v1/extraction` request; VRAM is the
whole card while serving (includes the desktop compositor). The two paths are equivalent
where it matters: all 25 head tensors are byte-identical between them (sha256), as are the
decision KV keys (`decision.type=clairic`, `block_count=2`, `head_count=8`) — injection
grafts the same head onto an untouched backbone:

| quant | backend | invoice (7 fields) | 4 images | 4-page PDF | PDF + images | VRAM |
|---|---|---|---|---|---|---|
| Q4_K_M | CUDA | 3.96 s | 0.14 s | 4.07 s | 2.34 s | 7,870 MiB |
| Q4_K_M | Vulkan | 4.63 s | 0.20 s | 4.69 s | 2.67 s | 7,674 MiB |
| Q5_K_M | CUDA | 4.09 s | 0.15 s | 4.10 s | 2.35 s | 8,486 MiB |
| Q5_K_M | Vulkan | 4.69 s | 0.20 s | 4.72 s | 2.70 s | 8,289 MiB |
| Q6_K | CUDA | 4.25 s | 0.15 s | 4.30 s | 2.25 s | 9,187 MiB |
| Q6_K | Vulkan | 4.75 s | 0.20 s | 4.79 s | 2.50 s | 8,991 MiB |
| Q8_0 | CUDA | 4.07 s | 0.14 s | 3.97 s | 2.31 s | 11,020 MiB |
| Q8_0 | Vulkan | 4.70 s | 0.19 s | 4.66 s | 2.70 s | 10,823 MiB |

- CUDA runs ~13–15% faster than Vulkan on the same card; both backends produce the same
  extractions (the cross-backend parity gate is decision-exact on deterministic fields).
- **Vulkan driver matters.** The Vulkan rows above ran NVIDIA's proprietary driver on
  the same card. On AMD the picture is different: an RX 9060 XT 16 GB (RADV, Mesa 26.1.6)
  runs the 18-field PDF invoice at the production serve shape (Q4_K_M, `--parallel 4`,
  8192 batch, both caches on) in ~90 s fresh and ~80 s for a same-document repeat — and
  the Mesa 25.0.7 → 26.1.6 upgrade alone improved that wall by ~24%. If you serve on AMD,
  pin and report your Mesa version with any numbers you publish.
- Every quant in the ladder fits a 12 GB card at `--parallel 4`; Q8_0 leaves ~1 GB of
  headroom, so it is a solo-tenant choice.
- Head-readout-dominated requests (images, no generative fields) answer in ~0.15 s;
  multi-field invoices with AR text decoding take ~4 s regardless of quant size —
  extraction is head-bound, not memory-bound, at these batch shapes.
- Recommendations: **Q5_K_M** for a 12 GB workstation (the artifact the parity gate ran
  on), **Q4_K_M** for GPU slots shared with other models, **Q8_0** for maximum quality.
  Q4_K_M and below sit in the functional tier of the harness policy (numeric comparisons
  advisory); Q5_K_M/Q8_0 are the value-exact tier.
- The ladder above was measured before the decode caches shipped. The caches
  (see [Caches](#caches)) leave head-readout latency unchanged but cut constrained AR
  decode: an 18-field PDF invoice on this card drops from ~88 s to ~50–56 s, and
  same-document repeats skip the capture prefill.

## Extract

```bash
curl -s http://127.0.0.1:18941/v1/extraction \
    -H 'Content-Type: application/json' -d @request.json
```

A request carries a document `state` (free text), a `fields` schema (per-field `type` +
`instructions`), and optional base64 `images` / `documents`. (`-d @request.json` is curl:
save the JSON below as `request.json` and post the file — extraction bodies are long,
inlining them on the command line is impractical.):

```json
{
  "state": "Invoice for office supplies.",
  "fields": {
    "seller_name":    {"type": "text", "instructions": "The seller's name as printed on the document."},
    "invoice_number": {"type": "text", "instructions": "Extract the invoice number printed on the document."}
  },
  "images": [{ "content_type": "image/png", "base64": "..." }]
}
```

Response shape — verbatim capture from the release binary (CPU backend) for a
full 7-field invoice fixture, three answers shown; values are deterministic
across runs (two independent captures matched bit-for-bit). The same request
takes seconds on a 12 GB GPU, minutes on CPU:

```json
{
  "model": "./models/clairic-flash-Q5_K_M-clairic.gguf",
  "answers": {
    "merchant": {
      "type": "text",
      "value": "Bluepeak Components Ltd",
      "valid": true,
      "complete": true,
      "decoder": "parallel-ar-json-scalar-v1",
      "tokens": 7,
      "raw": "\"Bluepeak Components Ltd\"",
      "span": null,
      "p_null": 2.36201903766352e-10,
      "p_null_method": "ar_first_token_null_probability",
      "confidence": 0.998955319008744,
      "log_probability": -0.00104522705078125,
      "confidence_method": "ar_sequence_probability"
    },
    "date": {
      "type": "date",
      "p_null": 0.004896882408059357,
      "guess": "2026-11-28",
      "confidence": 0.9555962391160712,
      "value": "2026-11-28"
    },
    "subtotal": {
      "type": "number",
      "value": 52.5,
      "valid": true,
      "complete": true,
      "decoder": "parallel-ar-json-scalar-v1",
      "tokens": 5,
      "raw": "52.5",
      "span": null,
      "p_null": 2.415743149583685e-05,
      "p_null_method": "ar_first_token_null_probability",
      "confidence": 0.9628413826745398,
      "log_probability": -0.03786659240722656,
      "confidence_method": "ar_sequence_probability"
    }
  }
}
```

Field types: `text`, `number`, `date`, `boolean`, `list`, `object` (nested children).
Every answer carries `value`/`null`, `confidence`, and `p_null`. Media contract limits,
each pinned by a boundary fixture in
[`tests/fixtures/boundary/cases/`](tests/fixtures/boundary/cases/): ≤ 4 images,
≤ 4 MiB each, ≤ 8 MiB combined, ≤ 4 documents (PDF only, ≤ 4 pages), PNG/JPEG/WebP only
(GIF rejected), pixel budget enforced.

Endpoints: `POST /v1/extraction`, `GET /v1/models`, `GET /v1/health`, `GET /health`, and
`POST /v1/systemone` — an alias for the same extraction handler, so fleet routers that send
Jev-like decision-model traffic to `/v1/systemone` (the mainline llama-server convention) hit
paladin without a translation layer. The wire protocol is the reference extraction API either way.

### Request bounds

Beyond the media limits above, the server rejects oversized or over-nested requests
before doing any work. These are paladin's own hardening limits, not reference
semantics — the Python runtime is a library whose caller is its own problem, while
paladin is a network service. Every one of them is far above what a real contract uses:

| Bound | Limit | Rejected with |
|---|---|---|
| Request body | 32 MiB | 413 |
| JSON nesting depth | 64 levels | 400 |
| Field schema nesting depth | 32 levels | 400 |
| `state` length | 1 MiB | 400 |
| Fields per request | 128 | 400 |
| Per-field `instructions` length | 4 KiB | 400 |
| `max_items` | 2^20 | 400 |
| Queued tasks | 128 | 503 |
| Wait for a free slot | `--timeout` / `-to` (default 3600 s) | 503 |

The queue bound and the wait deadline matter because an extraction chain holds its
slot for its whole duration: **chains serialize on slot 0 by design** (the joint head
reads the whole batch), so `--parallel 4` parallelizes admission and queuing, not GPU
forward passes.

The queue bound counts *tasks*, and a request contributes one chain that expands
into stage tasks while it runs. So the guard binds on wide or long chains and on many
concurrent chains, not on the number of waiting clients: a handful of contracts with
many fields is enough to exceed it, and the next request is refused with 503 rather
than joining a queue that cannot drain in any useful time.

## Tests

- `ctest --test-dir build` — 68 tests: backend ops, the vision pipeline (focus, orientation,
  PDF rasterization), heuristic ports, the extraction batteries (schema, generative, media,
  view-chain, integration) replayed against oracle-generated goldens in
  [`tests/goldens/`](tests/goldens/).
- [`tests/probes/s5_live.py`](tests/probes/s5_live.py) — live probe suite
  (images, financial doc, PDF, state variants, oversized-400).
- [`tests/parity/parity.py`](tests/parity/parity.py) — the full parity harness: seed replay, HTTP
  contract, decode-intra, cross-backend and golden channels against the reference runtime.

## Goldens — what parity was measured against

The batteries in `tests/` replay committed reference data from
[`tests/goldens/`](tests/goldens/) (84 JSON files). That data was generated by the scripts in
[`tests/heuristics/`](tests/heuristics/), which run **Cloudflare's reference Python runtime** —
the [`clairic_runtime`](https://huggingface.co/Cloudflare/clairic-flash/tree/main/clairic_runtime)
package shipped in the [HF model repo](https://huggingface.co/Cloudflare/clairic-flash)
([Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)) — as the oracle:

- each generator imports the reference modules (`backend.py`, the heuristic
  sources, [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), [Pillow](https://python-pillow.org/))
  and records what the oracle produced for the same
  inputs the C++ batteries replay;
- [`tests/goldens/provenance.json`](tests/goldens/provenance.json) pins the oracle's identity — sha256 of every
  reference source file plus the python/PIL/pdfium versions — so each golden is
  traceable to the exact reference build that produced it;
- generators must mirror the production entry path: the view-chain generator
  assigns the cache flag the way `_encode_request` does and captures the
  post-focus rasters the oracle actually encodes. Goldens minted off a stub or
  a shortcut path freeze a misread as truth;
- regenerate with `python3 tests/heuristics/gen_<name>.py --help` inside a
  reference environment (needs `clairic_runtime`, Pillow, pypdfium2).

The parity harness (`tests/parity/parity.py`) layers on top: seed replay, HTTP
contract, decode-intra, cross-backend and golden channels, with a documented
rule that a ground-truth mismatch where paladin and the oracle agree is model
error, not port divergence.

## Built with

paladin was developed agentically with **Qwen3.8-Flash-Next** and **Qwen4-35B-A3B**
running locally on [Basalt](https://basaltllm.com/) — every subsystem (conversion,
vision pipeline, extraction batteries, parity harness) was implemented, reviewed, and
verified against the reference runtime in that loop.

## Provenance & license

- Derived from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, © 2023–2026 The ggml
  authors), pruned to the clairic/qwen35 + clip vision paths; the extraction API follows
  upstream [PR #33729](https://github.com/ggml-org/llama.cpp/pull/33729). See
  [`AUTHORS`](AUTHORS) for the upstream contributor list.
- clairic-flash model © Cloudflare, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) — weights are not distributed here.
- Vendored dependencies ship their license texts in-tree
  ([`vendor/*/LICENSE`](vendor/), [`licenses/`](licenses/)).
- `paladin` is MIT licensed — see [`LICENSE`](LICENSE).
