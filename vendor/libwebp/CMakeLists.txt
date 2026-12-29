# vendor::webp — libwebp 1.6.0 DECODE-ONLY subset (BSD-3-Clause; see COPYING/PATENTS).
#
# Provenance (S12a, measured 2026-12-16): https://github.com/webmproject/libwebp
# archive tag v1.6.0. Version pinned to the ORACLE's decoder: the clairic oracle
# venv's Pillow 13.0.0 reports features.version("webp") == 1.6.0 (reference-env probe),
# i.e. the reference rasterizes WebP with libwebp 1.6.0 — vendoring the same
# release keeps decode bit-exact by construction.
#
# Source lists mirror the upstream autotools decode libraries:
#   src/dec/Makefile.am   libwebpdecode.la (all .c)
#   src/dsp/Makefile.am   libwebpdspdecode.la COMMON + sse2 + sse41 + neon subsets
#   src/utils/Makefile.am libwebputilsdecode.la COMMON
#   src/demux/Makefile.am libwebpdemux.la (anim_decode.c demux.c) — WebPAnimDecoder
#   src/mux/Makefile.am   mux read path only (muxread/muxinternal/muxedit) —
#                         demux.c links against WebPMuxCreate & friends;
#                         anim_encode.c is NOT referenced by the demux path.
# Encoder sources (src/enc, enc_*.c, lossless_enc*, cost*, ssim*, bit_writer,
# mux/anim_encode, examples/tests) are deliberately NOT compiled — the reference
# only decodes (Pillow WebP open/verify); paladin never encodes WebP. The
# dsp/enc header chain (lossless.h -> enc/histogram_enc.h -> encode.h) is
# vendored as declarations only. avx2/mips/msa decode subsets are not vendored
# (x86_64 sse2+sse41 and aarch64 neon cover this fork's targets; libwebp
# guarantees bit-identical decode output across CPU paths).
#
# config.h: upstream generates src/webp/config.h via autotools/cmake; the
# sources guard every include with HAVE_CONFIG_H (utils/utils.h:18, dsp/cpu.h).
# We do NOT define HAVE_CONFIG_H — cpu.h then auto-detects the ISA from
# compiler macros (dsp/cpu.h:49 `#if !defined(HAVE_CONFIG_H)`), which is the
# upstream-supported no-config path. The WEBP_HAVE_* defines below are
# belt-and-braces for that auto-detection branch.
#
# Arch dispatch follows the upstream WEBP_HAVE_* guards in src/dsp/dec.c +
# src/dsp/cpu.c: SSE2/SSE41 on x86_64 (SSE2 is baseline there; SSE41 files
# get -msse4.1), NEON on aarch64 (baseline), generic C otherwise.

set(WEBP_DECODE_SOURCES
    # libwebpdecode.la
    src/dec/alpha_dec.c
    src/dec/buffer_dec.c
    src/dec/frame_dec.c
    src/dec/idec_dec.c
    src/dec/io_dec.c
    src/dec/quant_dec.c
    src/dec/tree_dec.c
    src/dec/vp8_dec.c
    src/dec/vp8l_dec.c
    src/dec/webp_dec.c
    # libwebpdspdecode.la COMMON_SOURCES
    src/dsp/alpha_processing.c
    src/dsp/cpu.c
    src/dsp/dec.c
    src/dsp/dec_clip_tables.c
    src/dsp/filters.c
    src/dsp/lossless.c
    src/dsp/rescaler.c
    src/dsp/upsampling.c
    src/dsp/yuv.c
    # libwebputilsdecode.la COMMON_SOURCES
    src/utils/bit_reader_utils.c
    src/utils/color_cache_utils.c
    src/utils/filters_utils.c
    src/utils/huffman_utils.c
    src/utils/palette.c
    src/utils/quant_levels_dec_utils.c
    src/utils/rescaler_utils.c
    src/utils/random_utils.c
    src/utils/thread_utils.c
    src/utils/utils.c
    # libwebpdemux.la + mux read path (WebPAnimDecoder: animated WebP first
    # frame — the reference (Pillow) opens animation via WebPAnimDecoder and
    # exif_transpose/to_pil consume frame 0 composited on the canvas)
    src/demux/anim_decode.c
    src/demux/demux.c
    src/mux/muxread.c
    src/mux/muxinternal.c
    src/mux/muxedit.c)

if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND WEBP_DECODE_SOURCES
        # libwebpdspdecode_sse2.la (SSE2 is compiler-baseline on x86_64)
        src/dsp/alpha_processing_sse2.c
        src/dsp/dec_sse2.c
        src/dsp/filters_sse2.c
        src/dsp/lossless_sse2.c
        src/dsp/rescaler_sse2.c
        src/dsp/upsampling_sse2.c
        src/dsp/yuv_sse2.c)
    set(WEBP_HAVE_SSE2 ON)
    if (CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        list(APPEND WEBP_DECODE_SOURCES
            # libwebpdspdecode_sse41.la
            src/dsp/alpha_processing_sse41.c
            src/dsp/dec_sse41.c
            src/dsp/lossless_sse41.c
            src/dsp/upsampling_sse41.c
            src/dsp/yuv_sse41.c)
        set(WEBP_SSE41_SOURCES
            src/dsp/alpha_processing_sse41.c
            src/dsp/dec_sse41.c
            src/dsp/lossless_sse41.c
            src/dsp/upsampling_sse41.c
            src/dsp/yuv_sse41.c)
        set(WEBP_HAVE_SSE41 ON)
    endif()
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    list(APPEND WEBP_DECODE_SOURCES
        # libwebpdspdecode_neon.la (NEON is compiler-baseline on aarch64)
        src/dsp/alpha_processing_neon.c
        src/dsp/dec_neon.c
        src/dsp/filters_neon.c
        src/dsp/lossless_neon.c
        src/dsp/rescaler_neon.c
        src/dsp/upsampling_neon.c
        src/dsp/yuv_neon.c)
    set(WEBP_HAVE_NEON ON)
endif()

add_library(webp_decode STATIC ${WEBP_DECODE_SOURCES})
add_library(vendor::webp ALIAS webp_decode)

# consumers include via <webp/decode.h> / <webp/demux.h> (include root =
# src/); the library's own sources include root-relative "src/..." paths
# (upstream layout), and src/dsp/lossless.h pulls the header-only enc chain
# (src/enc/histogram_enc.h -> backward_references_enc.h -> src/webp/encode.h);
# vendored as declarations only — no enc .c is compiled or linked.
target_include_directories(webp_decode
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(webp_decode PUBLIC c_std_99)

# static lib linked into shared mtmd → always PIC
set_target_properties(webp_decode PROPERTIES POSITION_INDEPENDENT_CODE ON)

if (WEBP_HAVE_SSE2)
    target_compile_definitions(webp_decode PRIVATE WEBP_HAVE_SSE2)
endif()
if (WEBP_HAVE_SSE41)
    target_compile_definitions(webp_decode PRIVATE WEBP_HAVE_SSE41)
    set_source_files_properties(${WEBP_SSE41_SOURCES} PROPERTIES COMPILE_OPTIONS "-msse4.1")
endif()
if (WEBP_HAVE_NEON)
    target_compile_definitions(webp_decode PRIVATE WEBP_HAVE_NEON)
endif()

# third-party C sources: keep paladin's warning policy off them
if (CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(webp_decode PRIVATE -w)
endif()