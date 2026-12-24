# vendor::pdfium — the oracle-exact PDFium shared library + C surface headers.
#
# Provenance:
#   libpdfium.so (linux-x64) copied verbatim from the pypdfium2_raw PyPI
#   package inside the clairic reference environment — the binary that
#   physically produced the parity goldens. PDFIUM_INFO 159.0.8149.0@
#   sourcebuild-toolchained, 8,271,176 bytes. sha256 enforced below at
#   configure time:
#   c76dc0f7839644bfa7c3e3107a6068df714e339c861bb7d4519907b821d427f9
#   libpdfium-aarch64.so (linux-arm64) is the same pypdfium2 release
#   (5.15.2, PDFIUM_INFO 159.0.8149.0@sourcebuild-toolchained per its
#   version.json), aarch64 manylinux wheel, 8,308,952 bytes:
#   4378615ad9710397c96c112611be9018629bbfe38805d91a2663a534b99c28ca
#   Rationale: release→revision documentation mapping alone is NOT sufficient
#   vendoring authority — same-revision builds with different CI flags can
#   rasterize differently; the golden-producing binary lineage is the
#   authority. The aarch64 twin is the same release/build from the same
#   upstream, so rasterization semantics match; goldens were minted on x64
#   and are not claimed bit-exact on arm64.
#   Headers: pdfium public/fpdfview.h from main @
#   97b50901002f22dfb9e06cce2509f04ee8f779f3 (fetched 2026-12-16). Every
#   constant/function used by mtmd-vision-pdf.cpp was cross-checked against
#   pypdfium2_raw/bindings.py (generated from the oracle build's own headers,
#   e.g. "./fpdfview.h: 818 FPDF_ANNOT = 0x01" vs main ":826" — values match;
#   line drift recorded, ABI stable for the used surface).
#
# Platform: linux-x64 and linux-arm64 (the vendored artifacts are those
# platforms' .so). Elsewhere vendor::pdfium does not exist; mtmd compiles
# its PDF translation unit with MTMD_NO_PDFIUM and reports the exact
# reference error string. On the supported platforms the artifact is
# git-tracked and sha256-gated below: if it is missing there, configure
# FAILS — a no-PDF build must never ship silently (the MTMD_NO_PDFIUM path
# would answer "unsupported" with a green suite).

if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(_pdfium_lib "libpdfium.so")
    set(_pdfium_sha256 "c76dc0f7839644bfa7c3e3107a6068df714e339c861bb7d4519907b821d427f9")
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
    set(_pdfium_lib "libpdfium-aarch64.so")
    set(_pdfium_sha256 "4378615ad9710397c96c112611be9018629bbfe38805d91a2663a534b99c28ca")
endif()

if (DEFINED _pdfium_lib)
    if (NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_pdfium_lib})
        message(FATAL_ERROR
            "vendor/pdfium: ${_pdfium_lib} is missing on this platform.\n"
            "The file is git-tracked (the .gitignore *.so rule has an explicit\n"
            "exception for it); a checkout without it is damaged. Re-clone or\n"
            "restore vendor/pdfium/${_pdfium_lib} before building.\n"
            "Without it mtmd would compile MTMD_NO_PDFIUM and every document\n"
            "request would answer the reference \"unsupported\" error while the\n"
            "build and test suite stay green.")
    endif()

    find_program(PALADIN_SHA256_BIN NAMES sha256sum)
    if (PALADIN_SHA256_BIN)
        execute_process(
            COMMAND ${PALADIN_SHA256_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/${_pdfium_lib}
            OUTPUT_VARIABLE _pdfium_sha_out RESULT_VARIABLE _pdfium_sha_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (NOT _pdfium_sha_rc EQUAL 0)
            message(FATAL_ERROR "vendor/pdfium: sha256sum failed on ${_pdfium_lib}")
        endif()
# CMake regex has no {n} interval quantifier — sha256sum output is "<64-hex>  <path>", so the hash is the first 64 chars
        string(SUBSTRING "${_pdfium_sha_out}" 0 64 _pdfium_sha)
        if (NOT _pdfium_sha STREQUAL _pdfium_sha256)
            message(FATAL_ERROR
                "vendor/pdfium: ${_pdfium_lib} sha256 mismatch!\n"
                "  expected: ${_pdfium_sha256}\n"
                "  actual:   ${_pdfium_sha}\n"
                "The oracle-exact binary is the rasterization authority (oracle provenance); "
                "do not substitute a same-revision rebuild.")
        endif()
    else()
        message(STATUS "vendor/pdfium: no sha256 tool found; skipping identity check")
    endif()

    add_library(pdfium SHARED IMPORTED GLOBAL)
    set_target_properties(pdfium PROPERTIES
        IMPORTED_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}/${_pdfium_lib})
    add_library(vendor::pdfium ALIAS pdfium)
    target_include_directories(pdfium INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/${_pdfium_lib}
            DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
    message(STATUS
        "vendor/pdfium: no vendored artifact for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}; "
        "mtmd will compile MTMD_NO_PDFIUM and document requests will answer the "
        "reference \"unsupported\" error")
endif()