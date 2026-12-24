# vendor::pdfium — the oracle-exact PDFium shared library + C surface headers.
#
# Provenance:
#   libpdfium.so copied verbatim from the pypdfium2_raw PyPI package inside the
#   clairic reference environment — the binary that physically produced the
#   parity goldens. PDFIUM_INFO 159.0.8149.0@sourcebuild-toolchained
#   (pypdfium2_raw version.json), 8,271,176 bytes. sha256 enforced below at
#   configure time:
#   c76dc0f7839644bfa7c3e3107a6068df714e339c861bb7d4519907b821d427f9
#   Rationale: release→revision documentation mapping alone is NOT sufficient
#   vendoring authority — same-revision builds with different CI flags can
#   rasterize differently; the golden-producing binary is the authority.
#   Headers: pdfium public/fpdfview.h from main @
#   97b50901002f22dfb9e06cce2509f04ee8f779f3 (fetched 2026-12-16). Every
#   constant/function used by mtmd-vision-pdf.cpp was cross-checked against
#   pypdfium2_raw/bindings.py (generated from the oracle build's own headers,
#   e.g. "./fpdfview.h: 818 FPDF_ANNOT = 0x01" vs main ":826" — values match;
#   line drift recorded, ABI stable for the used surface).
#
# Platform: linux-x64 only (the vendored artifact is that platform's .so).
# Elsewhere vendor::pdfium does not exist; mtmd compiles its PDF translation
# unit with MTMD_NO_PDFIUM and reports the exact reference error string.

if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64"
        AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libpdfium.so)

    set(_pdfium_expected_sha256 "c76dc0f7839644bfa7c3e3107a6068df714e339c861bb7d4519907b821d427f9")
    find_program(PALADIN_SHA256_BIN NAMES sha256sum)
    if (PALADIN_SHA256_BIN)
        execute_process(
            COMMAND ${PALADIN_SHA256_BIN} ${CMAKE_CURRENT_SOURCE_DIR}/libpdfium.so
            OUTPUT_VARIABLE _pdfium_sha_out RESULT_VARIABLE _pdfium_sha_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (NOT _pdfium_sha_rc EQUAL 0)
            message(FATAL_ERROR "vendor/pdfium: sha256sum failed on libpdfium.so")
        endif()
# CMake regex has no {n} interval quantifier — sha256sum output is "<64-hex>  <path>", so the hash is the first 64 chars
string(SUBSTRING "${_pdfium_sha_out}" 0 64 _pdfium_sha)
        if (NOT _pdfium_sha STREQUAL _pdfium_expected_sha256)
            message(FATAL_ERROR
                "vendor/pdfium: libpdfium.so sha256 mismatch!\n"
                "  expected: ${_pdfium_expected_sha256}\n"
                "  actual:   ${_pdfium_sha}\n"
                "The oracle-exact binary is the rasterization authority (oracle provenance); "
                "do not substitute a same-revision rebuild.")
        endif()
    else()
        message(STATUS "vendor/pdfium: no sha256 tool found; skipping identity check")
    endif()

    add_library(pdfium SHARED IMPORTED GLOBAL)
    set_target_properties(pdfium PROPERTIES
        IMPORTED_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}/libpdfium.so)
    add_library(vendor::pdfium ALIAS pdfium)
    target_include_directories(pdfium INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/libpdfium.so
            DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()