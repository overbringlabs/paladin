# mtmd


find_package(Threads REQUIRED)

set(MTMD_CORE_SOURCES
    mtmd.cpp
    mtmd-image.cpp
    mtmd.h
    mtmd-internal.h
    mtmd-helper.cpp
    mtmd-helper-common.h
    mtmd-helper.h
    mtmd-model.cpp
    mtmd-subcontext.cpp
    mtmd-graph.cpp
    mtmd-subcontext.h
    mtmd-impl.h
    mtmd-model.h
    mtmd-graph.h
    # clairic-flash vision front-end — /v1/extraction encode-time media
    mtmd-vision.cpp
    mtmd-vision.h
    mtmd-vision-pdf.cpp
    mtmd-vision-orientation.cpp
    mtmd-vision-focus.cpp
    mtmd-vision-cache.cpp
    mtmd-vision-pixels.cpp
    mtmd-vision-pixels.h
    mtmd-resize.h
)


add_library(mtmd
            ${MTMD_CORE_SOURCES}
            models/models.h
            models/qwen2vl.cpp
            models/qwen3vl.cpp
            )

set_target_properties(mtmd PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${MTMD_CORE_SOURCES}
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

target_link_libraries     (mtmd PUBLIC ggml llama)
target_link_libraries     (mtmd PRIVATE Threads::Threads vendor::hash vendor::stb vendor::webp)

# PDFium is vendored as the oracle-exact shared library on linux-x64 only
# (vendor/pdfium self-gates); elsewhere the PDF translation unit compiles with
# MTMD_NO_PDFIUM and reports the exact reference error string.
if (TARGET vendor::pdfium)
    target_link_libraries(mtmd PRIVATE vendor::pdfium)
else()
    target_compile_definitions(mtmd PRIVATE MTMD_NO_PDFIUM)
endif()
target_include_directories(mtmd PUBLIC  .)
target_compile_features   (mtmd PRIVATE cxx_std_17)

# for M_PI, set here because a unity batch can include <cmath> before the source that needs it
target_compile_definitions(mtmd PRIVATE _USE_MATH_DEFINES)


if (BUILD_SHARED_LIBS)
    set_target_properties     (mtmd PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(mtmd PRIVATE LLAMA_BUILD)
    target_compile_definitions(mtmd PUBLIC  LLAMA_SHARED)

    set_target_properties     (mtmd PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

set(MTMD_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd.h
    ${CMAKE_CURRENT_SOURCE_DIR}/mtmd-helper.h
    )
