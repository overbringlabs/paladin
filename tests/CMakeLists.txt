find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()


if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-parser.cpp LABEL behavior LINK llama)
    llama_build_and_test(test-grammar-integration.cpp LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp LABEL behavior LINK llama)
    llama_build(test-gbnf-validator.cpp LINK llama)
    llama_build_and_test(test-json-schema-to-grammar.cpp LABEL behavior)
    llama_build_and_test(test-json-schema.cpp LABEL behavior)
    llama_build_and_test(test-chat-template.cpp LABEL behavior)
    llama_build_and_test(test-jinja.cpp LABEL behavior)
    llama_build_and_test(test-log.cpp LABEL behavior)
    llama_build_and_test(test-arg-parser.cpp LABEL behavior)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-source-dates.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/source-dates.json)
    target_include_directories(test-source-dates PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-source-dates PRIVATE server-context)
    llama_build_and_test(test-source-rows.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/source-rows.json)
    target_include_directories(test-source-rows PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-source-rows PRIVATE server-context)
    llama_build_and_test(test-html-rows.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/html-rows.json)
    target_include_directories(test-html-rows PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-html-rows PRIVATE server-context)
    llama_build_and_test(test-table-rows.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/table-rows.json)
    target_include_directories(test-table-rows PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-table-rows PRIVATE server-context)
    llama_build_and_test(test-printed-temporal.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/printed-temporal.json)
    target_include_directories(test-printed-temporal PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-printed-temporal PRIVATE server-context)
    llama_build_and_test(test-printed-numbers.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/printed-numbers.json)
    target_include_directories(test-printed-numbers PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-printed-numbers PRIVATE server-context)
    llama_build_and_test(test-unicode-classes.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/unicode-classes.json)
    target_include_directories(test-unicode-classes PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-unicode-classes PRIVATE server-context)
    llama_build_and_test(test-image-rows-selection.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/image-rows-selection.json)
    target_include_directories(test-image-rows-selection PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-rows-selection PRIVATE server-context)
    llama_build_and_test(test-image-table-rows.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/image-table-rows.json)
    target_include_directories(test-image-table-rows PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-table-rows PRIVATE server-context)
    llama_build_and_test(test-image-party-names.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/image-party-names.json)
    target_include_directories(test-image-party-names PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-party-names PRIVATE server-context)
    llama_build_and_test(test-image-ragged-rows.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/image-ragged-rows.json)
    target_include_directories(test-image-ragged-rows PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-ragged-rows PRIVATE server-context)
    llama_build_and_test(test-image-identifier.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/image-identifier.json)
    target_include_directories(test-image-identifier PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-identifier PRIVATE server-context)
    llama_build_and_test(test-image-focus.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/image-focus.json)
    target_include_directories(test-image-focus PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-focus PRIVATE server-context)
    llama_build_and_test(test-orientation.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/vision-pipeline.json)
    target_include_directories(test-orientation PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-orientation PRIVATE server-context)
    llama_build_and_test(test-media-cache.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/media-cache.json)
    target_include_directories(test-media-cache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-media-cache PRIVATE server-context)
    llama_build_and_test(test-documents.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/documents.json)
    target_include_directories(test-documents PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-documents PRIVATE server-context)
    llama_build_and_test(test-pdf-number-focus.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/pdf-number-focus.json)
    target_include_directories(test-pdf-number-focus PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-pdf-number-focus PRIVATE server-context)
    llama_build_and_test(test-image-financial-lines.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/image-financial-lines.json)
    target_include_directories(test-image-financial-lines PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-financial-lines PRIVATE server-context)
    llama_build_and_test(test-image-rows-reconciliation.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/image-rows-reconciliation.json)
    target_include_directories(test-image-rows-reconciliation PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-image-rows-reconciliation PRIVATE server-context)
    llama_build_and_test(test-ar-schema.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/ar-schema.json)
    target_include_directories(test-ar-schema PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-ar-schema PRIVATE server-context)
    llama_build_and_test(test-row-omission.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/row-omission.json)
    target_include_directories(test-row-omission PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-row-omission PRIVATE server-context)
    llama_build_and_test(test-source-sums.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/source-sums.json)
    target_include_directories(test-source-sums PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-source-sums PRIVATE server-context)
    llama_build_and_test(test-grounding.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/grounding.json)
    target_include_directories(test-grounding PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-grounding PRIVATE server-context)
    llama_build_and_test(test-receipt-totals.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/receipt-totals.json)
    target_include_directories(test-receipt-totals PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-receipt-totals PRIVATE server-context)
    llama_build_and_test(test-server-executor.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/server-executor.json)
    target_include_directories(test-server-executor PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-executor PRIVATE server-context)
    llama_build_and_test(test-server-extraction-generative.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/server-extraction-generative.json)
    target_include_directories(test-server-extraction-generative PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-extraction-generative PRIVATE server-context)
    llama_build_and_test(test-server-extraction-media.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/server-extraction-media.json)
    target_include_directories(test-server-extraction-media PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-extraction-media PRIVATE server-context)
    # the integration battery is registered only when its source exists, so a
    # tree without it still configures green
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test-server-extraction-integration.cpp)
        llama_build_and_test(test-server-extraction-integration.cpp LABEL behavior
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/server-extraction-integration.json)
        target_include_directories(test-server-extraction-integration PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
        target_link_libraries(test-server-extraction-integration PRIVATE server-context)
    endif()
    llama_build_and_test(test-server-extraction-view-chain.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/server-extraction-view-chain.json
             ${PROJECT_SOURCE_DIR}/models/ggml-vocab-clairic.gguf)
    target_include_directories(test-server-extraction-view-chain PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-extraction-view-chain PRIVATE server-context)
    llama_build_and_test(test-generative-decode.cpp LABEL behavior
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/heuristics/generative-decode.json
             ${PROJECT_SOURCE_DIR}/models/ggml-vocab-clairic.gguf)
    target_include_directories(test-generative-decode PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-generative-decode PRIVATE server-context)
    # model-backed smoke: build-only, never registered with ctest (multi-GiB
    # GGUF); manual run per the file header (C-01 GPU discipline applies)
    llama_build(test-generative-decode-smoke.cpp LINK server-context)
    target_include_directories(test-generative-decode-smoke PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_include_directories(test-generative-decode-smoke PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # L3 doc cache: pure-CPU unit test (key exactness, LRU, budget, guards)
    llama_build_and_test(test-doccache.cpp LABEL behavior
        LINK server-context)
    target_include_directories(test-doccache PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_include_directories(test-doccache PRIVATE ${PROJECT_SOURCE_DIR}/tools/mtmd)
    target_include_directories(test-doccache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # D2 step 1 thread-safety probe: build-only, manual run on the
    # multi-GiB GGUF; never registered with ctest
    llama_build(test-thread-safety-probe.cpp)
    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp LABEL behavior WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
    llama_build_and_test(test-opt.cpp LABEL "main behavior backend" LINK ggml)
endif()




llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)


llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# Generic upstream MTMD/audio/video tests are not part of clairic-flash.


# S12a vision front-end batteries (golden replay; fixtures under fixtures/vision/,
# regenerators tests/heuristics/gen_vision_{pdf,media,pipeline}.py — run in that
# order against the clairic_runtime oracle tree)
llama_build_and_test(test-vision-pdf.cpp  LABEL behavior  LINK mtmd llama-common vendor::hash
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/vision-pdf.json)
llama_build_and_test(test-vision-media.cpp  LABEL behavior  LINK mtmd llama-common vendor::hash
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/vision-media.json)
llama_build_and_test(test-vision-pipeline.cpp  LABEL behavior  LINK mtmd llama-common vendor::hash
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/goldens/vision-pipeline.json)


# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()
