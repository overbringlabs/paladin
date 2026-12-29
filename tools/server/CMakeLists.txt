include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by the paladin server

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-extraction.cpp
    server-extraction.h
    server-source-dates.cpp
    server-source-dates.h
    server-source-rows.cpp
    server-source-rows.h
    server-html-rows.cpp
    server-html-rows.h
    server-table-rows.cpp
    server-table-rows.h
    server-image-table-rows.cpp
    server-image-table-rows.h
    server-image-patterns.cpp
    server-image-patterns.h
    server-image-party-names.cpp
    server-image-party-names.h
    server-image-ragged-rows.cpp
    server-image-ragged-rows.h
    server-image-identifier.cpp
    server-image-identifier.h
    server-image-financial-lines.cpp
    server-image-financial-lines.h
    server-printed-temporal.cpp
    server-printed-temporal.h
    server-grounding.cpp
    server-grounding.h
    server-regex-vm.cpp
    server-regex-vm.h
    server-image-rows.cpp
    server-image-rows.h
    server-image-focus.cpp
    server-image-focus.h
    server-orientation.cpp
    server-orientation.h
    server-media-cache.cpp
    server-media-cache.h
    server-documents.cpp
    server-documents.h
    server-pdf-number-focus.cpp
    server-pdf-number-focus.h
    server-ar-schema.cpp
    server-ar-schema.h
    server-row-omission.cpp
    server-row-omission.h
    server-printed-numbers.cpp
    server-printed-numbers.h
    server-identifier-spelling.cpp
    server-identifier-spelling.h
    server-source-sums.cpp
    server-source-sums.h
    server-receipt-totals.cpp
    server-receipt-totals.h
    server-receipt-hybrid-inventory.cpp
    server-receipt-hybrid-inventory.h
    server-unicode-classes.cpp
    server-unicode-classes.h
    server-generative-decode.cpp
    server-generative-decode.h
    server-executor.cpp
    server-executor.h
    server-extraction-generative.cpp
    server-extraction-generative.h
    server-extraction-media.cpp
    server-extraction-media.h
    server-media-decode.h
    server-media-decode.cpp
    server-integration.cpp
    server-integration.h
    server-doccache.cpp
    server-doccache.h
    server-context.cpp
    server-context.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-http.cpp
    server-http.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# paladin executable

set(TARGET paladin)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
