include("ggml/cmake/common.cmake")

function(llama_add_compile_flags)
    if (LLAMA_FATAL_WARNINGS)
        if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
            # Apply directly instead of appending to C_FLAGS/CXX_FLAGS: those
            # are only consumed inside the LLAMA_ALL_WARNINGS block below, so
            # with all-warnings off the -Werror was silently dropped while MSVC
            # still got its /WX.
            add_compile_options(-Werror)
        elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            add_compile_options(/WX)
        endif()
    endif()

    if (LLAMA_ALL_WARNINGS)
        if (NOT MSVC)
            list(APPEND C_FLAGS -Wshadow -Wstrict-prototypes -Wpointer-arith -Wmissing-prototypes
                                -Werror=implicit-int -Werror=implicit-function-declaration)

            list(APPEND CXX_FLAGS -Wmissing-declarations -Wmissing-noreturn)

            list(APPEND WARNING_FLAGS -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function)

            list(APPEND C_FLAGS   ${WARNING_FLAGS})
            list(APPEND CXX_FLAGS ${WARNING_FLAGS})

            ggml_get_flags(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})

            add_compile_options("$<$<COMPILE_LANGUAGE:C>:${C_FLAGS};${GF_C_FLAGS}>"
                                "$<$<COMPILE_LANGUAGE:CXX>:${CXX_FLAGS};${GF_CXX_FLAGS}>")
        else()
            # todo : msvc
            set(C_FLAGS   "" PARENT_SCOPE)
            set(CXX_FLAGS "" PARENT_SCOPE)
        endif()
    endif()

    if (NOT MSVC)
        # TSan, ASan and UBSan are not freely combinable: GCC/Clang reject
        # thread+address outright, so an independent if per option let a build
        # ask for both and either fail late or silently drop one.
        set(LLAMA_SANITIZER_NAMES "")
        foreach (LLAMA_SANITIZER_NAME THREAD ADDRESS UNDEFINED)
            if (LLAMA_SANITIZE_${LLAMA_SANITIZER_NAME})
                list(APPEND LLAMA_SANITIZER_NAMES ${LLAMA_SANITIZER_NAME})
            endif()
        endforeach()
        list(LENGTH LLAMA_SANITIZER_NAMES LLAMA_SANITIZER_COUNT)
        if (LLAMA_SANITIZER_COUNT GREATER 1)
            list(JOIN LLAMA_SANITIZER_NAMES ", " LLAMA_SANITIZER_LIST)
            message(FATAL_ERROR
                "Only one sanitizer can be enabled at a time, got: ${LLAMA_SANITIZER_LIST}")
        endif()

        if (LLAMA_SANITIZE_THREAD)
            message(STATUS "Using -fsanitize=thread")

            add_compile_options(-fsanitize=thread)
            link_libraries     (-fsanitize=thread)
        endif()

        if (LLAMA_SANITIZE_ADDRESS)
            message(STATUS "Using -fsanitize=address")

            add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
            link_libraries     (-fsanitize=address)
        endif()

        if (LLAMA_SANITIZE_UNDEFINED)
            message(STATUS "Using -fsanitize=undefined")

            add_compile_options(-fsanitize=undefined)
            link_libraries     (-fsanitize=undefined)
        endif()
    endif()
endfunction()
