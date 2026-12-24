# mtmd needs these even when common is not built
add_subdirectory(hash)
add_subdirectory(nlohmann)
add_subdirectory(libwebp)
# pdfium self-gates on linux-x64; vendor::pdfium exists only there
add_subdirectory(pdfium)
add_subdirectory(stb)

# only used by common
if (LLAMA_BUILD_COMMON)
    add_subdirectory(cpp-httplib)
endif()
