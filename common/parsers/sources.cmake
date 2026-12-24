# Shared chat template machinery. The per-model specialized parsers were pruned: paladin serves a single clairic-flash jinja template, handled by the autoparser.

set(LLAMA_CHAT_PARSERS_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/parsers.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parsers.h
)
