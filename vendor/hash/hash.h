#pragma once

// C++ wrapper for the vendored hash functions (sha256, xxhash, rotate-bits).
// This file is part of paladin and is MIT licensed; see /LICENSE. The
// sub-vendored implementations keep their own licenses under vendor/hash/.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

// returns the raw SHA-256 digest
std::array<uint8_t, 32> hash_sha256(const void * data, size_t len);

// returns the SHA-256 digest as a lowercase hex string
std::string hash_sha256_hex(const void * data, size_t len);
