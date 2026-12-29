#include "server-regex-vm.h"

#include "server-unicode-classes.h"

#include <optional>
#include <string>

namespace server_regex_vm {

// ---------------------------------------------------------------------------
// UTF-8 decode (lenient, the server-printed-temporal pattern: a truncated
// sequence emits its raw bytes as codepoints - the reference corpus is
// validated upstream).
// ---------------------------------------------------------------------------

u32s utf8_decode(std::string_view s) {
    u32s out;
    out.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        const unsigned char c0 = static_cast<unsigned char>(s[pos]);
        uint32_t cp = c0;
        size_t len = 1;
        if ((c0 & 0xE0) == 0xC0) {
            cp = c0 & 0x1F;
            len = 2;
        } else if ((c0 & 0xF0) == 0xE0) {
            cp = c0 & 0x0F;
            len = 3;
        } else if ((c0 & 0xF8) == 0xF0) {
            cp = c0 & 0x07;
            len = 4;
        }
        if (pos + len > s.size()) {
            out += static_cast<u32>(c0);
            ++pos;
            continue;
        }
        for (size_t k = 1; k < len; ++k) {
            cp = (cp << 6) | (static_cast<unsigned char>(s[pos + k]) & 0x3F);
        }
        out += static_cast<u32>(cp);
        pos += len;
    }
    return out;
}

u32 ascii_lower_cp(u32 cp) {
    return (cp >= 'A' && cp <= 'Z') ? static_cast<u32>(cp - 'A' + 'a') : cp;
}

bool is_py_space(u32 cp) {
    return unicode_classes::uc_space(cp);
}

std::string utf8_encode(u32sv s) {
    std::string out;
    out.reserve(s.size());
    for (u32 cp : s) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    return out;
}

bool vm_run(const prog & code, size_t pc, size_t pos, u32sv s, size_t & end_out) {
    std::vector<std::pair<size_t, size_t>> choices;  // (pc, pos)
    const size_t n = s.size();
    while (true) {
        const vm_node & in = code[pc];
        switch (in.kind) {
        case vm_node::MATCH:
            end_out = pos;
            return true;
        case vm_node::LIT: {
            const size_t len = in.lit.size();
            if (pos + len > n) {
                goto fail;
            }
            size_t k = 0;
            for (; k < len; ++k) {
                u32 got = s[pos + k];
                if (in.ci) {
                    got = ascii_lower_cp(got);
                }
                if (got != in.lit[k]) {
                    break;
                }
            }
            if (k < len) {
                goto fail;
            }
            pos += len;
            pc += 1;
            continue;
        }
        case vm_node::SPLIT:
            choices.push_back({in.b, pos});
            pc = in.a;
            continue;
        case vm_node::JMP:
            pc = in.a;
            continue;
        case vm_node::SPACE1:
            if (!(pos < n && is_py_space(s[pos]))) {
                goto fail;
            }
            ++pos;
            pc += 1;
            continue;
        case vm_node::SPACESTAR:
            // greedy with backtracking: each consumed char records the exit.
            while (pos < n && is_py_space(s[pos])) {
                choices.push_back({pc + 1, pos});
                ++pos;
            }
            pc += 1;
            continue;
        case vm_node::WORDSTAR:
            while (pos < n && unicode_classes::uc_word(s[pos])) {
                choices.push_back({pc + 1, pos});
                ++pos;
            }
            pc += 1;
            continue;
        case vm_node::CPSTAR: {
            // Star of a negated character class ([^...]* in the reference
            // patterns): consume every codepoint outside cps, greedy with
            // backtracking through the recorded exit choices.
            const u32s cls = in.cps;
            while (pos < n) {
                bool member = false;
                for (u32 c : cls) {
                    if (c == s[pos]) {
                        member = true;
                        break;
                    }
                }
                if (member) {
                    break;
                }
                choices.push_back({pc + 1, pos});
                ++pos;
            }
            pc += 1;
            continue;
        }
        case vm_node::CPCLASS: {
            if (!(pos < n)) {
                goto fail;
            }
            bool member = false;
            for (u32 c : in.cps) {
                if (c == s[pos]) {
                    member = true;
                    break;
                }
            }
            if (!member) {
                goto fail;
            }
            ++pos;
            pc += 1;
            continue;
        }
        case vm_node::NOTCLASS:
            if (!(pos < n)) {
                goto fail;
            }
            for (u32 c : in.cps) {
                if (c == s[pos]) {
                    goto fail;
                }
            }
            ++pos;
            pc += 1;
            continue;
        case vm_node::BB:
        case vm_node::BA: {
            const bool w_prev = pos > 0 && unicode_classes::uc_word(s[pos - 1]);
            const bool w_cur = pos < n && unicode_classes::uc_word(s[pos]);
            if (w_prev == w_cur) {
                goto fail;
            }
            pc += 1;
            continue;
        }
        case vm_node::ANCHOR_S:
            if (pos != 0) {
                goto fail;
            }
            pc += 1;
            continue;
        case vm_node::ANCHOR_E:
            // Python $ (no MULTILINE): end, or just before a final newline.
            if (!(pos == n || (pos + 1 == n && s[pos] == U'\n'))) {
                goto fail;
            }
            pc += 1;
            continue;
        case vm_node::BEHIND:
            if (!(pos > 0)) {
                goto fail;
            }
            {
                bool member = false;
                for (u32 c : in.cps) {
                    if (c == s[pos - 1]) {
                        member = true;
                        break;
                    }
                }
                if (!member) {
                    goto fail;
                }
            }
            pc += 1;
            continue;
        }
    fail:
        if (choices.empty()) {
            return false;
        }
        pc = choices.back().first;
        pos = choices.back().second;
        choices.pop_back();
    }
}

std::optional<cp_span> vm_search(const prog & p, u32sv s, size_t from) {
    for (size_t pos = from; pos <= s.size(); ++pos) {
        size_t end = 0;
        if (vm_run(p, 0, pos, s, end)) {
            return cp_span{pos, end};
        }
    }
    return std::nullopt;
}

std::vector<cp_span> vm_finditer(const prog & p, u32sv s) {
    std::vector<cp_span> out;
    size_t from = 0;
    while (from <= s.size()) {
        auto m = vm_search(p, s, from);
        if (!m) {
            break;
        }
        out.push_back(*m);
        from = m->end;
        if (from == m->start) {
            ++from;  // zero-width guard (no pattern here can match empty)
        }
    }
    return out;
}

u32s vm_sub_empty(const prog & p, u32sv s) {
    const auto spans = vm_finditer(p, s);
    u32s out;
    size_t prev = 0;
    for (const auto & sp : spans) {
        out.append(s.substr(prev, sp.start - prev));
        prev = sp.end;
    }
    out.append(s.substr(prev));
    return out;
}
}  // namespace server_regex_vm
