#pragma once

// Shared backtracking regex VM for the D7 ph1 heuristic modules - extracted
// verbatim from server-grounding.cpp extracted as behavior-identical code
// move; the grounding golden battery gates it). Python-faithful \b (uc_word),
// \s (uc_space), $ (end-or-final-newline) and lookbehind semantics over the
// codepoint domain: UTF-8 input decodes once, spans are codepoint offsets
// (Python slice semantics). Unicode classes come from the generated
// server-unicode-classes utility.
//
// Programs are static: build with pb (Thompson-style chaining - every
// fragment ends in a JMP the parent patches; finish() normalizes the entry
// fragment to node 0 so vm_run always starts at pc 0), then vm_search /
// vm_finditer / vm_sub_empty mirror re.search / finditer / sub.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace server_regex_vm {

using u32 = char32_t;
using u32s = std::u32string;
using u32sv = std::u32string_view;

struct cp_span {
    size_t start, end;
};

// UTF-8 decode (lenient, the server-printed-temporal pattern: a truncated
// sequence emits its raw bytes as codepoints - the reference corpus is
// validated upstream).
u32s utf8_decode(std::string_view s);

// UTF-8 encode: codepoints -> bytes (valid-cp domain; no surrogates).
std::string utf8_encode(u32sv s);

u32 ascii_lower_cp(u32 cp);

// Python str.isspace() wide (generated utility).
bool is_py_space(u32 cp);

struct vm_node {
    enum op {
        LIT, SPLIT, JMP, MATCH,
        SPACE1, SPACESTAR, WORDSTAR, CPSTAR,
        CPCLASS, NOTCLASS, BB, BA, ANCHOR_S, ANCHOR_E, BEHIND
    } kind;
    bool ci = false;
    u32s lit;            // LIT (ASCII-lowercased at build time when ci)
    size_t a = 0, b = 0; // SPLIT(a,b) / JMP(a)
    u32s cps;            // CPCLASS/NOTCLASS/BEHIND/CPSTAR
};

using prog = std::vector<vm_node>;

bool vm_run(const prog & code, size_t pc, size_t pos, u32sv s, size_t & end_out);
std::optional<cp_span> vm_search(const prog & p, u32sv s, size_t from = 0);
std::vector<cp_span> vm_finditer(const prog & p, u32sv s);
u32s vm_sub_empty(const prog & p, u32sv s);

// --- pattern builder -------------------------------------------------------

struct frag {
    size_t start = 0;
    std::vector<size_t> exits;  // JMP pcs the parent patches to continuations
};

struct pb {
    prog code;

    size_t add(vm_node n) {
        code.push_back(std::move(n));
        return code.size() - 1;
    }
    vm_node node(vm_node::op op) {
        vm_node n;
        n.kind = op;
        return n;
    }
    // Thompson-style chaining: every fragment ends in a JMP whose target
    // the parent (seq/anyof/opt/finish) patches. No node ever falls
    // through into another fragment's code, so construction order may
    // interleave freely (nested anyof/opt inside seq no longer break
    // adjacency).
    frag leaf(vm_node n) {
        const size_t at = add(std::move(n));
        const size_t jp = add(node(vm_node::JMP));
        frag f;
        f.start = at;
        f.exits = {jp};
        return f;
    }
    frag lit(const char * s, bool ci = false) {
        vm_node n = node(vm_node::LIT);
        n.ci = ci;
        for (const char * p = s; *p; ++p) {
            u32 cp = static_cast<unsigned char>(*p);
            n.lit += static_cast<u32>(ci ? ascii_lower_cp(cp) : cp);
        }
        return leaf(std::move(n));
    }
    frag lit_u(const u32s & s, bool ci = false) {
        vm_node n = node(vm_node::LIT);
        n.ci = ci;
        n.lit = s;
        if (ci) {
            for (u32 & c : n.lit) {
                c = ascii_lower_cp(c);
            }
        }
        return leaf(std::move(n));
    }
    frag simple(vm_node::op op, u32s cps = {}) {
        vm_node n = node(op);
        n.cps = std::move(cps);
        return leaf(std::move(n));
    }
    frag seq(std::vector<frag> parts) {
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            for (size_t jp : parts[i].exits) {
                code[jp].a = parts[i + 1].start;
            }
        }
        frag r;
        r.start = parts.front().start;
        r.exits = parts.back().exits;
        return r;
    }
    frag anyof(std::vector<frag> alts) {
        if (alts.size() == 1) {
            return alts[0];
        }
        std::vector<size_t> spl;
        for (size_t i = 0; i + 1 < alts.size(); ++i) {
            spl.push_back(add(node(vm_node::SPLIT)));
        }
        for (size_t i = 0; i + 1 < alts.size(); ++i) {
            code[spl[i]].a = alts[i].start;
            code[spl[i]].b = (i + 2 < alts.size()) ? spl[i + 1] : alts.back().start;
        }
        frag r;
        r.start = spl[0];
        for (const auto & a : alts) {
            r.exits.insert(r.exits.end(), a.exits.begin(), a.exits.end());
        }
        return r;
    }
    frag opt(frag x) {
        // SPLIT(x, skip): try x first (greedy), else jump to continuation.
        size_t sp = add(node(vm_node::SPLIT));
        size_t sk = add(node(vm_node::JMP));
        code[sp].a = x.start;
        code[sp].b = sk;
        frag r;
        r.start = sp;
        r.exits = x.exits;
        r.exits.push_back(sk);
        return r;
    }
    // finish: append MATCH, patch all exits to it, normalize entry to node 0.
    size_t finish(frag root) {
        size_t m = add(node(vm_node::MATCH));
        for (size_t jp : root.exits) {
            code[jp].a = m;
        }
        // The VM entry is always node 0. Move the entry fragment to the
        // front: leaf ops fall through into the JMP that follows them, so
        // the JMP must travel with the node; SPLIT/JMP branch explicitly
        // and can move alone.
        const size_t e = root.start;
        if (e != 0) {
            const bool leaf = code[e].kind != vm_node::SPLIT &&
                              code[e].kind != vm_node::JMP;
            const size_t elen = leaf ? 2 : 1;
            prog reordered;
            reordered.reserve(code.size());
            reordered.push_back(code[e]);
            if (elen == 2) {
                reordered.push_back(code[e + 1]);
            }
            for (size_t x = 0; x < e; ++x) {
                reordered.push_back(code[x]);
            }
            for (size_t x = e + elen; x < code.size(); ++x) {
                reordered.push_back(code[x]);
            }
            for (auto & n : reordered) {
                if (n.kind == vm_node::SPLIT || n.kind == vm_node::JMP) {
                    auto fix = [&e, elen](size_t & t) {
                        if (t == e) {
                            t = 0;
                        } else if (elen == 2 && t == e + 1) {
                            t = 1;
                        } else if (t < e) {
                            t += elen;
                        }
                    };
                    fix(n.a);
                    if (n.kind == vm_node::SPLIT) {
                        fix(n.b);
                    }
                }
            }
            code.swap(reordered);
        }
        return e;
    }
};

// Word-list helpers (shared shapes).
inline frag word_bounded(pb & p, const std::vector<std::pair<const char *, bool>> & words) {
    std::vector<frag> alts;
    for (const auto & [w, ci] : words) {
        alts.push_back(p.lit(w, ci));
    }
    std::vector<frag> body;
    body.push_back(p.simple(vm_node::BB));
    body.push_back(p.anyof(std::move(alts)));
    body.push_back(p.simple(vm_node::BA));
    return p.seq(std::move(body));
}
}  // namespace server_regex_vm
