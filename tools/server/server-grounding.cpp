#include "server-grounding.h"

#include "server-unicode-classes.h"
#include "server-regex-vm.h"
#include "server-ar-schema.h"
#include "server-receipt-totals.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <regex>
#include <stdexcept>
#include <utility>

namespace server_grounding {
namespace {

using namespace server_regex_vm;  // VM + text helpers (server-regex-vm.h)

// ---------------------------------------------------------------------------
// Python predicates / strip family (Unicode-wide, generated utility).
// ---------------------------------------------------------------------------

bool py_isalnum(u32 cp) {
    // str.isalnum(): \w minus '_' (probed; the utility records
    // \w == isalnum-or-underscore).
    return unicode_classes::uc_word(cp) && cp != U'_';
}

size_t lstrip_len(u32sv s) {
    size_t i = 0;
    while (i < s.size() && is_py_space(s[i])) {
        ++i;
    }
    return i;
}

size_t rstrip_len(u32sv s) {
    size_t n = s.size();
    while (n > 0 && is_py_space(s[n - 1])) {
        --n;
    }
    return n;  // one-past-last non-space
}

const prog & p_if_unless() {
    static const prog p = [] {
        pb b;
        auto root = word_bounded(b, {{"if", true}, {"unless", true},
                                     {"compare", true}, {"combine", true}});
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_guard() {
    static const prog p = [] {
        pb b;
        // (?:^|(?<=[.;\n]))\s*return\s+null\s+(?:only\s+)?if\s+
        // (?:not\s+(?:explicitly\s+)?printed|absent|missing)\s*(?:[.;]|$)
        std::vector<frag> head;
        head.push_back(b.simple(vm_node::ANCHOR_S));
        head.push_back(b.simple(vm_node::BEHIND, U".;\n"));
        std::vector<frag> body;
        body.push_back(b.anyof(std::move(head)));
        body.push_back(b.simple(vm_node::SPACESTAR));
        body.push_back(b.lit("return", true));
        // (\s+ below = SPACE1 then SPACESTAR: at least one, greedy).
        {
            std::vector<frag> plus;
            plus.push_back(b.simple(vm_node::SPACE1));
            plus.push_back(b.simple(vm_node::SPACESTAR));
            body.push_back(b.seq(std::move(plus)));
        }
        body.push_back(b.lit("null", true));
        {
            std::vector<frag> plus;
            plus.push_back(b.simple(vm_node::SPACE1));
            plus.push_back(b.simple(vm_node::SPACESTAR));
            body.push_back(b.seq(std::move(plus)));
        }
        body.push_back(b.opt(b.seq({b.lit("only", true), [&] {
            std::vector<frag> plus;
            plus.push_back(b.simple(vm_node::SPACE1));
            plus.push_back(b.simple(vm_node::SPACESTAR));
            return b.seq(std::move(plus));
        }()})));
        body.push_back(b.lit("if", true));
        {
            std::vector<frag> plus;
            plus.push_back(b.simple(vm_node::SPACE1));
            plus.push_back(b.simple(vm_node::SPACESTAR));
            body.push_back(b.seq(std::move(plus)));
        }
        std::vector<frag> tail_alt;
        {
            std::vector<frag> not_seq;
            not_seq.push_back(b.lit("not", true));
            std::vector<frag> plus;
            plus.push_back(b.simple(vm_node::SPACE1));
            plus.push_back(b.simple(vm_node::SPACESTAR));
            not_seq.push_back(b.seq(std::move(plus)));
            not_seq.push_back(b.opt(b.seq({b.lit("explicitly", true), [&] {
                std::vector<frag> plus;
                plus.push_back(b.simple(vm_node::SPACE1));
                plus.push_back(b.simple(vm_node::SPACESTAR));
                return b.seq(std::move(plus));
            }()})));
            not_seq.push_back(b.lit("printed", true));
            tail_alt.push_back(b.seq(std::move(not_seq)));
        }
        tail_alt.push_back(b.lit("absent", true));
        tail_alt.push_back(b.lit("missing", true));
        body.push_back(b.anyof(std::move(tail_alt)));
        body.push_back(b.simple(vm_node::SPACESTAR));
        std::vector<frag> end_alt;
        end_alt.push_back(b.simple(vm_node::CPCLASS, U".;"));
        end_alt.push_back(b.simple(vm_node::ANCHOR_E));
        body.push_back(b.anyof(std::move(end_alt)));
        auto root = b.seq(std::move(body));
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_excluded_source() {
    static const prog p = [] {
        pb b;
        // \b(?:not|ignore|exclude|excluding)\b[^.;:\n]*$
        std::vector<frag> body;
        body.push_back(word_bounded(b, {{"not", true}, {"ignore", true},
                                        {"exclude", true}, {"excluding", true}}));
        body.push_back(b.simple(vm_node::CPSTAR, U".;:\n"));
        body.push_back(b.simple(vm_node::ANCHOR_E));
        auto root = b.seq(std::move(body));
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_document_excluded() {
    static const prog p = [] {
        pb b;
        // \b(?:not|never|don't|ignore|exclude|excluding)\b[^.;:\n]*$
        std::vector<frag> body;
        body.push_back(word_bounded(b, {{"not", true}, {"never", true},
                                        {"don't", true}, {"ignore", true},
                                        {"exclude", true}, {"excluding", true}}));
        body.push_back(b.simple(vm_node::CPSTAR, U".;:\n"));
        body.push_back(b.simple(vm_node::ANCHOR_E));
        auto root = b.seq(std::move(body));
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_state_only() {
    static const prog p = [] {
        pb b;
        // \b(?:from (?:the )?(?:accompanying (?:state )?|state )text only
        //   |supplied in the accompanying state text)\b
        auto space_plus = [&b] {
            std::vector<frag> plus;
            plus.push_back(b.simple(vm_node::SPACE1));
            plus.push_back(b.simple(vm_node::SPACESTAR));
            return b.seq(std::move(plus));
        };
        (void) space_plus;
        std::vector<frag> alt_a;
        alt_a.push_back(b.lit("from ", true));
        alt_a.push_back(b.opt(b.lit("the ", true)));
        std::vector<frag> inner;
        {
            std::vector<frag> acc;
            acc.push_back(b.lit("accompanying ", true));
            acc.push_back(b.opt(b.lit("state ", true)));
            inner.push_back(b.seq(std::move(acc)));
        }
        inner.push_back(b.lit("state ", true));
        alt_a.push_back(b.anyof(std::move(inner)));
        alt_a.push_back(b.lit("text only", true));
        std::vector<frag> alts;
        alts.push_back(b.seq(std::move(alt_a)));
        alts.push_back(b.lit("supplied in the accompanying state text", true));
        std::vector<frag> body;
        body.push_back(b.simple(vm_node::BB));
        body.push_back(b.anyof(std::move(alts)));
        body.push_back(b.simple(vm_node::BA));
        auto root = b.seq(std::move(body));
        b.finish(root);
        return b.code;
    }();
    return p;
}

// {_DOCUMENT}: (?:(?:this|the)(?:\s+(?:supplied|provided))?|supplied|
// provided)\s+(?:note|document|text)
frag document_frag(pb & b) {
    std::vector<frag> alt1;
    alt1.push_back(b.anyof({b.lit("this", true), b.lit("the", true)}));
    std::vector<frag> sp_seq;
    sp_seq.push_back(b.seq(std::vector<frag>{b.simple(vm_node::SPACE1),
                                             b.simple(vm_node::SPACESTAR)}));
    sp_seq.push_back(b.anyof({b.lit("supplied", true), b.lit("provided", true)}));
    alt1.push_back(b.opt(b.seq(std::move(sp_seq))));
    std::vector<frag> alts;
    alts.push_back(b.seq(std::move(alt1)));
    alts.push_back(b.lit("supplied", true));
    alts.push_back(b.lit("provided", true));
    std::vector<frag> tail;
    tail.push_back(b.simple(vm_node::SPACE1));
    tail.push_back(b.simple(vm_node::SPACESTAR));
    std::vector<frag> seq2;
    seq2.push_back(b.anyof(std::move(alts)));
    seq2.push_back(b.seq(std::move(tail)));
    seq2.push_back(b.anyof({b.lit("note", true), b.lit("document", true),
                           b.lit("text", true)}));
    return b.seq(std::move(seq2));
}

const prog & p_document_only() {
    static const prog p = [] {
        pb b;
        // \b(?:use\s+(?:only\s+DOC|DOC\s+only)|from\s+DOC\s+only)\b
        auto sp = [&b] {
            return b.seq(std::vector<frag>{b.simple(vm_node::SPACE1),
                                           b.simple(vm_node::SPACESTAR)});
        };
        std::vector<frag> use_alts;
        use_alts.push_back(
            b.seq({b.lit("only", true), sp(), document_frag(b)}));
        use_alts.push_back(b.seq({document_frag(b), sp(), b.lit("only", true)}));
        std::vector<frag> alt1;
        alt1.push_back(b.lit("use", true));
        alt1.push_back(sp());
        alt1.push_back(b.anyof(std::move(use_alts)));
        std::vector<frag> alt2;
        alt2.push_back(b.lit("from", true));
        alt2.push_back(sp());
        alt2.push_back(document_frag(b));
        alt2.push_back(sp());
        alt2.push_back(b.lit("only", true));
        std::vector<frag> body;
        body.push_back(b.simple(vm_node::BB));
        body.push_back(b.anyof({b.seq(std::move(alt1)), b.seq(std::move(alt2))}));
        body.push_back(b.simple(vm_node::BA));
        auto root = b.seq(std::move(body));
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_derived_number() {
    static const prog p = [] {
        pb b;
        auto ws = [&b] { return b.simple(vm_node::WORDSTAR); };
        // ALT_A: \b(?:calculat\w*|...|fraction)\b
        std::vector<std::pair<const char *, bool>> word_list = {
            {"calculat", true}, {"comput", true}, {"deriv", true},
            {"convert", true}, {"conversion", true}, {"count", true},
            {"sum", true}, {"averag", true},
        };
        std::vector<frag> a_alts;
        for (const auto & [w, ci] : word_list) {
            a_alts.push_back(b.seq({b.lit(w, ci), ws()}));
        }
        for (const char * w : {"mean", "median", "difference", "ratio", "growth",
                               "product"}) {
            a_alts.push_back(b.lit(w, true));
        }
        a_alts.push_back(b.seq({b.lit("multipli", true), ws()}));
        a_alts.push_back(b.lit("multiply", true));
        a_alts.push_back(b.seq({b.lit("subtract", true), ws()}));
        a_alts.push_back(b.lit("minus", true));
        a_alts.push_back(b.seq({b.lit("divid", true), ws()}));
        for (const char * w : {"division", "quotient", "remainder", "add",
                               "adding", "addition", "plus", "times"}) {
            a_alts.push_back(b.lit(w, true));
        }
        a_alts.push_back(b.seq({b.lit("percent", true), ws()}));
        a_alts.push_back(b.lit("proportion", true));
        a_alts.push_back(b.lit("fraction", true));
        std::vector<frag> alt_a;
        alt_a.push_back(b.simple(vm_node::BB));
        alt_a.push_back(b.anyof(std::move(a_alts)));
        alt_a.push_back(b.simple(vm_node::BA));
        frag a = b.seq(std::move(alt_a));
        // ALT_B: \b(?:how many|how much|total number of|number of (?:line )?
        //        (?:items|rows|entries|records))\b
        std::vector<frag> b_alts;
        b_alts.push_back(b.lit("how many", true));
        b_alts.push_back(b.lit("how much", true));
        b_alts.push_back(b.lit("total number of", true));
        std::vector<frag> num_seq;
        num_seq.push_back(b.lit("number of ", true));
        num_seq.push_back(b.opt(b.lit("line ", true)));
        num_seq.push_back(b.anyof({b.lit("items", true), b.lit("rows", true),
                                   b.lit("entries", true), b.lit("records", true)}));
        b_alts.push_back(b.seq(std::move(num_seq)));
        std::vector<frag> alt_b;
        alt_b.push_back(b.simple(vm_node::BB));
        alt_b.push_back(b.anyof(std::move(b_alts)));
        alt_b.push_back(b.simple(vm_node::BA));
        frag bb = b.seq(std::move(alt_b));
        // ALT_C: [+*/\u00d7\u00f7=]
        frag c = b.simple(vm_node::CPCLASS,
                          U"+*/\u00d7\u00f7=");
        // ALT_D: \s[-\u2212]\s
        std::vector<frag> alt_d;
        alt_d.push_back(b.simple(vm_node::SPACE1));
        alt_d.push_back(b.anyof({b.lit("-"), b.lit_u(U"\u2212")}));
        alt_d.push_back(b.simple(vm_node::SPACE1));
        frag d = b.seq(std::move(alt_d));
        auto root = b.anyof({std::move(a), std::move(bb), std::move(c),
                             std::move(d)});
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_conv_eu() {
    static const prog p = [] {
        pb b;
        auto s_opt = [&b](const char * w) {
            return b.opt(b.seq({b.lit(w), b.opt(b.lit("s"))}));
        };
        (void) s_opt;
        // A1: european (?:number )?(?:notation|format)
        std::vector<frag> a1;
        a1.push_back(b.lit("european ", true));
        a1.push_back(b.opt(b.lit("number ", true)));
        a1.push_back(b.anyof({b.lit("notation", true), b.lit("format", true)}));
        // A2: (?:dot|period|point)s? (?:separates?|for|marks?) (?:the )?thousands
        std::vector<frag> a2;
        a2.push_back(b.anyof({b.lit("dot", true), b.lit("period", true),
                              b.lit("point", true)}));
        a2.push_back(b.opt(b.lit("s", true)));
        a2.push_back(b.lit(" ", true));
        a2.push_back(b.anyof({b.seq({b.lit("separate", true), b.opt(b.lit("s", true))}),
                              b.lit("for", true),
                              b.seq({b.lit("mark", true), b.opt(b.lit("s", true))})}));
        a2.push_back(b.lit(" ", true));
        a2.push_back(b.opt(b.lit("the ", true)));
        a2.push_back(b.lit("thousands", true));
        // A3: comma (?:separates?|for|marks?|as) (?:the )?decimal
        std::vector<frag> a3;
        a3.push_back(b.lit("comma ", true));
        a3.push_back(b.anyof({b.seq({b.lit("separate", true), b.opt(b.lit("s", true))}),
                              b.lit("for", true),
                              b.seq({b.lit("mark", true), b.opt(b.lit("s", true))}),
                              b.lit("as", true)}));
        a3.push_back(b.lit(" ", true));
        a3.push_back(b.opt(b.lit("the ", true)));
        a3.push_back(b.lit("decimal", true));
        // A4..A8
        std::vector<frag> a4;
        a4.push_back(b.lit("comma decimal", true));
        a4.push_back(b.opt(b.lit("s", true)));
        std::vector<frag> alts;
        alts.push_back(b.seq(std::move(a1)));
        alts.push_back(b.seq(std::move(a2)));
        alts.push_back(b.seq(std::move(a3)));
        alts.push_back(b.seq(std::move(a4)));
        alts.push_back(b.lit("decimal comma", true));
        alts.push_back(b.lit("dot thousands", true));
        alts.push_back(b.lit("1.234,56", true));
        alts.push_back(b.lit("1 234,56", true));
        auto root = b.anyof(std::move(alts));
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_conv_us() {
    static const prog p = [] {
        pb b;
        // B1: comma (?:separates?|for|marks?) (?:the )?thousands
        std::vector<frag> b1;
        b1.push_back(b.lit("comma ", true));
        b1.push_back(b.anyof({b.seq({b.lit("separate", true), b.opt(b.lit("s", true))}),
                              b.lit("for", true),
                              b.seq({b.lit("mark", true), b.opt(b.lit("s", true))})}));
        b1.push_back(b.lit(" ", true));
        b1.push_back(b.opt(b.lit("the ", true)));
        b1.push_back(b.lit("thousands", true));
        // B2: (?:dot|period|point) (?:separates?|for|marks?|as) (?:the )?decimal
        std::vector<frag> b2;
        b2.push_back(b.anyof({b.lit("dot", true), b.lit("period", true),
                              b.lit("point", true)}));
        b2.push_back(b.lit(" ", true));
        b2.push_back(b.anyof({b.seq({b.lit("separate", true), b.opt(b.lit("s", true))}),
                              b.lit("for", true),
                              b.seq({b.lit("mark", true), b.opt(b.lit("s", true))}),
                              b.lit("as", true)}));
        b2.push_back(b.lit(" ", true));
        b2.push_back(b.opt(b.lit("the ", true)));
        b2.push_back(b.lit("decimal", true));
        // B3..B5
        std::vector<frag> b4;
        b4.push_back(b.lit("dot decimal", true));
        b4.push_back(b.opt(b.lit("s", true)));
        std::vector<frag> alts;
        alts.push_back(b.seq(std::move(b1)));
        alts.push_back(b.seq(std::move(b2)));
        alts.push_back(b.lit("comma thousands", true));
        alts.push_back(b.seq(std::move(b4)));
        alts.push_back(b.lit("1,234.56", true));
        auto root = b.anyof(std::move(alts));
        b.finish(root);
        return b.code;
    }();
    return p;
}

const prog & p_conv_lang() {
    static const prog p = [] {
        // "Albar\u00e1n" carries a non-ASCII character - build the word
        // list directly with lit_u (word_bounded's char* overload is
        // ASCII-only).
        pb b2;
        std::vector<frag> alts;
        for (const char * w : {"Rechnung", "Gesamtbetrag", "Betrag",
                               "Lieferschein", "Factuur", "Bedrag", "Totaal",
                               "Pakbon", "Fattura", "Importo", "Totale",
                               "Fatura", "Nota fiscal", "Factura", "Importe"}) {
            alts.push_back(b2.lit(w));
        }
        alts.push_back(b2.lit_u(U"Albar\u00e1n"));
        for (const char * w : {"Facture", "Montant"}) {
            alts.push_back(b2.lit(w));
        }
        std::vector<frag> body;
        body.push_back(b2.simple(vm_node::BB));
        body.push_back(b2.anyof(std::move(alts)));
        body.push_back(b2.simple(vm_node::BA));
        auto root2 = b2.seq(std::move(body));
        b2.finish(root2);
        return b2.code;
    }();
    return p;
}

const prog & p_conv_lang_us() {
    static const prog p = [] {
        pb b;
        std::vector<frag> alts;
        alts.push_back(b.lit_u(U"M\u00e9xico"));
        alts.push_back(b.lit("Mexico"));
        alts.push_back(b.lit("MXN"));
        alts.push_back(b.lit("CFDI"));
        alts.push_back(b.lit("RFC"));
        std::vector<frag> body;
        body.push_back(b.simple(vm_node::BB));
        body.push_back(b.anyof(std::move(alts)));
        body.push_back(b.simple(vm_node::BA));
        auto root = b.seq(std::move(body));
        b.finish(root);
        return b.code;
    }();
    return p;
}

// ---------------------------------------------------------------------------
// NUMERAL_RUN (model.py 93-95): (?:(?<![\d.])\.(?=\d))?\d+(?:[,.'\u00a0
// \u202f\u2009\u2007 \u066b\u066c]\d+)*  - hand-written codepoint scanner
// (lookbehind/lookahead as explicit checks; \d is the Nd class).
// ---------------------------------------------------------------------------

bool is_run_sep(u32 cp) {
    switch (cp) {
    case U',': case U'.': case U'\'':
    case 0xA0: case 0x202F: case 0x2009: case 0x2007:
    case U' ': case 0x066B: case 0x066C:
        return true;
    default:
        return false;
    }
}

std::vector<cp_span> numeral_run_finditer(u32sv s) {
    std::vector<cp_span> out;
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        size_t k = i;
        bool ok = false;
        if (s[i] == U'.') {
            const bool lb = i == 0 ||
                            (!unicode_classes::uc_digit(s[i - 1]) && s[i - 1] != U'.');
            const bool la = i + 1 < n && unicode_classes::uc_digit(s[i + 1]);
            if (lb && la) {
                k = i + 1;
                ok = true;
            }
        } else if (unicode_classes::uc_digit(s[i])) {
            ok = true;
        }
        if (!ok) {
            ++i;
            continue;
        }
        const size_t d0 = k;
        while (k < n && unicode_classes::uc_digit(s[k])) {
            ++k;
        }
        if (k == d0) {
            ++i;  // unreachable: the dot lookahead guarantees a digit
            continue;
        }
        while (k < n && is_run_sep(s[k]) && k + 1 < n &&
               unicode_classes::uc_digit(s[k + 1])) {
            ++k;
            while (k < n && unicode_classes::uc_digit(s[k])) {
                ++k;
            }
        }
        out.push_back(cp_span{i, k});
        i = k;
    }
    return out;
}

// ---------------------------------------------------------------------------
// NUMERAL_READINGS form matching: shared subject fold (Nd -> ASCII digit,
// the six non-ASCII separators -> control chars) + pre-translated
// std::regex patterns (ECMAScript byte classes are codepoint-faithful on
// the single-byte folded alphabet; regex_match is exact fullmatch).
// ---------------------------------------------------------------------------

std::string translate_for_forms(u32sv printed) {
    std::string out;
    out.reserve(printed.size());
    for (u32 cp : printed) {
        if (unicode_classes::uc_digit(cp)) {
            out += static_cast<char>('0' + unicode_classes::uc_nd_value(cp));
        } else if (cp == 0xA0) {
            out += '\x01';
        } else if (cp == 0x202F) {
            out += '\x02';
        } else if (cp == 0x2009) {
            out += '\x03';
        } else if (cp == 0x2007) {
            out += '\x04';
        } else if (cp == 0x066C) {
            out += '\x05';
        } else if (cp == 0x066B) {
            out += '\x06';
        } else {
            // ASCII or other single-byte-domain char: emit UTF-8.
            if (cp < 0x80) {
                out += static_cast<char>(cp);
            } else if (cp < 0x800) {
                out += static_cast<char>(0xC0 | (cp >> 6));
                out += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
                out += static_cast<char>(0xE0 | (cp >> 12));
                out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                out += static_cast<char>(0x80 | (cp & 0x3F));
            }
        }
    }
    return out;
}

const std::regex & form_regex(int i) {
    static const std::regex res[6] = {
        std::regex(R"([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"),
        std::regex("[0-9]{1,3}(?:[.\x01\x02\x03\x04' ][0-9]{3})+(?:,[0-9]+)?|[0-9]+(?:,[0-9]+)?"),
        std::regex("[0-9]{1,3}(?:[\x01\x02\x03\x04' ][0-9]{3})+(?:\\.[0-9]+)?"),
        std::regex("[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}(?:\\.[0-9]+)?"),
        std::regex("[0-9]{1,3}(?:\x05[0-9]{3})+(?:\x06[0-9]+)?|[0-9]+\x06[0-9]+"),
        std::regex("[0-9]{1,2}(?:\x05[0-9]{2})+\x05[0-9]{3}(?:\x06[0-9]+)?"),
    };
    return res[i];
}

bool form_fullmatch(int i, u32sv printed) {
    const std::string subject = translate_for_forms(printed);
    return std::regex_match(subject, form_regex(i));
}

// Per-form (separators removed, mark -> '.') - model.py NUMERAL_READINGS.
u32s translate_plain(u32sv printed, int form) {
    u32s seps, out;
    u32 mark = 0;
    switch (form) {
    case 0:
        seps = U",";
        mark = U'.';
        break;
    case 1:
        seps = U".\u00a0\u202f\u2009\u2007' ";
        mark = U',';
        break;
    case 2:
        seps = U"\u00a0\u202f\u2009\u2007' ";
        mark = U'.';
        break;
    case 3:
        seps = U",";
        mark = U'.';
        break;
    case 4:
        seps = U"\u066c";
        mark = U'\u066b';
        break;
    default:
        seps = U"\u066c";
        mark = U'\u066b';
        break;
    }
    for (u32 cp : printed) {
        bool drop = false;
        for (u32 sc : seps) {
            if (cp == sc) {
                drop = true;
                break;
            }
        }
        if (drop) {
            continue;
        }
        out += (cp == mark) ? U'.' : cp;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Decimal model: canonical digit-string + exponent (see header).
// ---------------------------------------------------------------------------

dec dec_normalize(std::string digits, int64_t exp, bool neg) {
    // Form-preserving: strip leading zeros only (Python's Decimal parser
    // drops them); written trailing zeros and the exponent are part of
    // the value's str() form and survive as written.
    size_t a = 0;
    while (a < digits.size() && digits[a] == '0') {
        ++a;
    }
    digits.erase(0, a);
    if (digits.empty()) {
        return dec{"0", exp, neg};  // zero keeps written exponent/sign
    }
    return dec{std::move(digits), exp, neg};
}

// Decimal(plain) for numeral_values: Nd/ASCII digits and at most one '.';
// anything else is the reference's ArithmeticError (-> reading skipped).
std::optional<dec> dec_parse_plain(u32sv s) {
    std::string digits;
    int64_t exp = 0;
    bool seen_dot = false;
    bool any = false;
    for (u32 c : s) {
        if (c == U'.') {
            if (seen_dot) {
                return std::nullopt;
            }
            seen_dot = true;
            continue;
        }
        int d = -1;
        if (c >= U'0' && c <= U'9') {
            d = static_cast<int>(c - U'0');
        } else if (unicode_classes::uc_digit(c)) {
            d = static_cast<int>(unicode_classes::uc_nd_value(c));
        } else {
            return std::nullopt;
        }
        if (seen_dot) {
            --exp;
        }
        digits += static_cast<char>('0' + d);
        any = true;
    }
    if (!any) {
        return std::nullopt;
    }
    return dec_normalize(std::move(digits), exp, false);
}

dec pow10_mul(const dec & v, int64_t n) {
    // Python materializes Decimal(10) ** n exactly: n > 0 -> digit '1'
    // followed by n zeros (exp 0), so the product coefficient gains n
    // trailing zeros and the exponent is unchanged; n < 0 -> 1E-n, so
    // digits are unchanged and the exponent gains n. The grounding
    // context raises prec to len(printed) + 310 - no rounding occurs
    // (probed: 1.5 * 10**2 == "150.0", 0.00 * 10**-2 == "0.0000").
    if (n == 0) {
        return v;
    }
    dec out = v;
    if (n > 0) {
        if (!v.is_zero()) {
            out.digits.append(static_cast<size_t>(n), '0');
        }
    } else {
        out.exp += n;
    }
    return out;
}

double dec_to_double(const dec & v) {
    const std::string s =
        std::string(v.neg ? "-" : "") + v.digits + "e" + std::to_string(v.exp);
    return std::strtod(s.c_str(), nullptr);
}

// ---------------------------------------------------------------------------
// model.py numeral_values / numeral_convention.
// ---------------------------------------------------------------------------

std::vector<dec> numeral_values_u32(u32sv printed, const char * convention) {
    std::vector<dec> values;
    const bool has_conv = convention != nullptr;
    const bool both = has_conv && form_fullmatch(0, printed) && form_fullmatch(1, printed);
    const int skip = (has_conv && std::strcmp(convention, "us") == 0) ? 1 : 0;
    for (int i = 0; i < 6; ++i) {
        if (both && i == skip) {
            continue;
        }
        if (!form_fullmatch(i, printed)) {
            continue;
        }
        auto v = dec_parse_plain(translate_plain(printed, i));
        if (!v) {
            continue;  // ArithmeticError -> reading skipped
        }
        bool dup = false;
        for (const auto & w : values) {
            if (dec_eq(w, *v)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            values.push_back(*v);
        }
    }
    return values;
}

const char * numeral_convention_u32(u32sv text) {
    const bool eu = vm_search(p_conv_eu(), text).has_value();
    const bool us = vm_search(p_conv_us(), text).has_value();
    if (eu != us) {
        return eu ? "eu" : "us";
    }
    std::vector<const char *> shown;
    for (const auto & run : numeral_run_finditer(text)) {
        const u32s printed(text.substr(run.start, run.end - run.start));
        if (printed.find(U',') == u32s::npos && printed.find(U'.') == u32s::npos) {
            continue;
        }
        const bool f0 = form_fullmatch(0, printed);
        const bool f1 = form_fullmatch(1, printed);
        if (f0 != f1) {
            shown.push_back(f0 ? "us" : "eu");
        }
    }
    if (shown.size() >= 2) {
        bool all_same = true;
        for (const char * s : shown) {
            if (std::strcmp(s, shown[0]) != 0) {
                all_same = false;
                break;
            }
        }
        if (all_same) {
            return shown[0];
        }
    }
    if (shown.empty() && vm_search(p_conv_lang(), text) &&
        !vm_search(p_conv_lang_us(), text)) {
        return "eu";
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// grounding.py numbers().
// ---------------------------------------------------------------------------

bool is_split_excluded(u32 cp) {
    return cp == U',' || cp == U' ' || cp == 0xA0 || cp == 0x202F ||
           cp == 0x2009 || cp == 0x2007;
}

std::vector<cp_span> split_finditer(u32sv g) {
    std::vector<cp_span> out;
    const size_t n = g.size();
    size_t i = 0;
    while (i < n) {
        if (is_split_excluded(g[i])) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < n && !is_split_excluded(g[j])) {
            ++j;
        }
        out.push_back(cp_span{i, j});
        i = j;
    }
    return out;
}

struct exp_hit {
    size_t total = 0;  // len(match)
    int64_t value = 0; // int(exponent[1])
};

// re.match("[eE]([-+]?\d+)", s[pos:]) - anchored; \d is Nd.
std::optional<exp_hit> exp_match_at(u32sv s, size_t pos) {
    if (pos >= s.size() || (s[pos] != U'e' && s[pos] != U'E')) {
        return std::nullopt;
    }
    size_t j = pos + 1;
    int64_t sign = 1;
    if (j < s.size() && (s[j] == U'-' || s[j] == U'+')) {
        sign = s[j] == U'-' ? -1 : 1;
        ++j;
    }
    int64_t value = 0;
    size_t k = j;
    while (k < s.size() && unicode_classes::uc_digit(s[k])) {
        value = value * 10 + static_cast<int64_t>(unicode_classes::uc_nd_value(s[k]));
        ++k;
    }
    if (k == j) {
        return std::nullopt;  // \d+ needs one digit
    }
    exp_hit h;
    h.total = k - pos;
    h.value = sign * value;
    return h;
}

bool is_sign_walk_char(u32 cp) {
    return cp == U' ' || cp == U'\t' || cp == U'-' || cp == U'+' ||
           cp == U'\u2212' || unicode_classes::uc_scur(cp);
}

std::vector<number_entry> grounding_numbers_u32(u32sv s) {
    std::vector<number_entry> result;
    const char * convention = numeral_convention_u32(s);
    size_t consumed_end = 0;
    const size_t n = s.size();

    auto find_entry = [&result](const dec & v) -> number_entry * {
        for (auto & e : result) {
            if (dec_eq(e.value, v)) {
                return &e;
            }
        }
        return nullptr;
    };

    for (const auto & run : numeral_run_finditer(s)) {
        if (run.start < consumed_end) {
            continue;
        }
        const u32s group(s.substr(run.start, run.end - run.start));
        struct reading {
            u32s printed;
            size_t left, end;
        };
        std::vector<reading> readings;
        if (!numeral_values_u32(group, convention).empty()) {
            readings.push_back({group, run.start, run.end});
        } else {
            for (const auto & m : split_finditer(group)) {
                readings.push_back({group.substr(m.start, m.end - m.start),
                                    run.start + m.start, run.start + m.end});
            }
        }
        for (auto & rd : readings) {
            std::vector<dec> values = numeral_values_u32(rd.printed, convention);
            if (values.empty()) {
                continue;
            }
            size_t left = rd.left;
            size_t end = rd.end;
            if (auto em = exp_match_at(s, end)) {
                consumed_end = end + em->total;
                // len(exponent[1]) > 4 || abs(int(exponent[1])) > 308 ->
                // skip reading; consumed_end stays set either way.
                bool skip = false;
                {
                    // digit count of the exponent field (Nd run length)
                    size_t dl = 0;
                    size_t j = end + 1;
                    if (j < n && (s[j] == U'-' || s[j] == U'+')) {
                        ++j;
                    }
                    while (j < n && unicode_classes::uc_digit(s[j])) {
                        ++j;
                        ++dl;
                    }
                    skip = dl > 4 || std::llabs(em->value) > 308;
                }
                if (skip) {
                    continue;
                }
                for (auto & v : values) {
                    v = pow10_mul(v, em->value);
                }
                end += em->total;
            }
            size_t start = left;
            while (start > (left >= 32 ? left - 32 : 0) && is_sign_walk_char(s[start - 1])) {
                --start;
            }
            const u32s signed_seg(s.substr(start, left - start));
            const size_t ls = lstrip_len(signed_seg);
            const u32s signed_st(signed_seg.substr(ls));
            bool has_minus = false;
            for (u32 c : signed_st) {
                if (c == U'-' || c == U'\u2212') {
                    has_minus = true;
                    break;
                }
            }
            bool negative = has_minus &&
                            (start == 0 || !py_isalnum(s[start - 1]));
            left = start + ls;
            const size_t before_start = left >= 32 ? left - 32 : 0;
            const u32s before(s.substr(before_start, left - before_start));
            const u32s after(s.substr(end, end + 64 <= n ? 64 : n - end));
            const size_t prefix_len = rstrip_len(before);
            const u32s prefix(before.substr(0, prefix_len));
            const size_t suffix_off = lstrip_len(after);
            const u32s suffix(after.substr(suffix_off));
            bool accounting = false;
            for (u32 c : rd.printed) {
                if (c == U'.' || c == U',' || unicode_classes::uc_scur(c)) {
                    accounting = true;
                    break;
                }
            }
            if (!accounting) {
                for (u32 c : signed_st) {
                    if (c == U'.' || c == U',' || unicode_classes::uc_scur(c)) {
                        accounting = true;
                        break;
                    }
                }
            }
            if (!accounting) {
                const u32s tail(suffix.empty() ? u32s() : suffix.substr(1));
                const size_t nl = tail.find(U'\n');
                const u32s first_line(nl == u32s::npos ? tail : tail.substr(0, nl));
                const size_t a = lstrip_len(first_line);
                const size_t b = rstrip_len(first_line);
                accounting = a >= b;
            }
            if (!prefix.empty() && prefix.back() == U'(' && !suffix.empty() &&
                suffix.front() == U')' && accounting) {
                negative = true;
                left -= (before.size() - prefix.size()) + 1;
                end += (after.size() - suffix.size()) + 1;
            }
            for (const dec & v0 : values) {
                const dec v = negative ? dec_negate(v0) : v0;
                if (!v.integral()) {
                    const double fv = dec_to_double(v);
                    if (!std::isfinite(fv)) {
                        continue;  // Decimal(inf) != finite value -> drop
                    }
                    auto r = dec_parse_ascii(py_float_repr(fv));
                    if (!r || !dec_eq(*r, v)) {
                        continue;
                    }
                }
                // integral values keep unconditionally (str(int) exact
                // round-trip - probed); the dict groups by numeric equality.
                if (number_entry * e = find_entry(v)) {
                    e->spans.push_back(number_span{static_cast<int>(left),
                                                   static_cast<int>(end)});
                } else {
                    result.push_back(
                        number_entry{v, {number_span{static_cast<int>(left),
                                                     static_cast<int>(end)}}});
                }
            }
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// spec gates: Python truthiness + the reference and-chains.
// ---------------------------------------------------------------------------

bool py_truthy(const json & j) {
    if (j.is_null()) {
        return false;
    }
    if (j.is_boolean()) {
        return j.get<bool>();
    }
    if (j.is_number()) {
        return j.is_number_integer() ? j.get<int64_t>() != 0
                                     : j.get<double>() != 0.0;
    }
    if (j.is_string()) {
        return !j.get<std::string>().empty();
    }
    if (j.is_array() || j.is_object()) {
        return j.size() > 0;
    }
    return false;
}

struct spec_ctx {
    std::string type;
    bool type_ok = false;
    bool no_knowledge = false;
    u32s instructions;
    u32s scope;  // guard-substituted
};

spec_ctx read_spec(const json & spec) {
    spec_ctx ctx;
    // Reference evaluation order (state_only / document_only):
    // instructions are fetched first and the guard substitution runs on
    // them - a non-string raises there (TypeError parity: this port
    // throws). Only then is spec["type"] read - a missing key raises
    // here (KeyError parity); a non-string value does NOT raise: the
    // reference's `in ("text", "number")` / `== "number"` comparisons are
    // simply false.
    std::string instr;
    if (spec.contains("instructions")) {
        instr = spec.at("instructions").get<std::string>();
    }
    ctx.instructions = utf8_decode(instr);
    ctx.scope = vm_sub_empty(p_guard(), ctx.instructions);
    const json & type_v = spec.at("type");  // missing key throws
    if (type_v.is_string()) {
        ctx.type = type_v.get<std::string>();
    }
    ctx.type_ok = (ctx.type == "text" || ctx.type == "number");
    ctx.no_knowledge =
        !spec.contains("knowledge") || !py_truthy(spec.at("knowledge"));
    return ctx;
}

bool has_if_unless_compare_combine(const spec_ctx & ctx) {
    return vm_search(p_if_unless(), ctx.scope).has_value();
}

// ---------------------------------------------------------------------------
// Source seam helpers (grounding.py 281-417 + the grammar machinery).
// ---------------------------------------------------------------------------

constexpr int64_t k_max_grammar_characters = 4096;  // grounding.py:9

template <typename V>
std::string join_vec(const V & parts, const std::string & sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) {
            out += sep;
        }
        out += parts[i];
    }
    return out;
}

// Python str() of the branch-1 non-string value domain (str candidates
// take the text-find path; this covers int/float/bool/None for the
// Decimal(str(value)) reparse).
std::string py_str(const json & v) {
    if (v.is_null()) {
        return "None";
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "True" : "False";
    }
    if (v.is_number_integer()) {
        return std::to_string(v.get<int64_t>());
    }
    return py_float_repr(v.get<double>());
}

// Python str.find first occurrence (codepoint domain; -1 -> nullopt).
std::optional<size_t> cp_find(u32sv hay, u32sv needle) {
    if (needle.size() > hay.size()) {
        return std::nullopt;
    }
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        bool eq = true;
        for (size_t k = 0; k < needle.size(); ++k) {
            if (hay[i + k] != needle[k]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            return i;
        }
    }
    return std::nullopt;
}

// grounding.py:33-55 _CURRENCY_CODES - identical to source_sums.py:20
// (receipt-totals carries its own TU-local copy; the reference modules
// do not share the frozenset, so this port keeps a provenance-local
// one too).
const std::vector<std::string> & currency_codes() {
    static const std::vector<std::string> codes = {
        "USD", "EUR", "GBP", "JPY", "CNY", "INR", "AUD", "CAD", "CHF",
        "HKD", "NZD", "SGD", "SEK", "NOK", "DKK", "KRW", "BRL", "MXN",
        "ZAR"};
    return codes;
}

// str.upper() via the generated utility's sparse map (multi-char
// expansions included - the ASCII fold diverges on e.g. "ſ"->"S").
u32s cp_upper(u32sv s) {
    u32s out;
    out.reserve(s.size());
    for (const u32 c : s) {
        const uint32_t * cps;
        size_t len;
        if (unicode_classes::uc_upper_map(c, cps, len)) {
            // uint32_t and char32_t share their representation; the
            // utility's table holds codepoints as uint32_t.
            out.append(reinterpret_cast<const char32_t *>(cps), len);
        } else {
            out += c;
        }
    }
    return out;
}

// grounding.py:146-152 _document_number_span: a numeral span carries
// document context when its left context is empty, non-alphabetic, or
// an uppercase currency code. (end is unused - the reference discards
// the span's end too.)
bool document_number_span(u32sv text, int start, int end) {
    (void) end;
    size_t left = static_cast<size_t>(start);
    while (left > 0 &&
           (py_isalnum(text[left - 1]) || text[left - 1] == U'_' ||
            text[left - 1] == U'.' || text[left - 1] == U'/' ||
            text[left - 1] == U'-')) {
        --left;
    }
    u32s prefix(text.substr(left, static_cast<size_t>(start) - left));
    // .lstrip("_./-")
    size_t li = 0;
    while (li < prefix.size() &&
           (prefix[li] == U'_' || prefix[li] == U'.' || prefix[li] == U'/' ||
            prefix[li] == U'-')) {
        ++li;
    }
    prefix.erase(0, li);
    if (prefix.empty()) {
        return true;
    }
    if (!unicode_classes::uc_alpha(prefix[0])) {
        return true;
    }
    const std::string up = utf8_encode(cp_upper(prefix));
    for (const std::string & code : currency_codes()) {
        if (up == code) {
            return true;
        }
    }
    return false;
}

// grounding.py:56-59 _EXACT_TEXT (IGNORECASE): the instructions phrase
// that vetoes whitespace normalization. ASCII ci fold (the existing
// gate-pattern convention - non-ASCII case pairs do not fold to the
// ASCII literals anyway).
const prog & p_exact_text() {
    static const prog p = [] {
        pb b;
        // \b(?:verbatim|raw|literal\w*|print\w*|exact\w*|characters?|
        //    digits?|whitespace|spacing|newlines?)\b
        // | \b(?:line\s+breaks?|white\s+space|do\s+not\s+normaliz\w*)\b
        auto sp = [&b] {
            return b.seq(std::vector<frag>{b.simple(vm_node::SPACE1),
                                           b.simple(vm_node::SPACESTAR)});
        };
        auto ws = [&b] { return b.simple(vm_node::WORDSTAR); };
        std::vector<frag> alt_a;
        alt_a.push_back(b.lit("verbatim", true));
        alt_a.push_back(b.lit("raw", true));
        alt_a.push_back(b.seq({b.lit("literal", true), ws()}));
        alt_a.push_back(b.seq({b.lit("print", true), ws()}));
        alt_a.push_back(b.seq({b.lit("exact", true), ws()}));
        alt_a.push_back(b.seq({b.lit("character", true), b.opt(b.lit("s", true))}));
        alt_a.push_back(b.seq({b.lit("digit", true), b.opt(b.lit("s", true))}));
        alt_a.push_back(b.lit("whitespace", true));
        alt_a.push_back(b.lit("spacing", true));
        alt_a.push_back(b.seq({b.lit("newline", true), b.opt(b.lit("s", true))}));
        std::vector<frag> alt_b;
        alt_b.push_back(b.seq({b.lit("line", true), sp(), b.lit("break", true),
                               b.opt(b.lit("s", true))}));
        alt_b.push_back(b.seq({b.lit("white", true), sp(), b.lit("space", true)}));
        alt_b.push_back(b.seq(
            {b.lit("do", true), sp(), b.lit("not", true), sp(),
             b.seq({b.lit("normaliz", true), ws()})}));
        // Reference shape: \b(?:group-a)\b|\b(?:group-b)\b - each group
        // carries its own boundaries. The alt lists must go through anyof:
        // seq() chains fragments end-to-end (concatenation), which made the
        // whole pattern unmatchable.
        std::vector<frag> group_a;
        group_a.push_back(b.simple(vm_node::BB));
        group_a.push_back(b.anyof(std::move(alt_a)));
        group_a.push_back(b.simple(vm_node::BA));
        std::vector<frag> group_b;
        group_b.push_back(b.simple(vm_node::BB));
        group_b.push_back(b.anyof(std::move(alt_b)));
        group_b.push_back(b.simple(vm_node::BA));
        auto root = b.anyof({b.seq(std::move(group_a)), b.seq(std::move(group_b))});
        b.finish(root);
        return b.code;
    }();
    return p;
}

// grounding.py:62-74 allows_whitespace_normalization. Short-circuit
// order matters: a non-string "instructions" raises (TypeError parity)
// only when every earlier condition holds.
bool allows_whitespace_normalization(const json & spec) {
    if (!spec.contains("type")) {
        return false;  // .get -> None == "text" is False
    }
    const json & type_v = spec.at("type");
    if (!type_v.is_string() || type_v.get<std::string>() != "text") {
        return false;
    }
    if (spec.contains("knowledge") && py_truthy(spec.at("knowledge"))) {
        return false;
    }
    if (spec.contains("source_only")) {
        return false;  // membership, value-independent
    }
    if (spec.contains("_physical_row_scope") &&
        py_truthy(spec.at("_physical_row_scope"))) {
        return false;
    }
    if (spec.contains("enum") || spec.contains("pattern") ||
        spec.contains("minLength") || spec.contains("maxLength")) {
        return false;
    }
    std::string instr;
    if (spec.contains("instructions")) {
        // non-str raises here (TypeError parity): the reference's
        // _EXACT_TEXT.search(spec.get("instructions", "")) fires.
        instr = spec.at("instructions").get<std::string>();
    }
    return !vm_search(p_exact_text(), utf8_decode(instr)).has_value();
}

// grounding.py:77-83 collapse_whitespace - FULL form: collapsed
// codepoints + the per-codepoint source offsets the reference's
// offsets list carries (re.finditer("\s+|\S") spans: each whitespace
// run one (" ", run span), each non-space char its own span;
// uc_space == str.isspace probed, 0 mismatches). The grammar seam
// consumes the text half only (collapse_whitespace).
std::pair<u32s, std::vector<std::pair<int, int>>> collapse_whitespace_full(
    u32sv source) {
    u32s out;
    std::vector<std::pair<int, int>> offsets;
    size_t i = 0;
    while (i < source.size()) {
        if (unicode_classes::uc_space(source[i])) {
            const size_t start = i;
            while (i < source.size() && unicode_classes::uc_space(source[i])) {
                ++i;
            }
            out += U' ';
            offsets.emplace_back(static_cast<int>(start), static_cast<int>(i));
        } else {
            out += source[i];
            offsets.emplace_back(static_cast<int>(i), static_cast<int>(i + 1));
            ++i;
        }
    }
    return {std::move(out), std::move(offsets)};
}

u32s collapse_whitespace(u32sv source) {
    return collapse_whitespace_full(source).first;
}

// jsonschema Draft202012Validator.is_valid subset for the branch-1
// schema shapes ar_schema emits (type/enum/numeric bounds/string
// lengths). Keyword evaluation order is unobservable (errors
// accumulate; validity = no errors), so the port short-circuits.
bool js_type_ok(const json & value, const std::string & t) {
    if (t == "null") {
        return value.is_null();
    }
    if (t == "boolean") {
        return value.is_boolean();
    }
    if (t == "string") {
        return value.is_string();
    }
    if (t == "integer") {
        if (!value.is_number() || value.is_boolean()) {
            return false;
        }
        if (value.is_number_integer()) {
            return true;
        }
        const double d = value.get<double>();
        return std::isfinite(d) && d == std::trunc(d);
    }
    if (t == "number") {
        return value.is_number() && !value.is_boolean();
    }
    if (t == "array") {
        return value.is_array();
    }
    if (t == "object") {
        return value.is_object();
    }
    return false;  // unknown type keyword: unreachable behind ar_schema
}

// Python equality for the enum membership check. Cross-type bool vs
// number (1 == True) is unreachable in branch 1 (candidates and enum
// entries are type-consistent); int/float mixing compares numerically.
bool py_json_equal(const json & a, const json & b) {
    if (a.is_null() || b.is_null()) {
        return a.is_null() && b.is_null();
    }
    if (a.is_boolean() || b.is_boolean()) {
        return a.is_boolean() && b.is_boolean() && a.get<bool>() == b.get<bool>();
    }
    if (a.is_string() || b.is_string()) {
        return a.is_string() && b.is_string() &&
               a.get<std::string>() == b.get<std::string>();
    }
    if (a.is_number() && b.is_number()) {
        if (a.is_number_integer() && b.is_number_integer()) {
            return a.get<int64_t>() == b.get<int64_t>();
        }
        return a.get<double>() == b.get<double>();
    }
    return false;  // array/object identity: unreachable here
}

// One-sided bound check. int-vs-int compares exactly; every mixed
// domain compares as double (int64 > 2^53 divergence is the
// documented magnitude domain).
bool bound_ok(const json & value, const json & bound, bool inclusive,
              bool is_min) {
    if (value.is_number_integer() && bound.is_number_integer()) {
        const int64_t a = value.get<int64_t>();
        const int64_t b = bound.get<int64_t>();
        return is_min ? (inclusive ? a >= b : a > b)
                      : (inclusive ? a <= b : a < b);
    }
    const double a = value.is_number_integer()
                         ? static_cast<double>(value.get<int64_t>())
                         : value.get<double>();
    const double b = bound.is_number_integer()
                         ? static_cast<double>(bound.get<int64_t>())
                         : bound.get<double>();
    return is_min ? (inclusive ? a >= b : a > b)
                  : (inclusive ? a <= b : a < b);
}

bool js_is_valid(const json & value, const json & schema) {
    if (schema.contains("type")) {
        const json & t = schema.at("type");
        if (t.is_string()) {
            if (!js_type_ok(value, t.get<std::string>())) {
                return false;
            }
        } else if (t.is_array()) {
            bool ok = false;
            for (const json & e : t) {
                if (e.is_string() && js_type_ok(value, e.get<std::string>())) {
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                return false;
            }
        }
        // non-str/array type keyword: unreachable behind ar_schema.
    }
    if (schema.contains("enum") && schema.at("enum").is_array()) {
        bool ok = false;
        for (const json & e : schema.at("enum")) {
            if (py_json_equal(value, e)) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return false;
        }
    }
    if (value.is_number() && !value.is_boolean()) {
        if (schema.contains("minimum") &&
            !bound_ok(value, schema.at("minimum"), true, true)) {
            return false;
        }
        if (schema.contains("maximum") &&
            !bound_ok(value, schema.at("maximum"), true, false)) {
            return false;
        }
        if (schema.contains("exclusiveMinimum") &&
            !bound_ok(value, schema.at("exclusiveMinimum"), false, true)) {
            return false;
        }
        if (schema.contains("exclusiveMaximum") &&
            !bound_ok(value, schema.at("exclusiveMaximum"), false, false)) {
            return false;
        }
    }
    if (value.is_string()) {
        const double len = static_cast<double>(
            utf8_decode(value.get<std::string>()).size());  // codepoints
        if (schema.contains("minLength")) {
            const json & b = schema.at("minLength");
            const double bd = b.is_number_integer()
                                  ? static_cast<double>(b.get<int64_t>())
                                  : b.get<double>();
            if (len < bd) {
                return false;
            }
        }
        if (schema.contains("maxLength")) {
            const json & b = schema.at("maxLength");
            const double bd = b.is_number_integer()
                                  ? static_cast<double>(b.get<int64_t>())
                                  : b.get<double>();
            if (len > bd) {
                return false;
            }
        }
    }
    if (value.is_array()) {
        // jsonschema array keywords - ar_schema's inventory branch emits
        // minItems/maxItems/items (image_rows.py:59-70); the GEN-4
        // stage-runners battery pinned the minItems rejection
        // (b_cap_dispatch_ordinary_inventory: raw "[]" against the
        // inventory schema is a ValidationError, not a valid empty list).
        if (schema.contains("minItems")) {
            const json & b = schema.at("minItems");
            const double bd = b.is_number_integer()
                                  ? static_cast<double>(b.get<int64_t>())
                                  : b.get<double>();
            if (static_cast<double>(value.size()) < bd) {
                return false;
            }
        }
        if (schema.contains("maxItems")) {
            const json & b = schema.at("maxItems");
            const double bd = b.is_number_integer()
                                  ? static_cast<double>(b.get<int64_t>())
                                  : b.get<double>();
            if (static_cast<double>(value.size()) > bd) {
                return false;
            }
        }
        if (schema.contains("items") && schema.at("items").is_object()) {
            // per-element subschema recursion (ar_schema emits object
            // items only; a non-object items keyword is unreachable).
            for (const json & element : value) {
                if (!js_is_valid(element, schema.at("items"))) {
                    return false;
                }
            }
        }
    }
    if (value.is_object()) {
        // jsonschema object keywords - ar_schema's object branch emits
        // properties (recursed)/required (every property key)/
        // additionalProperties:false (ar.py:60-68).
        if (schema.contains("required") && schema.at("required").is_array()) {
            for (const json & key : schema.at("required")) {
                if (key.is_string() && !value.contains(key.get<std::string>())) {
                    return false;
                }
            }
        }
        if (schema.contains("properties") && schema.at("properties").is_object()) {
            const json & props = schema.at("properties");
            for (const auto & [key, val] : value.items()) {
                if (props.contains(key)) {
                    if (props.at(key).is_object() &&
                        !js_is_valid(val, props.at(key))) {
                        return false;
                    }
                    // a non-object subschema is unreachable behind
                    // ar_schema (the object branch recurses per child).
                } else if (schema.contains("additionalProperties")) {
                    const json & ap = schema.at("additionalProperties");
                    if (ap.is_boolean()) {
                        if (!ap.get<bool>()) {
                            return false;
                        }
                    } else if (ap.is_object() && !js_is_valid(val, ap)) {
                        return false;
                    }
                }
            }
        }
    }
    if (schema.contains("pattern") && value.is_string()) {
        // Reference: jsonschema applies re.search. The port applies the
        // house ECMA-subset std::regex search (same subset as
        // server-printed-numbers / server-identifier-spelling): a match
        // passes, a mismatch fails exactly like every other keyword
        // (ValidationError -> false). Python-only syntax (named groups,
        // inline flags, ...) does not compile under ECMA -> the verdict
        // could hinge on it -> loud documented throw; the per-answer
        // catch answers it invalid. (Mini-regex Python source compiler:
        // parked TODO.)
        try {
            const std::regex re(schema.at("pattern").get<std::string>());
            if (!std::regex_search(value.get<std::string>(), re)) {
                return false;
            }
        } catch (const std::regex_error &) {
            throw std::logic_error(
                "server_grounding: schema pattern not ECMA-representable "
                "(reference: jsonschema re.search)");
        }
    }
    return true;
}

// grounding.py:372-377: Decimal candidates (the numerals path) convert
// to int when value == value.to_integral_value(), else float.
json dec_to_candidate(const dec & v) {
    if (v.is_zero()) {
        return json(static_cast<int64_t>(0));  // int(Decimal("0.00")) == 0
    }
    if (v.integral()) {
        // Strip written trailing zeros, append the (now non-negative,
        // integral() guarantees) exponent as zeros - exact within the
        // documented int64 magnitude domain.
        std::string digits = v.digits;
        int64_t exp = v.exp;
        while (digits.size() > 1 && digits.back() == '0') {
            digits.pop_back();
            ++exp;
        }
        std::string full = digits;
        full.append(static_cast<size_t>(exp), '0');
        const int64_t mag = std::stoll(full);  // overflow: documented domain limit
        return json(v.neg ? -mag : mag);
    }
    // float(value): strtod of the exact decimal string is correctly
    // rounded (the CPython float(Decimal) contract).
    return json(std::strtod(dec_str(v).c_str(), nullptr));
}

// Decimal(str(value)) of a converted branch-1 candidate (:381
// membership, :393-396 literals). The int/float domain always reparses
// (inf/nan unreachable from JSON).
dec cand_dec(const json & v) {
    const std::string s = v.is_number_integer()
                              ? std::to_string(v.get<int64_t>())
                              : py_float_repr(v.get<double>());
    std::optional<dec> d = dec_parse_ascii(s);
    if (!d) {
        throw std::logic_error(
            "server_grounding: unreachable Decimal reparse failure");
    }
    return *d;
}

// str(Decimal(str(value))): int -> decimal string of the int64;
// float -> the reparse's Python str() form.
std::string cand_dec_str(const json & v) {
    if (v.is_number_integer()) {
        return std::to_string(v.get<int64_t>());
    }
    return dec_str(cand_dec(v));
}

// grounding.py span(value) (313-333) - the [0] boolean only; the spec
// branch (normalized_span) is not consumed by constraint and not
// ported.
bool span_present(const std::vector<number_entry> & numerals, u32sv text,
                  const json & value) {
    if (value.is_string()) {
        const std::string s = value.get<std::string>();
        if (s.empty()) {
            return false;  // :319-320 `if not value`
        }
        return cp_find(text, utf8_decode(s)).has_value();  // :321-325
    }
    const std::optional<dec> d = dec_parse_ascii(py_str(value));  // :326-329
    if (!d) {
        return false;  // InvalidOperation -> (False, None)
    }
    // :330-331 is_finite: unreachable - str() of the int/float/bool
    // domain never spells inf/nan.
    for (const number_entry & e : numerals) {
        if (dec_eq(e.value, *d)) {
            return true;  // :332-333 bool(matches)
        }
    }
    return false;
}

// json.dumps(char, ensure_ascii=False)[1:-1] - the escaped body of one
// codepoint (the wrapping quotes stripped).
std::string escape_body(u32 cp) {
    const u32s one(1, static_cast<char32_t>(cp));
    const std::string dumped = server_receipt_totals::py_dumps_default(
        json(utf8_encode(one)));
    return dumped.substr(1, dumped.size() - 2);
}

// grounding.py:155-192 _text_states: the state automaton over the
// source's codepoints (Python dict insertion order = vector order;
// char keys = codepoints). Linear edge scan - the 4096 gate bounds
// the automaton and realistic sources stay in milliseconds.
std::vector<std::string> text_states(u32sv source, const char * prefix) {
    std::vector<std::vector<std::pair<u32, int>>> transitions(1);
    std::vector<int> links = {-1};
    std::vector<int> lengths = {0};
    int last = 0;
    auto find_edge = [](const std::vector<std::pair<u32, int>> & st,
                        u32 ch) -> int {
        for (size_t i = 0; i < st.size(); ++i) {
            if (st[i].first == ch) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    for (const u32 ch : source) {
        const int current = static_cast<int>(transitions.size());
        transitions.emplace_back();
        lengths.push_back(lengths[last] + 1);
        links.push_back(0);
        int parent = last;
        while (parent >= 0 && find_edge(transitions[parent], ch) < 0) {
            transitions[parent].push_back({ch, current});
            parent = links[parent];
        }
        if (parent >= 0) {
            const int target = transitions[parent]
                                      [static_cast<size_t>(
                                          find_edge(transitions[parent], ch))]
                                          .second;
            if (lengths[parent] + 1 == lengths[target]) {
                links[current] = target;
            } else {
                const int clone = static_cast<int>(transitions.size());
                transitions.push_back(transitions[target]);
                lengths.push_back(lengths[parent] + 1);
                links.push_back(links[target]);
                while (parent >= 0) {
                    const int idx = find_edge(transitions[parent], ch);
                    if (idx < 0 || transitions[parent][static_cast<size_t>(idx)].second !=
                                   target) {
                        break;  // .get(char) == target fails (absent -> None)
                    }
                    transitions[parent][static_cast<size_t>(idx)].second = clone;
                    parent = links[parent];
                }
                links[target] = clone;
                links[current] = clone;
            }
        }
        last = current;
    }
    // Rule emission (:179-192).
    const std::string quote = server_receipt_totals::py_dumps_default(
        json(std::string("\"")));
    std::vector<std::string> rules;
    for (size_t index = 0; index < transitions.size(); ++index) {
        std::vector<std::string> choices;
        if (index != 0) {
            choices.push_back(quote);
        }
        for (const auto & edge : transitions[index]) {
            const std::string escaped = escape_body(edge.first);
            choices.push_back(server_receipt_totals::py_dumps_default(
                                  json(escaped)) +
                              " " + prefix + std::to_string(edge.second));
        }
        rules.push_back(std::string(prefix) + std::to_string(index) + " ::= " +
                        join_vec(choices, " | "));
    }
    return rules;
}

// grounding.py:195-209 text_grammar.
std::string text_grammar(u32sv source, bool nullable, const u32s * normalized) {
    if (source.empty()) {
        if (!nullable) {
            throw std::invalid_argument(
                "Empty source permits no non-null text value");
        }
        return "root ::= \"null\"";
    }
    const std::string quote = server_receipt_totals::py_dumps_default(
        json(std::string("\"")));
    std::vector<std::string> starts;
    if (nullable) {
        starts.push_back("\"null\"");
    }
    starts.push_back(quote + " s0");
    std::vector<std::string> states = text_states(source, "s");
    if (normalized != nullptr && *normalized != source) {
        starts.push_back(quote + " n0");
        const std::vector<std::string> nstates = text_states(*normalized, "n");
        states.insert(states.end(), nstates.begin(), nstates.end());
    }
    std::string out = "root ::= " + join_vec(starts, " | ");
    for (const std::string & rule : states) {
        out += "\n";
        out += rule;
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API.
// ---------------------------------------------------------------------------

// Decimal comparison/printing, parsing and arithmetic (public API; the
// machinery above resolves these unqualified through the anonymous
// namespace). The moved helpers + dec_add/numeral_run_search are the
// shared surface for the source_sums port (D7 ph1).

bool dec_eq(const dec & a, const dec & b) {
    if (a.is_zero() || b.is_zero()) {
        return a.is_zero() && b.is_zero();
    }
    // Numeric equality (Python's == ignores form): strip trailing zeros
    // on both sides, then compare sign + coefficient + exponent.
    size_t ia = a.digits.size();
    size_t ib = b.digits.size();
    int64_t ea = a.exp;
    int64_t eb = b.exp;
    while (ia > 1 && a.digits[ia - 1] == '0') {
        --ia;
        ++ea;
    }
    while (ib > 1 && b.digits[ib - 1] == '0') {
        --ib;
        ++eb;
    }
    if (ia != ib || ea != eb || a.neg != b.neg) {
        return false;
    }
    for (size_t i = 0; i < ia; ++i) {
        if (a.digits[i] != b.digits[i]) {
            return false;
        }
    }
    return true;
}

std::string dec_str(const dec & v) {
    // Python str(Decimal) rules over the form-preserving form: zero ->
    // "0" / "0." + (-exp) zeros / "0E+exp" (sign-prefixed in all cases);
    // non-zero -> scientific iff exp > 0 or adjusted < -6, else fixed
    // with the decimal point at len(digits) + exp.
    std::string out = v.neg ? "-" : "";
    if (v.is_zero()) {
        if (v.exp < 0) {
            out += "0.";
            out.append(static_cast<size_t>(-v.exp), '0');
        } else if (v.exp > 0) {
            out += "0E+";
            out += std::to_string(v.exp);
        } else {
            out += "0";
        }
        return out;
    }
    const int64_t adjusted = v.exp + static_cast<int64_t>(v.digits.size()) - 1;
    if (v.exp > 0 || adjusted < -6) {
        out += v.digits[0];
        if (v.digits.size() > 1) {
            out += "." + v.digits.substr(1);
        }
        out += 'E';
        out += (adjusted >= 0 ? '+' : '-');
        out += std::to_string(std::llabs(adjusted));
        return out;
    }
    if (v.exp >= 0) {
        out += v.digits;  // exp == 0 (exp > 0 went scientific)
        return out;
    }
    const int64_t k = static_cast<int64_t>(v.digits.size()) + v.exp;
    if (k > 0) {
        out += v.digits.substr(0, static_cast<size_t>(k)) + "." +
               v.digits.substr(static_cast<size_t>(k));
    } else {
        out += "0.";
        out.append(static_cast<size_t>(-k), '0');
        out += v.digits;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Shared decimal surface for the source_sums port (moved out of the
// anonymous namespace; bodies verbatim, contracts documented in the header).
// ---------------------------------------------------------------------------

// Decimal(str) for the gate reparse and the candidate reparse: CPython
// float repr strings ([-]digits[.digits][e[+-]digits]). "inf"/"nan" never
// reach here (the non-finite gate drops before the reparse).
std::optional<dec> dec_parse_ascii(std::string_view s) {
    bool neg = false;
    size_t i = 0;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
        neg = s[i] == '-';
        ++i;
    }
    std::string digits;
    int64_t exp = 0;
    bool seen_dot = false;
    bool any = false;
    while (i < s.size() && s[i] != 'e' && s[i] != 'E') {
        if (s[i] == '.') {
            if (seen_dot) {
                return std::nullopt;
            }
            seen_dot = true;
            ++i;
            continue;
        }
        if (s[i] < '0' || s[i] > '9') {
            return std::nullopt;
        }
        digits += s[i];
        if (seen_dot) {
            --exp;
        }
        ++i;
        any = true;
    }
    if (i < s.size()) {
        ++i;  // 'e'/'E'
        int64_t esign = 1;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
            esign = s[i] == '-' ? -1 : 1;
            ++i;
        }
        int64_t e = 0;
        bool e_any = false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            e = e * 10 + (s[i] - '0');
            ++i;
            e_any = true;
        }
        if (!e_any) {
            return std::nullopt;
        }
        exp += esign * e;
    }
    if (!any) {
        return std::nullopt;
    }
    return dec_normalize(std::move(digits), exp, neg);
}

dec dec_negate(const dec & v) {
    // copy_negate: the sign flip applies to zero as well ("0.00" ->
    // "-0.00"); the str() form of a negated zero is part of the output
    // contract (source_sums decimal strings).
    dec out = v;
    out.neg = !out.neg;
    return out;
}

// CPython float str()/repr() formatting: shortest round-trip digits,
// scientific iff decpt <= -4 or decpt >= 17, ADD_DOT_0 in plain form,
// exponent field signed with at least two digits.
std::string py_float_repr(double d) {
    if (std::isinf(d)) {
        return d > 0 ? "inf" : "-inf";
    }
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), d);
    std::string tc(buf, res.ptr);
    bool neg = false;
    size_t i = 0;
    if (!tc.empty() && tc[0] == '-') {
        neg = true;
        i = 1;
    }
    size_t j = i;
    while (j < tc.size() && tc[j] >= '0' && tc[j] <= '9') {
        ++j;
    }
    const std::string ipart = tc.substr(i, j - i);
    std::string fpart;
    if (j < tc.size() && tc[j] == '.') {
        ++j;
        const size_t k0 = j;
        while (j < tc.size() && tc[j] >= '0' && tc[j] <= '9') {
            ++j;
        }
        fpart = tc.substr(k0, j - k0);
    }
    long exp10 = 0;
    if (j < tc.size() && (tc[j] == 'e' || tc[j] == 'E')) {
        exp10 = std::strtol(tc.c_str() + j + 1, nullptr, 10);
    }
    const std::string all = ipart + fpart;
    size_t lz = 0;
    while (lz < all.size() && all[lz] == '0') {
        ++lz;
    }
    const std::string D = all.substr(lz);
    if (D.empty()) {
        return neg ? "-0.0" : "0.0";  // zero double
    }
    const long decpt = static_cast<long>(ipart.size()) - static_cast<long>(lz) + exp10;
    std::string out = neg ? "-" : "";
    if (decpt <= -4 || decpt >= 17) {
        out += D[0];
        if (D.size() > 1) {
            out += "." + D.substr(1);
        }
        const long e10 = decpt - 1;
        char pad[32];
        std::snprintf(pad, sizeof(pad), "e%c%02ld", e10 >= 0 ? '+' : '-', std::labs(e10));
        out += pad;
    } else if (decpt <= 0) {
        out += "0." + std::string(static_cast<size_t>(-decpt), '0') + D;
    } else if (decpt >= static_cast<long>(D.size())) {
        out += D + std::string(static_cast<size_t>(decpt - D.size()), '0') + ".0";
    } else {
        out += D.substr(0, static_cast<long>(decpt)) + "." +
               D.substr(static_cast<size_t>(decpt));
    }
    return out;
}

// Exact Decimal addition for the source_sums sum chain (validate_result:
// sum(amounts, Decimal(0)) under the reference's localcontext - whose prec
// formula max(28, highest - lowest + len(str(n)) + 3) is always sufficient
// for exactness: the exact sum needs at most highest - lowest +
// len(str(n)) + 1 significant digits). Result exp = min(exp_a, exp_b); a
// zero result keeps the min exponent, digits "0" and sign + (probed: the
// chain 0 + -0.00 -> "0.00", 0.1 + -0.1 -> "0.0", 1E+2 cancellation ->
// "0"); non-zero results take the sign of the larger magnitude (equal
// magnitudes with opposite signs cancel to +0).
dec dec_add(const dec & a, const dec & b) {
    const int64_t emin = std::min(a.exp, b.exp);
    auto scaled = [&](const dec & v) {
        std::string d = v.is_zero() ? std::string("0") : v.digits;
        const int64_t pad = v.exp - emin;  // >= 0: emin <= v.exp
        if (pad > 0) {
            d.append(static_cast<size_t>(pad), '0');
        }
        return d;
    };
    auto strip_leading = [](std::string d) {
        size_t i = 0;
        while (i + 1 < d.size() && d[i] == '0') {
            ++i;
        }
        return d.substr(i);
    };
    auto add_mag = [](const std::string & x, const std::string & y) {
        std::string out;
        out.reserve(std::max(x.size(), y.size()) + 1);
        int carry = 0;
        size_t i = x.size(), j = y.size();
        while (i > 0 || j > 0 || carry) {
            int sum = carry;
            if (i > 0) sum += x[--i] - '0';
            if (j > 0) sum += y[--j] - '0';
            out += static_cast<char>('0' + sum % 10);
            carry = sum / 10;
        }
        std::reverse(out.begin(), out.end());
        return out;
    };
    auto sub_mag = [](const std::string & big, const std::string & small) {
        // big >= small in magnitude (caller-compared), no leading zeros.
        std::string out;
        out.reserve(big.size());
        int borrow = 0;
        size_t i = big.size(), j = small.size();
        while (i > 0) {
            int d = big[--i] - '0' - borrow;
            if (j > 0) {
                d -= small[--j] - '0';
            }
            if (d < 0) {
                d += 10;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out += static_cast<char>('0' + d);
        }
        std::reverse(out.begin(), out.end());
        return out;
    };
    auto magnitude_cmp = [](const std::string & x, const std::string & y) {
        if (x.size() != y.size()) {
            return x.size() < y.size() ? -1 : 1;
        }
        const int c = x.compare(y);
        return c < 0 ? -1 : (c > 0 ? 1 : 0);
    };
    if (a.is_zero() && b.is_zero()) {
        return dec{"0", emin, false};
    }
    if (a.is_zero() || b.is_zero()) {
        const dec & nz = a.is_zero() ? b : a;
        return dec{strip_leading(scaled(nz)), emin, nz.neg};
    }
    const std::string A = strip_leading(scaled(a));
    const std::string B = strip_leading(scaled(b));
    if (a.neg == b.neg) {
        return dec{strip_leading(add_mag(A, B)), emin, a.neg};
    }
    const int cmp = magnitude_cmp(A, B);
    if (cmp == 0) {
        return dec{"0", emin, false};  // equal magnitudes cancel
    }
    const bool big_is_a = cmp > 0;
    // The difference can shrink the digit count (123456 - 50000 ->
    // "073456" raw); Python Decimal never carries leading zeros.
    return dec{strip_leading(sub_mag(big_is_a ? A : B, big_is_a ? B : A)), emin,
               big_is_a ? a.neg : b.neg};
}

// model.py NUMERAL_RUN.search(s, start, endpos): the first numeral run
// within [start, end). Same scanner as numeral_run_finditer with the match
// confined to the window: digit runs truncate at end; the leading '.'
// group's lookbehind sees text before start (Python allows lookbehind
// before pos - probed) and its lookahead requires a digit inside the
// window (a digit at/after end fails the group's \d+ anyway - probed
// equivalent). Caller contract: start < end <= s.size().
std::optional<server_regex_vm::cp_span> numeral_run_search(
    server_regex_vm::u32sv s, size_t start, size_t end) {
    using namespace server_regex_vm;
    const size_t lim = std::min(end, s.size());
    for (size_t i = start; i < lim; ++i) {
        size_t k = i;
        bool ok = false;
        if (s[i] == U'.') {
            const bool lb = i == 0 ||
                            (!unicode_classes::uc_digit(s[i - 1]) &&
                             s[i - 1] != U'.');
            const bool la = i + 1 < lim && unicode_classes::uc_digit(s[i + 1]);
            if (lb && la) {
                k = i + 1;
                ok = true;
            }
        } else if (unicode_classes::uc_digit(s[i])) {
            ok = true;
        }
        if (!ok) {
            continue;
        }
        while (k < lim && unicode_classes::uc_digit(s[k])) {
            ++k;
        }
        while (k < lim && is_run_sep(s[k]) && k + 1 < lim &&
               unicode_classes::uc_digit(s[k + 1])) {
            ++k;
            while (k < lim && unicode_classes::uc_digit(s[k])) {
                ++k;
            }
        }
        return cp_span{i, k};
    }
    return std::nullopt;
}

const char * numeral_convention(std::string_view text) {
    return numeral_convention_u32(utf8_decode(text));
}

std::vector<dec> numeral_values(std::string_view printed, const char * convention) {
    return numeral_values_u32(utf8_decode(printed), convention);
}

std::vector<number_entry> grounding_numbers(std::string_view source) {
    return grounding_numbers_u32(utf8_decode(source));
}

bool state_only(const json & spec) {
    const spec_ctx ctx = read_spec(spec);
    if (!ctx.type_ok || !ctx.no_knowledge) {
        return false;
    }
    if (has_if_unless_compare_combine(ctx)) {
        return false;
    }
    for (const auto & m : vm_finditer(p_state_only(), ctx.instructions)) {
        if (!vm_search(p_excluded_source(), ctx.instructions.substr(0, m.start))) {
            return true;
        }
    }
    return false;
}

bool document_only(const json & spec) {
    const spec_ctx ctx = read_spec(spec);
    if (!ctx.type_ok || !ctx.no_knowledge) {
        return false;
    }
    if (has_if_unless_compare_combine(ctx)) {
        return false;
    }
    if (ctx.type == "number" && vm_search(p_derived_number(), ctx.scope)) {
        return false;
    }
    for (const auto & m : vm_finditer(p_document_only(), ctx.instructions)) {
        if (!vm_search(p_document_excluded(), ctx.instructions.substr(0, m.start))) {
            return true;
        }
    }
    return false;
}

namespace {
// explicit_media_scope (grounding.py:101-112) — \b(?:page|image)\s+\d+\b
// (IGNORECASE) as a hand scanner (header comment: the NUMERAL precedent —
// \d is the Unicode Nd class, the VM CPSTAR would need a generated Nd
// list). re.search semantics: leftmost first match; \s = uc_space, \d =
// uc_digit, \b = uc_word transitions, ci fold = ASCII tolower (the VM
// LIT-ci convention; exotic Unicode folds are out of the instruction-text
// domain).
bool media_scope_lit_at(const u32s & s, size_t i, const char * lit, size_t len) {
    if (i + len > s.size()) {
        return false;
    }
    for (size_t k = 0; k < len; ++k) {
        u32 cp = s[i + k];
        if (cp >= U'A' && cp <= U'Z') {
            cp += 32;
        }
        if (cp != static_cast<u32>(static_cast<unsigned char>(lit[k]))) {
            return false;
        }
    }
    return true;
}

bool media_scope_search(const u32s & s) {
    for (size_t i = 0; i < s.size(); ++i) {
        // Leading \b: the literals start with letters (word chars), so the
        // boundary holds iff i == 0 or s[i-1] is not a word char.
        if (i > 0 && unicode_classes::uc_word(s[i - 1])) {
            continue;
        }
        size_t lit_len = 0;
        if (media_scope_lit_at(s, i, "page", 4)) {
            lit_len = 4;
        } else if (media_scope_lit_at(s, i, "image", 5)) {
            lit_len = 5;
        } else {
            continue;
        }
        size_t sp = i + lit_len;
        size_t spaces = sp;
        while (spaces < s.size() && unicode_classes::uc_space(s[spaces])) {
            ++spaces;
        }
        if (spaces == sp) { // \s+ needs at least one
            continue;
        }
        size_t dg = spaces;
        while (dg < s.size() && unicode_classes::uc_digit(s[dg])) {
            ++dg;
        }
        if (dg == spaces) { // \d+ needs at least one
            continue;
        }
        // Trailing \b: the last digit is a word char, so the boundary
        // holds iff dg == size or s[dg] is not a word char.
        if (dg < s.size() && unicode_classes::uc_word(s[dg])) {
            continue;
        }
        return true;
    }
    return false;
}
}  // namespace

bool explicit_media_scope(const json & spec) {
    // .get("type"): missing → None; non-str → the `in ("text","number")`
    // check is False — neither raises (contrast read_spec's strict
    // KeyError read: Python short-circuits on type first, so a bad type
    // never touches instructions).
    if (!spec.contains("type") || !spec.at("type").is_string()) {
        return false;
    }
    const std::string type = spec.at("type").get<std::string>();
    if (type != "text" && type != "number") {
        return false;
    }
    // .get("knowledge"): Python truthiness; missing → None falsy.
    if (spec.contains("knowledge") && py_truthy(spec.at("knowledge"))) {
        return false;
    }
    // .get("instructions", ""): missing → ""; non-str → re.search's
    // TypeError parity (the json get<std::string> throw — read_spec idiom).
    std::string instr;
    if (spec.contains("instructions")) {
        instr = spec.at("instructions").get<std::string>();
    }
    return media_scope_search(utf8_decode(instr));
}

// ---------------------------------------------------------------------------
// Source (grounding.py:281-417).
// ---------------------------------------------------------------------------

Source::Source(std::string_view text, bool normalize_whitespace)
    : text_(utf8_decode(text)), normalize_(normalize_whitespace),
      numerals_(grounding_numbers_u32(text_)) {}

const std::pair<u32s, std::vector<std::pair<int, int>>> &
Source::normalized_full() {
    // Reference _whitespace_source (293-297) caches (text, offsets);
    // the GEN-3 span seam consumes both halves.
    if (!normalized_) {
        normalized_ = collapse_whitespace_full(text_);
    }
    return *normalized_;
}

const u32s & Source::normalized_source() {
    return normalized_full().first;
}

json Source::constraint(const json & spec) {
    // grounding.py:335-351.
    const json & type_v = spec.at("type");  // :337 missing -> KeyError parity
    const bool type_is_number =
        type_v.is_string() && type_v.get<std::string>() == "number";
    bool document_numbers = false;
    if (type_is_number) {
        // :336-341 and-chain (short-circuit: the gates are not called
        // for non-number specs).
        document_numbers = document_only(spec) &&
                           !(spec.contains("source_only") &&
                             py_truthy(spec.at("source_only"))) &&
                           !state_only(spec);
    }
    const json schema = ar_schema(spec);
    const bool ws = normalize_ && allows_whitespace_normalization(spec);
    const std::string key = server_receipt_totals::py_dumps_default(schema);
    auto it = constraints_.find({key, document_numbers, ws});
    if (it == constraints_.end()) {
        it = constraints_.emplace(std::make_tuple(key, document_numbers, ws),
                                  constraint_impl(spec, schema, document_numbers))
                 .first;
    }
    return it->second;
}

json Source::constraint_impl(const json & spec, const json & schema,
                             bool document_numbers) {
    // grounding.py:353-417 _constraint. schema == ar_schema(spec) (the
    // caller computed it once; ar_schema is pure, the reference's
    // recompute is unobservable).
    const json & type_v = spec.at("type");
    const bool type_is_number =
        type_v.is_string() && type_v.get<std::string>() == "number";
    if (type_is_number || schema.contains("enum")) {
        // :356-403 branch 1: literal enumeration.
        const std::vector<number_entry> * pool = &numerals_;
        std::vector<number_entry> filtered;
        if (document_numbers) {
            // :360-366: keep numerals whose ANY span carries document
            // context.
            for (const number_entry & e : numerals_) {
                bool any_doc = false;
                for (const number_span & sp : e.spans) {
                    if (document_number_span(text_, sp.start, sp.end)) {
                        any_doc = true;
                        break;
                    }
                }
                if (any_doc) {
                    filtered.push_back(e);
                }
            }
            pool = &filtered;
        }
        // :367 candidates = schema.get("enum", list(numerals))
        std::vector<json> candidates;
        if (schema.contains("enum")) {
            for (const json & v : schema.at("enum")) {
                candidates.push_back(v);
            }
        } else {
            for (const number_entry & e : *pool) {
                candidates.push_back(dec_to_candidate(e.value));
            }
        }
        std::vector<json> values;
        for (const json & cand : candidates) {
            // :369-377 the Decimal conversion already happened in
            // dec_to_candidate; enum candidates are JSON values
            // (never Decimal) -> identity.
            if (cand.is_null()) {
                continue;  // :378 value is not None
            }
            if (!js_is_valid(cand, schema)) {
                continue;  // :380 validator.is_valid
            }
            if (document_numbers) {
                // :381 Decimal(str(value)) in the (filtered) numerals
                const dec d = cand_dec(cand);
                bool in_pool = false;
                for (const number_entry & e : *pool) {
                    if (dec_eq(e.value, d)) {
                        in_pool = true;
                        break;
                    }
                }
                if (!in_pool) {
                    continue;
                }
            }
            if (!span_present(numerals_, text_, cand)) {
                continue;  // :382 self.span(value)[0] - FULL numerals
            }
            values.push_back(cand);  // :384
        }
        if (js_is_valid(json(), schema)) {
            values.push_back(json());  // :385-386 is_valid(None) -> append
        }
        if (values.empty()) {
            throw std::invalid_argument(
                "Field constraints permit no literal source value or null");
        }
        if (type_is_number) {
            // :391-399: ebnf of quoted literals.
            std::vector<std::string> quoted;
            for (const json & v : values) {
                quoted.push_back(server_receipt_totals::py_dumps_default(
                    json(v.is_null() ? std::string("null") : cand_dec_str(v))));
            }
            return json::object(
                {{"ebnf", "root ::= " + join_vec(quoted, " | ")}});
        }
        // :400-404 {**schema, "enum": values} - in-place replace when
        // the schema already carries enum, append otherwise
        // (insertion-ordered object semantics match the dict update).
        json out_schema = schema;
        out_schema["enum"] = json(values);
        return json::object(
            {{"json_schema", server_receipt_totals::py_dumps_default(out_schema)}});
    }
    if (static_cast<int64_t>(text_.size()) > k_max_grammar_characters ||
        schema.contains("minLength") || schema.contains("maxLength") ||
        schema.contains("pattern")) {
        // :405-408 branch 2: passthrough dump.
        return json::object(
            {{"json_schema", server_receipt_totals::py_dumps_default(schema)}});
    }
    // :409-417 branch 3: text grammar (the reference falls through to
    // it for every spec branch 1/2 did not take - boolean/object kinds
    // included, pinned).
    bool nullable = true;
    if (spec.contains("nullable")) {
        nullable = py_truthy(spec.at("nullable"));
    }
    // The reference keys the grammar cache on the RAW nullable value
    // (0/False already collapse under Python ==; e.g. "x"/True stay
    // distinct entries with identical grammar) - the port normalizes
    // to truthiness: same grammar, one entry, unobservable difference.
    const bool ws_norm = normalize_ && allows_whitespace_normalization(spec);
    auto git = grammars_.find({nullable, ws_norm});
    if (git == grammars_.end()) {
        const u32s * normalized_ptr = nullptr;
        if (ws_norm) {
            normalized_ptr = &normalized_source();  // :413 [0]
        }
        git = grammars_.emplace(std::make_tuple(nullable, ws_norm),
                                text_grammar(text_, nullable, normalized_ptr))
                  .first;
    }
    return json::object({{"ebnf", git->second}});
}

bool Source::whitespace_normalization(const json & spec) {
    // grounding.py:290-291.
    return normalize_ && allows_whitespace_normalization(spec);
}

span_hit Source::normalized_span(const json & value) {
    // grounding.py:298-311. The caller gates the string domain; the
    // guard stays verbatim. matches is a SET: a raw and a collapsed hit
    // at the same source coordinates collapse to one entry (Python set
    // semantics), and a unique match is returned, else None.
    if (!value.is_string()) {
        return {false, std::nullopt};
    }
    const u32s needle = utf8_decode(value.get<std::string>());
    if (needle.empty()) {
        return {false, std::nullopt};
    }
    std::vector<std::pair<int, int>> matches;
    for (std::optional<size_t> start = cp_find(text_, needle); start;
         start = cp_find_from(text_, needle, *start + 1)) {
        matches.emplace_back(static_cast<int>(*start),
                             static_cast<int>(*start + needle.size()));
    }
    const auto & full = normalized_full();
    const u32s & normalized = full.first;
    const std::vector<std::pair<int, int>> & offsets = full.second;
    for (std::optional<size_t> start = cp_find(normalized, needle); start;
         start = cp_find_from(normalized, needle, *start + 1)) {
        matches.emplace_back(offsets.at(*start).first,
                             offsets.at(*start + needle.size() - 1).second);
    }
    std::sort(matches.begin(), matches.end());
    matches.erase(std::unique(matches.begin(), matches.end()), matches.end());
    if (matches.empty()) {
        return {false, std::nullopt};
    }
    if (matches.size() > 1) {
        return {true, std::nullopt};
    }
    const auto & hit = matches.front();
    return {true, number_span{hit.first, hit.second}};
}

span_hit Source::span(const json & value, const json * spec) {
    // grounding.py:313-333.
    if (value.is_string()) {
        if (spec != nullptr && whitespace_normalization(*spec)) {
            return normalized_span(value);
        }
        const u32s needle = utf8_decode(value.get<std::string>());
        if (needle.empty()) {
            return {false, std::nullopt};  // :319-320 `if not value`
        }
        const std::optional<size_t> start = cp_find(text_, needle);
        if (!start) {
            return {false, std::nullopt};
        }
        // :324-325: more than one occurrence -> (True, None).
        if (cp_find_from(text_, needle, *start + 1).has_value()) {
            return {true, std::nullopt};
        }
        return {true, number_span{static_cast<int>(*start),
                                  static_cast<int>(*start + needle.size())}};
    }
    // :326-333 numerals: Decimal(str(value)). int exact; double via
    // the CPython repr (value-equal to the reference's Decimal(token)
    // in the double-exact battery domain); bool/null/array/object and
    // non-finite doubles collapse to (False, None) parity (the
    // reference's Decimal(str(...)) failure / is_finite guard).
    std::optional<dec> number;
    if (value.is_number_integer()) {
        number = dec_parse_ascii(std::to_string(value.get<int64_t>()));
    } else if (value.is_number_float()) {
        number = dec_parse_ascii(py_float_repr(value.get<double>()));
    }
    if (!number) {
        return {false, std::nullopt};
    }
    for (const number_entry & entry : numerals_) {
        if (dec_eq(entry.value, *number)) {
            // :332-333: found = matches non-empty; the span is the
            // first entry when unique, else None.
            if (entry.spans.empty()) {
                return {false, std::nullopt};
            }
            if (entry.spans.size() == 1) {
                return {true, entry.spans.front()};
            }
            return {true, std::nullopt};
        }
    }
    return {false, std::nullopt};
}

std::optional<size_t> cp_find_from(u32sv hay, u32sv needle, size_t from) {
    if (needle.empty() || needle.size() > hay.size() || from > hay.size()) {
        return std::nullopt;
    }
    for (size_t i = from; i + needle.size() <= hay.size(); ++i) {
        bool eq = true;
        for (size_t k = 0; k < needle.size(); ++k) {
            if (hay[i + k] != needle[k]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            return i;
        }
    }
    return std::nullopt;
}

bool js_schema_is_valid(const json & value, const json & schema) {
    return js_is_valid(value, schema);
}

}  // namespace server_grounding
