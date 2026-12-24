// D7 ph2 S11f Cluster B segment 3 image_financial_lines port - see
// server-image-financial-lines.h for the surface, error contract and
// documented limits. Reference: clairic_runtime/image_financial_lines.py @
// sha256 in tests/goldens/image-financial-lines.json.

#include "server-image-financial-lines.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hash/hash.h"
#include "mtmd-resize.h"
#include "mtmd-vision-pixels.h"
#include "server-ar-schema.h"
#include "server-image-patterns.h"
#include "server-image-ragged-rows.h"
#include "server-image-rows.h" // json_value_truthy, image_rows_max_list_items
#include "server-printed-numbers.h" // pn_normalize, pn_error, pn_validate_schema
#include "server-regex-vm.h"
#include "server-unicode-classes.h"

using clair_vision::rgb_bitmap;
using server_regex_vm::u32;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;
using server_regex_vm::utf8_decode;
using server_regex_vm::utf8_encode;

// The shared pn_validate_schema (server-printed-numbers.cpp): the port of
// printed_numbers.py's Draft202012Validator(ar.schema(spec)).validate -
// the identical validation call table_rows makes through is_valid().
// Declaration lands in server-printed-numbers.h (table-rows precedent).
void pn_validate_schema(const json & schema, const json & v);

namespace {

// ---------------------------------------------------------------- u32 kit

// re.IGNORECASE fold over an ASCII literal (the kit folds A-Z + U+017F;
// ASCII literals only ever hit the A-Z half).
u32s fold(const char * ascii) {
    u32s out;
    for (const char * p = ascii; *p != '\0'; ++p) {
        out.push_back(static_cast<u32>(static_cast<unsigned char>(*p)));
    }
    return server_image_patterns::ci_folded(out);
}

// The pattern literals, folded once at first use.
const u32s & W_sub() { static const u32s w = fold("sub"); return w; }
const u32s & W_total() { static const u32s w = fold("total"); return w; }
const u32s & W_grand_total() { static const u32s w = fold("grand total"); return w; }
const u32s & W_amount_due() { static const u32s w = fold("amount due"); return w; }
const u32s & W_balance() { static const u32s w = fold("balance"); return w; }
const u32s & W_due_sp() { static const u32s w = fold(" due"); return w; }
const u32s & W_forward_sp() { static const u32s w = fold(" forward"); return w; }
const u32s & W_tax_total() { static const u32s w = fold("tax total"); return w; }
const u32s & W_fee_total() { static const u32s w = fold("fee total"); return w; }
const u32s & W_payment() { static const u32s w = fold("payment"); return w; }
const u32s & W_received() { static const u32s w = fold("received"); return w; }
const u32s & W_instruction() { static const u32s w = fold("instruction"); return w; }
const u32s & W_due() { static const u32s w = fold("due"); return w; }
const u32s & W_method() { static const u32s w = fold("method"); return w; }
const u32s & W_status() { static const u32s w = fold("status"); return w; }
const u32s & W_posted() { static const u32s w = fold("posted"); return w; }
const u32s & W_applied() { static const u32s w = fold("applied"); return w; }
const u32s & W_tax() { static const u32s w = fold("tax"); return w; }
const u32s & W_fee() { static const u32s w = fold("fee"); return w; }
const u32s & W_surcharge() { static const u32s w = fold("surcharge"); return w; }
const u32s & W_refund() { static const u32s w = fold("refund"); return w; }
const u32s & W_credit() { static const u32s w = fold("credit"); return w; }
const u32s & W_adjustment() { static const u32s w = fold("adjustment"); return w; }
const u32s & W_deduplicat() { static const u32s w = fold("deduplicat"); return w; }
const u32s & W_unique() { static const u32s w = fold("unique"); return w; }
const u32s & W_aggregat() { static const u32s w = fold("aggregat"); return w; }
const u32s & W_summari() { static const u32s w = fold("summari"); return w; }
const u32s & W_combin() { static const u32s w = fold("combin"); return w; }
const u32s & W_group() { static const u32s w = fold("group"); return w; }
const u32s & W_averag() { static const u32s w = fold("averag"); return w; }
const u32s & W_calculat() { static const u32s w = fold("calculat"); return w; }
const u32s & W_normaliz() { static const u32s w = fold("normaliz"); return w; }
const u32s & W_convert() { static const u32s w = fold("convert"); return w; }
const u32s & W_except() { static const u32s w = fold("except"); return w; }
const u32s & W_unless() { static const u32s w = fold("unless"); return w; }
const u32s & W_instead() { static const u32s w = fold("instead"); return w; }
const u32s & W_knowledge() { static const u32s w = fold("knowledge"); return w; }
const u32s & W_only() { static const u32s w = fold("Only"); return w; }
const u32s & W_explicit() { static const u32s w = fold("explicit"); return w; }
const u32s & W_printed() { static const u32s w = fold("printed"); return w; }
const u32s & W_separately() { static const u32s w = fold("separately"); return w; }
const u32s & W_rows() { static const u32s w = fold("rows"); return w; }
const u32s & W_billed() { static const u32s w = fold("billed"); return w; }
const u32s & W_good() { static const u32s w = fold("good"); return w; }
const u32s & W_product() { static const u32s w = fold("product"); return w; }
const u32s & W_service() { static const u32s w = fold("service"); return w; }
const u32s & W_and() { static const u32s w = fold("and"); return w; }
const u32s & W_or() { static const u32s w = fold("or"); return w; }
const u32s & W_charge() { static const u32s w = fold("charge"); return w; }
const u32s & W_exclude() { static const u32s w = fold("Exclude"); return w; }
const u32s & W_not() { static const u32s w = fold("not"); return w; }
const u32s & W_never() { static const u32s w = fold("never"); return w; }

// ci literal match at pos (word pre-folded); the matched end, or nullopt.
std::optional<size_t> ci_lit(u32sv s, size_t pos, const u32s & word) {
    if (pos + word.size() > s.size()) {
        return std::nullopt;
    }
    for (size_t i = 0; i < word.size(); ++i) {
        if (server_image_patterns::ci_fold(s[pos + i]) != word[i]) {
            return std::nullopt;
        }
    }
    return pos + word.size();
}

// \s run (uc_space, full domain): min_count 1 -> nullopt when the run is
// empty; min_count 0 returns the (possibly empty) run end.
std::optional<size_t> ws_run(u32sv s, size_t pos, size_t min_count) {
    size_t q = pos;
    while (q < s.size() && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    if (q - pos < min_count) {
        return std::nullopt;
    }
    return q;
}

// \w run (uc_word, full domain), greedy from pos (may be empty).
size_t word_run(u32sv s, size_t pos) {
    size_t q = pos;
    while (q < s.size() && unicode_classes::uc_word(s[q])) {
        ++q;
    }
    return q;
}

// ---------------------------------------------------------------- role (89-97)

// _SUMMARY fullmatch (26-28): the seven alternatives at pos 0, each ending
// at the subject end.
bool summary_fullmatch(u32sv s) {
    const size_t n = s.size();
    // sub[ -]?total - greedy optional separator: present, then absent.
    if (auto e = ci_lit(s, 0, W_sub())) {
        const size_t after = *e;
        if (after < n && (s[after] == U' ' || s[after] == U'-')) {
            if (auto t = ci_lit(s, after + 1, W_total()); t && *t == n) {
                return true;
            }
        }
        if (auto t = ci_lit(s, after, W_total()); t && *t == n) {
            return true;
        }
    }
    if (auto t = ci_lit(s, 0, W_grand_total()); t && *t == n) return true;
    if (auto t = ci_lit(s, 0, W_total()); t && *t == n) return true;
    if (auto t = ci_lit(s, 0, W_amount_due()); t && *t == n) return true;
    // balance(?: due| forward)? - greedy optional: present variants, absent.
    if (auto e = ci_lit(s, 0, W_balance())) {
        if (*e == n) {
            return true;
        }
        if (auto t = ci_lit(s, *e, W_due_sp()); t && *t == n) return true;
        if (auto t = ci_lit(s, *e, W_forward_sp()); t && *t == n) return true;
    }
    if (auto t = ci_lit(s, 0, W_tax_total()); t && *t == n) return true;
    if (auto t = ci_lit(s, 0, W_fee_total()); t && *t == n) return true;
    return false;
}

// _PAYMENT (30-32) branch A1, first alternative: payments? \s+
// (received|instructions?|due|method|status) \b - anchored at pos 0.
bool payment_alt1a(u32sv s) {
    auto e0 = ci_lit(s, 0, W_payment());
    if (!e0) {
        return false;
    }
    // payments? - greedy optional s: present, then absent.
    for (int with_s = 1; with_s >= 0; --with_s) {
        size_t q = *e0;
        if (with_s) {
            if (q >= s.size() || server_image_patterns::ci_fold(s[q]) != U's') {
                continue;
            }
            ++q;
        }
        auto w = ws_run(s, q, 1);
        if (!w) {
            continue;
        }
        if (auto t = ci_lit(s, *w, W_received()); t &&
            server_image_patterns::word_boundary_after(s, *t)) {
            return true;
        }
        // instructions? - greedy optional s, then \b.
        if (auto t = ci_lit(s, *w, W_instruction()); t) {
            const size_t q2 = *t;
            if (q2 < s.size() && server_image_patterns::ci_fold(s[q2]) == U's') {
                if (server_image_patterns::word_boundary_after(s, q2 + 1)) {
                    return true;
                }
            }
            if (server_image_patterns::word_boundary_after(s, q2)) {
                return true;
            }
        }
        if (auto t = ci_lit(s, *w, W_due()); t &&
            server_image_patterns::word_boundary_after(s, *t)) {
            return true;
        }
        if (auto t = ci_lit(s, *w, W_method()); t &&
            server_image_patterns::word_boundary_after(s, *t)) {
            return true;
        }
        if (auto t = ci_lit(s, *w, W_status()); t &&
            server_image_patterns::word_boundary_after(s, *t)) {
            return true;
        }
    }
    return false;
}

// _PAYMENT branch A1, second alternative: (received|posted|applied) \s+
// payments? \b - anchored at pos 0.
bool payment_alt1b(u32sv s) {
    const u32s * heads[] = {&W_received(), &W_posted(), &W_applied()};
    for (const u32s * head : heads) {
        auto e = ci_lit(s, 0, *head);
        if (!e) {
            continue;
        }
        auto w = ws_run(s, *e, 1);
        if (!w) {
            continue;
        }
        auto p = ci_lit(s, *w, W_payment());
        if (!p) {
            continue;
        }
        const size_t q = *p;
        if (q < s.size() && server_image_patterns::ci_fold(s[q]) == U's') {
            if (server_image_patterns::word_boundary_after(s, q + 1)) {
                return true;
            }
        }
        if (server_image_patterns::word_boundary_after(s, q)) {
            return true;
        }
    }
    return false;
}

// (?:\s+(?:refund|credit|adjustment))?$ tail at q (the _TAX/_FEE suffix).
bool group_dollar(u32sv s, size_t q) {
    if (q == s.size()) {
        return true;
    }
    auto w = ws_run(s, q, 1);
    if (!w) {
        return false;
    }
    const u32s * words[] = {&W_refund(), &W_credit(), &W_adjustment()};
    for (const u32s * word : words) {
        auto t = ci_lit(s, *w, *word);
        if (t && *t == s.size()) {
            return true;
        }
    }
    return false;
}

// _TAX (22): \btax(?:es)?(?:\s+(?:refund|credit|adjustment))?$ - search.
bool tax_search(u32sv s) {
    const size_t n = s.size();
    for (size_t p = 0; p < n; ++p) {
        if (!server_image_patterns::word_boundary_before(s, p)) {
            continue;
        }
        auto e = ci_lit(s, p, W_tax());
        if (!e) {
            continue;
        }
        // (?:es)? - greedy: present, then absent.
        for (int with_es = 1; with_es >= 0; --with_es) {
            size_t q = *e;
            if (with_es) {
                if (q + 1 >= n || server_image_patterns::ci_fold(s[q]) != U'e' ||
                    server_image_patterns::ci_fold(s[q + 1]) != U's') {
                    continue;
                }
                q += 2;
            }
            if (group_dollar(s, q)) {
                return true;
            }
        }
    }
    return false;
}

// _FEE (23-25): \b(?:fees?|surcharges?)(?:\s+(?:refund|credit|adjustment))?$
// - search.
bool fee_search(u32sv s) {
    const size_t n = s.size();
    for (size_t p = 0; p < n; ++p) {
        if (!server_image_patterns::word_boundary_before(s, p)) {
            continue;
        }
        for (int head = 0; head < 2; ++head) {
            auto e = ci_lit(s, p, head == 0 ? W_fee() : W_surcharge());
            if (!e) {
                continue;
            }
            // s? - greedy: present, then absent.
            for (int with_s = 1; with_s >= 0; --with_s) {
                size_t q = *e;
                if (with_s) {
                    if (q >= n || server_image_patterns::ci_fold(s[q]) != U's') {
                        continue;
                    }
                    ++q;
                }
                if (group_dollar(s, q)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------- scope (100-181)

// _TRANSFORM (34-36): \b(?:deduplicat\w*|unique|aggregat\w*|summari[sz]\w*|
// combin\w*|group\w*|averag\w*|calculat\w*|normaliz\w*|convert\w*|except|
// unless|instead|knowledge)\b - search. Leftmost-first; alternatives in
// pattern order at each boundary position.
bool transform_search(u32sv s) {
    const size_t n = s.size();
    for (size_t p = 0; p < n; ++p) {
        if (!server_image_patterns::word_boundary_before(s, p)) {
            continue;
        }
        // \w*-tailed alternative: literal + greedy word run + \b (the run
        // end is a boundary by construction; checked anyway).
        auto wstar = [&](const u32s & lit) -> bool {
            auto e = ci_lit(s, p, lit);
            if (!e) {
                return false;
            }
            const size_t q = word_run(s, *e);
            return server_image_patterns::word_boundary_after(s, q);
        };
        if (wstar(W_deduplicat())) return true;
        if (auto e = ci_lit(s, p, W_unique());
            e && server_image_patterns::word_boundary_after(s, *e)) {
            return true;
        }
        if (wstar(W_aggregat())) return true;
        // summari[sz]\w* - the char class is s/z under the ci fold.
        if (auto e = ci_lit(s, p, W_summari()); e) {
            const size_t q = *e;
            if (q < n) {
                const u32 c = server_image_patterns::ci_fold(s[q]);
                if (c == U's' || c == U'z') {
                    const size_t q2 = word_run(s, q + 1);
                    if (server_image_patterns::word_boundary_after(s, q2)) {
                        return true;
                    }
                }
            }
        }
        if (wstar(W_combin())) return true;
        if (wstar(W_group())) return true;
        if (wstar(W_averag())) return true;
        if (wstar(W_calculat())) return true;
        if (wstar(W_normaliz())) return true;
        if (wstar(W_convert())) return true;
        if (auto e = ci_lit(s, p, W_except());
            e && server_image_patterns::word_boundary_after(s, *e)) {
            return true;
        }
        if (auto e = ci_lit(s, p, W_unless());
            e && server_image_patterns::word_boundary_after(s, *e)) {
            return true;
        }
        if (auto e = ci_lit(s, p, W_instead());
            e && server_image_patterns::word_boundary_after(s, *e)) {
            return true;
        }
        if (auto e = ci_lit(s, p, W_knowledge());
            e && server_image_patterns::word_boundary_after(s, *e)) {
            return true;
        }
    }
    return false;
}

// _SCOPE_WORDS (39-86) - transcribed from the reference (46 words).
const std::set<std::string> & scope_words() {
    static const std::set<std::string> words = {
        "only",     "explicit",  "printed",     "separately", "tax",
        "taxes",    "row",       "rows",        "fee",        "fees",
        "billed",   "goods",     "product",     "products",   "services",
        "service",  "charge",    "charges",     "exclude",    "excluding",
        "all",      "subtotal",  "subtotals",   "total",      "totals",
        "grand",    "payment",   "payments",    "amount",     "due",
        "and",      "or",        "null",        "if",         "no",
        "when",     "the",       "document",    "has",        "a",
        "must",     "be",        "surcharge",   "surcharges", "return",
        "instructions",
    };
    return words;
}

// The tax/fee positive tails: tax(es)? \s+ rows$ / fees? \s+ rows$ at q.
bool tax_tail(u32sv s, size_t q, size_t n) {
    auto e = ci_lit(s, q, W_tax());
    if (!e) {
        return false;
    }
    for (int with_es = 1; with_es >= 0; --with_es) {
        size_t r = *e;
        if (with_es) {
            if (r + 1 >= n || server_image_patterns::ci_fold(s[r]) != U'e' ||
                server_image_patterns::ci_fold(s[r + 1]) != U's') {
                continue;
            }
            r += 2;
        }
        auto w = ws_run(s, r, 1);
        if (!w) {
            continue;
        }
        auto t = ci_lit(s, *w, W_rows());
        if (t && *t == n) {
            return true;
        }
    }
    return false;
}

bool fee_tail(u32sv s, size_t q, size_t n) {
    auto e = ci_lit(s, q, W_fee());
    if (!e) {
        return false;
    }
    for (int with_s = 1; with_s >= 0; --with_s) {
        size_t r = *e;
        if (with_s) {
            if (r >= n || server_image_patterns::ci_fold(s[r]) != U's') {
                continue;
            }
            ++r;
        }
        auto w = ws_run(s, r, 1);
        if (!w) {
            continue;
        }
        auto t = ci_lit(s, *w, W_rows());
        if (t && *t == n) {
            return true;
        }
    }
    return false;
}

// Only \s+ (?:(?:explicit|printed|separately\s+printed)\s+)? <tail>
// (141-154): the shared optional group, then the tail at the group end.
bool only_positive(u32sv s, bool (*tail)(u32sv, size_t, size_t)) {
    const size_t n = s.size();
    auto e0 = ci_lit(s, 0, W_only());
    if (!e0) {
        return false;
    }
    auto ws1 = ws_run(s, *e0, 1);
    if (!ws1) {
        return false;
    }
    const size_t p = *ws1;
    // group present: explicit | printed | separately \s+ printed, then \s+.
    for (int variant = 0; variant < 3; ++variant) {
        size_t q;
        if (variant == 0) {
            auto t = ci_lit(s, p, W_explicit());
            if (!t) {
                continue;
            }
            q = *t;
        } else if (variant == 1) {
            auto t = ci_lit(s, p, W_printed());
            if (!t) {
                continue;
            }
            q = *t;
        } else {
            auto t = ci_lit(s, p, W_separately());
            if (!t) {
                continue;
            }
            auto w = ws_run(s, *t, 1);
            if (!w) {
                continue;
            }
            auto t2 = ci_lit(s, *w, W_printed());
            if (!t2) {
                continue;
            }
            q = *t2;
        }
        auto w = ws_run(s, q, 1);
        if (!w) {
            continue;
        }
        if (tail(s, *w, n)) {
            return true;
        }
    }
    // group absent.
    return tail(s, p, n);
}

bool tax_positive_fullmatch(u32sv s) { return only_positive(s, tax_tail); }
bool fee_positive_fullmatch(u32sv s) { return only_positive(s, fee_tail); }

// One charge iteration's noun: goods? | products? | services? at p; the
// greedy optional s yields both alignments (caller consumes \s+ + and/or).
// Returns the noun-end positions (pattern order, s present first).
void charge_noun_ends(u32sv s, size_t p, std::vector<size_t> & ends) {
    const size_t n = s.size();
    const u32s * lits[] = {&W_good(), &W_product(), &W_service()};
    for (const u32s * lit : lits) {
        auto e = ci_lit(s, p, *lit);
        if (!e) {
            continue;
        }
        const size_t q = *e;
        if (q < n && server_image_patterns::ci_fold(s[q]) == U's') {
            ends.push_back(q + 1);
        }
        ends.push_back(q);
    }
}

// Only \s+ billed \s+ (iter)+ (charge \s+)? rows$ (155-165): existence DFS -
// the tail is tried at every >= 1-iteration state, one more iteration is
// always explored (greedy + full backtracking; existence makes the order
// irrelevant). Each iteration strictly advances (noun >= 4 cps), so the
// recursion terminates.
bool charge_positive_fullmatch(u32sv s) {
    const size_t n = s.size();
    auto e0 = ci_lit(s, 0, W_only());
    if (!e0) {
        return false;
    }
    auto ws1 = ws_run(s, *e0, 1);
    if (!ws1) {
        return false;
    }
    auto eb = ci_lit(s, *ws1, W_billed());
    if (!eb) {
        return false;
    }
    auto ws2 = ws_run(s, *eb, 1);
    if (!ws2) {
        return false;
    }
    // (?:charge\s+)?rows$ at p: present variants first, then absent.
    auto tail = [&](size_t p) -> bool {
        if (auto c = ci_lit(s, p, W_charge())) {
            auto w = ws_run(s, *c, 1);
            if (w) {
                if (auto t = ci_lit(s, *w, W_rows()); t && *t == n) {
                    return true;
                }
            }
        }
        auto t = ci_lit(s, p, W_rows());
        return t && *t == n;
    };
    std::function<bool(size_t, size_t)> go = [&](size_t p, size_t iters) -> bool {
        if (iters >= 1 && tail(p)) {
            return true;
        }
        std::vector<size_t> ends;
        charge_noun_ends(s, p, ends);
        for (size_t q : ends) {
            auto w = ws_run(s, q, 1);
            if (!w) {
                continue;
            }
            size_t r = *w;
            // optional (?:and|or)\s+ : present variants first, then absent.
            for (const u32s * conj : {&W_and(), &W_or()}) {
                auto cj = ci_lit(s, r, *conj);
                if (!cj) {
                    continue;
                }
                auto w2 = ws_run(s, *cj, 1);
                if (!w2) {
                    continue;
                }
                if (go(*w2, iters + 1)) {
                    return true;
                }
            }
            if (go(r, iters + 1)) {
                return true;
            }
        }
        return false;
    };
    return go(*ws2, 0);
}

// \bExclude\b[^.\n]*\bTOKEN\b (166-172) for one token (tax(?:es)? / fees? /
// payments?): the first bounded Exclude, then the gap backtracking from its
// end - the token start q must satisfy: gap chars non-./\n, \b(q) (the char
// before q is a gap char, so it must be non-word), the token ci match with
// its greedy optional plural suffix (tax takes "es", fee/payment take "s"),
// and \b after the token.
bool exclude_token_search(u32sv s, int token) {
    const size_t n = s.size();
    const u32s * base = token == 0 ? &W_tax() : (token == 1 ? &W_fee() : &W_payment());
    for (size_t p = 0; p < n; ++p) {
        auto eb = ci_lit(s, p, W_exclude());
        if (!eb || !server_image_patterns::word_boundary_before(s, p) ||
            !server_image_patterns::word_boundary_after(s, *eb)) {
            continue;
        }
        // gap [^.\n]* from the Exclude end; the token starts at q > end
        // (\b(q): s[end] = 'e' is a word char, so q == end never bounds).
        for (size_t q = *eb + 1; q < n; ++q) {
            // the gap char s[q-1]: the gap cannot cross '.'/'\n' - then no
            // later q is reachable either.
            if (s[q - 1] == U'.' || s[q - 1] == U'\n') {
                break;
            }
            // \b(q): s[q-1] is a gap char (non-./\n); the token's first
            // char is a word char, so the boundary holds only when s[q-1]
            // is non-word. A word char here does NOT end the scan - the
            // next position may bound.
            if (server_image_patterns::is_word(s[q - 1])) {
                continue;
            }
            // token variants: base + optional plural (greedy: present
            // first). tax(?:es)? takes the two-char "es"; fees?/payments?
            // take the single "s".
            auto e = ci_lit(s, q, *base);
            if (e) {
                const size_t qe = *e;
                bool plural;
                if (token == 0) {
                    plural = qe + 1 < n &&
                             server_image_patterns::ci_fold(s[qe]) == U'e' &&
                             server_image_patterns::ci_fold(s[qe + 1]) == U's';
                } else {
                    plural = qe < n && server_image_patterns::ci_fold(s[qe]) == U's';
                }
                if (plural) {
                    const size_t re = qe + (token == 0 ? 2 : 1);
                    if (server_image_patterns::word_boundary_after(s, re)) {
                        return true;
                    }
                }
                if (server_image_patterns::word_boundary_after(s, qe)) {
                    return true;
                }
            }
        }
        // no token reachable from this Exclude; try the next occurrence.
    }
    return false;
}

// \b(?:not|never)\s+exclude\b (173-175) - search existence.
bool negation_search(u32sv s) {
    const size_t n = s.size();
    for (size_t p = 0; p < n; ++p) {
        if (!server_image_patterns::word_boundary_before(s, p)) {
            continue;
        }
        for (const u32s * head : {&W_not(), &W_never()}) {
            auto e = ci_lit(s, p, *head);
            if (!e) {
                continue;
            }
            auto w = ws_run(s, *e, 1);
            if (!w) {
                continue;
            }
            auto t = ci_lit(s, *w, W_exclude());
            if (t && server_image_patterns::word_boundary_after(s, *t)) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

std::string ifl_role(const std::string & label) {
    const u32s decoded = utf8_decode(label);
    // (90) " ".join(label.split()) - split on uc_space runs, single spaces.
    u32s norm;
    {
        size_t i = 0;
        while (i < decoded.size()) {
            if (unicode_classes::uc_space(decoded[i])) {
                ++i;
                continue;
            }
            if (!norm.empty()) {
                norm.push_back(U' ');
            }
            const size_t start = i;
            while (i < decoded.size() && !unicode_classes::uc_space(decoded[i])) {
                ++i;
            }
            norm.insert(norm.end(), decoded.begin() + static_cast<ptrdiff_t>(start),
                        decoded.begin() + static_cast<ptrdiff_t>(i));
        }
    }
    // (90) rstrip(": ") - trailing ':'/' ' chars.
    while (!norm.empty() && (norm.back() == U':' || norm.back() == U' ')) {
        norm.pop_back();
    }
    const u32sv s = norm;
    if (summary_fullmatch(s)) return "summary";
    // (93) _PAYMENT.search: A1 at pos 0, then A2 (\bpayments?$) per position.
    if (payment_alt1a(s) || payment_alt1b(s)) {
        return "payment";
    }
    for (size_t p = 0; p < s.size(); ++p) {
        if (!server_image_patterns::word_boundary_before(s, p)) {
            continue;
        }
        auto e = ci_lit(s, p, W_payment());
        if (!e) {
            continue;
        }
        const size_t q = *e;
        if (q == s.size()) {
            return "payment";
        }
        if (q + 1 == s.size() && server_image_patterns::ci_fold(s[q]) == U's') {
            return "payment";
        }
    }
    if (tax_search(s)) return "tax";
    return fee_search(s) ? "fee" : "charge";
}

std::optional<std::string> ifl_scope(const json & spec) {
    // (101-107) type / knowledge / items gates. spec.get("type") != "list":
    // a non-str type is != and returns None (no crash domain here).
    if (!spec.contains("type") || !spec.at("type").is_string() ||
        spec.at("type").get<std::string>() != "list") {
        return std::nullopt;
    }
    if (spec.contains("knowledge") && json_value_truthy(spec.at("knowledge"))) {
        return std::nullopt;
    }
    if (!spec.contains("items") || !spec.at("items").is_object()) {
        return std::nullopt;
    }
    const json & item = spec.at("items");
    // (108-109) properties = item.get("properties", {}); the type gate
    // comes first in the reference (a non-object item short-circuits to
    // None before len(properties) is evaluated).
    if (!item.contains("type") || !item.at("type").is_string() ||
        item.at("type").get<std::string>() != "object") {
        return std::nullopt;
    }
    // A present non-object properties value is out of domain (the contract
    // layer owns typing; the reference's len/.values crashes are transcribed
    // as std::logic_error).
    static const json empty_object = json::object();
    const json & properties = item.contains("properties") ? item.at("properties") : empty_object;
    if (item.contains("properties") && !properties.is_object()) {
        throw std::logic_error("ifl: scope properties non-object (reference len/.values crash)");
    }
    if (properties.size() != 2) {
        return std::nullopt;
    }
    // children in insertion order
    std::vector<const json *> children;
    for (auto it = properties.begin(); it != properties.end(); ++it) {
        children.push_back(&it.value());
    }
    // (110-115) every child a dict without a truthy knowledge.
    for (const json * child : children) {
        if (!child->is_object()) {
            return std::nullopt;
        }
        if (child->contains("knowledge") && json_value_truthy(child->at("knowledge"))) {
            return std::nullopt;
        }
    }
    // (116-119) sorted types == ["number", "text"]. A present non-str type
    // reaches Python's sorted() comparison -> TypeError (crash equivalent;
    // out of domain - the contract layer owns typing).
    std::vector<std::string> types;
    for (const json * child : children) {
        if (!child->contains("type")) {
            types.emplace_back();
            continue;
        }
        if (!child->at("type").is_string()) {
            throw std::logic_error("ifl: scope sorted() TypeError - non-str type");
        }
        types.push_back(child->at("type").get<std::string>());
    }
    std::sort(types.begin(), types.end());
    if (types[0] != "number" || types[1] != "text") {
        return std::nullopt;
    }
    // (120) the first number child in insertion order (both types present
    // by the sort gate, so child["type"] never KeyErrors).
    const json * amount = nullptr;
    for (const json * child : children) {
        if (child->at("type").get<std::string>() == "number") {
            amount = child;
            break;
        }
    }
    // (121) decimals == 2 (numeric, bool excluded) / no truthy unit / integer.
    if (!amount->contains("decimals") || !amount->at("decimals").is_number() ||
        amount->at("decimals").get<double>() != 2.0) {
        return std::nullopt;
    }
    if (amount->contains("unit") && json_value_truthy(amount->at("unit"))) {
        return std::nullopt;
    }
    if (amount->contains("integer") && json_value_truthy(amount->at("integer"))) {
        return std::nullopt;
    }
    // (122-124) instructions: the isinstance gate returns None for a non-str.
    u32s instr_cps;
    if (spec.contains("instructions")) {
        if (!spec.at("instructions").is_string()) {
            return std::nullopt;
        }
        instr_cps = utf8_decode(spec.at("instructions").get<std::string>());
    }
    if (transform_search(instr_cps)) {
        return std::nullopt;
    }
    // (125) set(findall("[a-z]+", instructions.lower())) - _SCOPE_WORDS.
    // The lowered image first (per-codepoint mapping; U+0130 expands to
    // i + U+0307, which breaks the run after the i), then findall("[a-z]+")
    // over it.
    {
        u32s lowered;
        lowered.reserve(instr_cps.size());
        for (u32 c : instr_cps) {
            if (c == 0x0130) {
                lowered.push_back(U'i');
                lowered.push_back(U'\u0307');
            } else if (c == 0x212a) {
                lowered.push_back(U'k');
            } else if (c >= U'A' && c <= U'Z') {
                lowered.push_back(c + 32);
            } else {
                lowered.push_back(c);
            }
        }
        std::set<std::string> words;
        size_t i = 0;
        while (i < lowered.size()) {
            if (lowered[i] < U'a' || lowered[i] > U'z') {
                ++i;
                continue;
            }
            const size_t start = i;
            while (i < lowered.size() && lowered[i] >= U'a' && lowered[i] <= U'z') {
                ++i;
            }
            words.insert(utf8_encode(
                u32s(lowered.begin() + static_cast<ptrdiff_t>(start),
                     lowered.begin() + static_cast<ptrdiff_t>(i))));
        }
        for (const std::string & w : words) {
            if (!scope_words().count(w)) {
                return std::nullopt;
            }
        }
    }
    // (126-131) every child's keys a subset of the allowed set.
    for (const json * child : children) {
        for (auto it = child->begin(); it != child->end(); ++it) {
            const std::string & k = it.key();
            if (k != "type" && k != "instructions" && k != "nullable" && k != "decimals") {
                return std::nullopt;
            }
        }
    }
    // (132-137) no child instructions hit _TRANSFORM. A present non-str
    // instructions value reaches re.search -> TypeError (crash equivalent).
    for (const json * child : children) {
        if (!child->contains("instructions")) {
            continue;
        }
        if (!child->at("instructions").is_string()) {
            throw std::logic_error("ifl: scope child instructions re.search TypeError");
        }
        if (transform_search(utf8_decode(child->at("instructions").get<std::string>()))) {
            return std::nullopt;
        }
    }
    // (138-140) positive = re.split("[.\n]|\bExclude\b", instructions,
    // maxsplit=1)[0].strip() - the first hit position, then uc_space strip.
    u32s positive;
    {
        size_t split_at = instr_cps.size();
        for (size_t p = 0; p < instr_cps.size(); ++p) {
            if (instr_cps[p] == U'.' || instr_cps[p] == U'\n') {
                split_at = p;
                break;
            }
            auto e = ci_lit(instr_cps, p, W_exclude());
            if (e && server_image_patterns::word_boundary_before(instr_cps, p) &&
                server_image_patterns::word_boundary_after(instr_cps, *e)) {
                split_at = p;
                break;
            }
        }
        positive.assign(instr_cps.begin(),
                       instr_cps.begin() + static_cast<ptrdiff_t>(split_at));
        size_t a = 0;
        size_t b = positive.size();
        while (a < b && unicode_classes::uc_space(positive[a])) {
            ++a;
        }
        while (b > a && unicode_classes::uc_space(positive[b - 1])) {
            --b;
        }
        positive = positive.substr(a, b - a);
    }
    const u32sv pos = positive;
    if (tax_positive_fullmatch(pos)) return "tax";
    if (fee_positive_fullmatch(pos)) return "fee";
    // (155-176) charge: the positive fullmatch AND every token exclusion AND
    // the absence of the not/never negation.
    if (charge_positive_fullmatch(pos)) {
        if (!exclude_token_search(instr_cps, 0) || !exclude_token_search(instr_cps, 1) ||
            !exclude_token_search(instr_cps, 2) || negation_search(instr_cps)) {
            return std::nullopt;
        }
        return "charge";
    }
    return std::nullopt;
}

namespace {

// ---------------------------------------------------------------- parse (184-198)

// One pattern-A/B alignment result: the label prefix end + the cell span.
struct parse_match {
    size_t label_end;
    size_t amount_start;
    size_t amount_end;
};

// _CELL (38): \(?[+-]?\$?[\d,]+\.\d{2}\)? at pos; require_dollar makes the
// \$ mandatory (the pattern-B variant). Every optional is greedy-present-
// first and the greedy [\d,]+ run stops at the first non-member, so the
// alignment is deterministic (no backtracking reachable). Returns the cell
// span (pos, end) - the whole match including the optional decorations.
std::optional<std::pair<size_t, size_t>> match_cell(u32sv s, size_t pos, bool require_dollar) {
    const size_t n = s.size();
    size_t q = pos;
    if (q < n && s[q] == U'(') {
        ++q;
    }
    if (q < n && (s[q] == U'+' || s[q] == U'-')) {
        ++q;
    }
    if (q < n && s[q] == U'$') {
        ++q;
    } else if (require_dollar) {
        return std::nullopt;
    }
    const size_t run_start = q;
    while (q < n && (unicode_classes::uc_digit(s[q]) || s[q] == U',')) {
        ++q;
    }
    if (q == run_start || q >= n || s[q] != U'.') {
        return std::nullopt;
    }
    ++q;
    for (int i = 0; i < 2; ++i) {
        if (q >= n || !unicode_classes::uc_digit(s[q])) {
            return std::nullopt;
        }
        ++q;
    }
    if (q < n && s[q] == U')') {
        ++q;
    }
    return std::make_pair(pos, q);
}

// (.*?)\s*(?:\||:)\s*(CELL)\s*\|?\s* fullmatch at prefix length p: the lazy
// prefix enumerates ascending; every suffix step is deterministic (the
// separator/CELL/tail first chars are never whitespace, so the greedy \s*
// runs cannot need backtracking).
std::optional<parse_match> pattern_a_at(u32sv s, size_t p) {
    const size_t n = s.size();
    size_t q = p;
    while (q < n && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    if (q >= n || (s[q] != U'|' && s[q] != U':')) {
        return std::nullopt;
    }
    ++q;
    while (q < n && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    auto cell = match_cell(s, q, false);
    if (!cell) {
        return std::nullopt;
    }
    q = cell->second;
    while (q < n && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    if (q < n && s[q] == U'|') {
        ++q;
    }
    while (q < n && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    if (q != n) {
        return std::nullopt;
    }
    return parse_match{p, cell->first, cell->second};
}

// (.*?)\s+(CELL')\s* fullmatch at prefix length p (CELL' requires the \$).
std::optional<parse_match> pattern_b_at(u32sv s, size_t p) {
    const size_t n = s.size();
    size_t q = p;
    const size_t ws_start = q;
    while (q < n && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    if (q == ws_start) {
        return std::nullopt;
    }
    auto cell = match_cell(s, q, true);
    if (!cell) {
        return std::nullopt;
    }
    q = cell->second;
    while (q < n && unicode_classes::uc_space(s[q])) {
        ++q;
    }
    if (q != n) {
        return std::nullopt;
    }
    return parse_match{p, cell->first, cell->second};
}

// ---------------------------------------------------------------- assemble helpers

// sum() over the copies' log_probability (371): int 0 start, left-to-right;
// all-int -> int64 sum, else sequential float64 from 0.0 (the table_rows
// file-local helper, same semantics).
double sum_log_probability(const std::vector<const json *> & rows) {
    bool all_int = true;
    for (const json * row : rows) {
        if (!row->at("log_probability").is_number_integer()) {
            all_int = false;
            break;
        }
    }
    if (all_int) {
        int64_t total = 0;
        for (const json * row : rows) {
            total += row->at("log_probability").get<int64_t>();
        }
        return static_cast<double>(total);
    }
    double total = 0.0;
    for (const json * row : rows) {
        total += row->at("log_probability").get<double>();
    }
    return total;
}

// The presence-gate instruction (285-287), verbatim.
std::string presence_instructions(const std::string & field_instructions) {
    return "Decide whether at least one printed row satisfies this requested list scope. " +
           field_instructions +
           " Return true if any matching printed row exists; return null only if there are no matching rows. A matching row with amount zero or a negative amount is present. Check the row's own label; a neighboring tax or fee does not remove an eligible service row. This asks only whether a matching row exists, not its value or row count.";
}

// LINE (17-21), verbatim.
const json & line_spec() {
    static const json line = [] {
        json j = json::object();
        j["type"] = "text";
        j["nullable"] = false;
        j["instructions"] =
            "Copy the complete single printed line verbatim, including all words, prefixes, punctuation and numbers. Do not extract a name or normalize any part. Return only the complete line.";
        return j;
    }();
    return line;
}

// The 2x bicubic view resize (268): int(w * 2) / int(h * 2) are exact.
rgb_bitmap resize_view_2x(const rgb_bitmap & src) {
    rgb_bitmap dst;
    dst.width  = src.width * 2;
    dst.height = src.height * 2;
    dst.pixels.resize(static_cast<size_t>(dst.width) * dst.height * 3);
    mtmd::resize_pillow_rgb(src.pixels.data(), src.width, src.height, dst.pixels.data(),
                            dst.width, dst.height, RESIZE_ALGO_BICUBIC);
    return dst;
}

}  // namespace

std::optional<std::pair<std::string, json>> ifl_parse(const json & line) {
    // (185-186) the TypeError domain.
    if (!line.is_string()) {
        throw pn_error("TypeError", "Missing literal image line");
    }
    const u32s s = utf8_decode(line.get<std::string>());
    const size_t n = s.size();
    // (187-190) pattern A first (fullmatch); the lazy prefix enumerates
    // ascending, first success wins; then pattern B.
    std::optional<parse_match> m;
    for (size_t p = 0; p <= n && !m; ++p) {
        m = pattern_a_at(s, p);
    }
    if (!m) {
        for (size_t p = 0; p <= n && !m; ++p) {
            m = pattern_b_at(s, p);
        }
    }
    if (!m) {
        return std::nullopt;
    }
    // (191-193) label rstrip(" |:"), then the empty/pipe gates.
    u32s label_cps(s.begin(), s.begin() + static_cast<ptrdiff_t>(m->label_end));
    while (!label_cps.empty() &&
           (label_cps.back() == U' ' || label_cps.back() == U'|' || label_cps.back() == U':')) {
        label_cps.pop_back();
    }
    const std::string label = utf8_encode(label_cps);
    if (label.empty() || label.find('|') != std::string::npos) {
        return std::nullopt;
    }
    // (194-197) the amount through printed_numbers.normalize.
    const json amount_str =
        utf8_encode(u32s(s.begin() + static_cast<ptrdiff_t>(m->amount_start),
                         s.begin() + static_cast<ptrdiff_t>(m->amount_end)));
    json norm_spec = json::object();
    norm_spec["type"]     = "number";
    norm_spec["decimals"] = 2;
    return std::make_pair(label, pn_normalize(amount_str, norm_spec));
}

std::optional<std::vector<std::pair<int, int>>> ifl_bands(const rgb_bitmap & image) {
    // (202-205) the mode gate is documented (rgb_bitmap is RGB by
    // construction); the dimension + corner-pixel gates transcribe directly.
    // pixels.empty() (height 0) is unreachable through the decode path -
    // the guard only keeps the corner read defined.
    if (image.width < 100 || image.pixels.empty()) {
        return std::nullopt;
    }
    if (!(image.pixels[0] == 255 && image.pixels[1] == 255 && image.pixels[2] == 255)) {
        return std::nullopt;
    }
    // (206) ink = convert("L") < 200; the mean of the bool raster is an
    // exact integer count / count in float64.
    const clair_pix::gray_image grey = clair_pix::to_grayscale(image);
    const size_t total = static_cast<size_t>(grey.width) * grey.height;
    std::vector<uint8_t> ink(total);
    size_t below = 0;
    for (size_t i = 0; i < total; ++i) {
        if (grey.pixels[i] < 200) {
            ink[i] = 1;
            ++below;
        }
    }
    if (static_cast<double>(below) / static_cast<double>(total) > 0.22) {
        return std::nullopt;
    }
    // (208) rows = _runs(ink.any(axis=1)) - the reference calls
    // image_table_rows._runs; the port shares itr_runs.
    std::vector<int> row_any(grey.height, 0);
    for (int y = 0; y < grey.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            if (ink[static_cast<size_t>(y) * image.width + x]) {
                row_any[y] = 1;
                break;
            }
        }
    }
    const auto rows = itr_runs(row_any);
    // (209-214) count gate 2..MAX_LIST_ITEMS; every band 8..32 tall.
    if (rows.size() < 2 || rows.size() > static_cast<size_t>(image_rows_max_list_items)) {
        return std::nullopt;
    }
    for (const auto & [top, bottom] : rows) {
        const int h = bottom - top;
        if (h < 8 || h > 32) {
            return std::nullopt;
        }
    }
    return rows;
}

itr_encoded ifl_prepare(const json & request_fields, itr_encoded encoded,
                        const itr_encode_fn & encode, size_t image_count,
                        bool has_documents, const rgb_bitmap & image) {
    json & record = encoded.record;
    // (225) annotations = record["_meta"]["extraction_contract"]["fields"].
    json & annotations = record.at("_meta").at("extraction_contract").at("fields");
    // (226-230) selected: request-fields insertion order; the walrus kind
    // first, then the annotation's query_fields truthiness. A missing or
    // non-object annotation skips (the ragged parents-filter precedent).
    std::vector<std::pair<std::string, std::string>> selected;
    for (auto it = request_fields.begin(); it != request_fields.end(); ++it) {
        auto kind = ifl_scope(it.value());
        if (!kind) {
            continue;
        }
        if (!annotations.contains(it.key()) || !annotations.at(it.key()).is_object()) {
            continue;
        }
        const json & ann = annotations.at(it.key());
        if (!ann.contains("query_fields") || !json_value_truthy(ann.at("query_fields"))) {
            continue;
        }
        selected.emplace_back(it.key(), *kind);
    }
    // (231-232) passthrough: nothing selected / not exactly one image /
    // documents.
    if (selected.empty() || image_count != 1 || has_documents) {
        return encoded;
    }
    // (233-234) the image resolution is the caller's job (documented).
    // (235-237) bands; None -> passthrough.
    auto rows = ifl_bands(image);
    if (!rows) {
        return encoded;
    }
    // (238-242) mutual exclusion: a table_rows or ragged_rows detect hit
    // drops every "charge" selection (short-circuit order preserved).
    if (itr_detect(image) || irr_detect(image)) {
        selected.erase(std::remove_if(selected.begin(), selected.end(),
                                      [](const std::pair<std::string, std::string> & e) {
                                          return e.second == "charge";
                                      }),
                       selected.end());
        if (selected.empty()) {
            return encoded;
        }
    }
    // (245) salts copy; (247-262) the add closure.
    json salts = record.contains("_ar_task_salts") ? record.at("_ar_task_salts") : json::object();
    json out_tasks = encoded.tasks;
    // L-20261216-02: `previous` is copied per plan (290) and the child pop
    // loop re-binds through record.at() per use - no reference into a json
    // child outlives a parent mutation.
    json queries = json::array();
    auto add = [&](const json & child_fields, const json & options,
                   const std::vector<rgb_bitmap> * views) -> std::vector<std::string> {
        const json child_encoded = encode(child_fields, options, views);
        const json & child     = child_encoded.at("record");
        const json & prepared  = child_encoded.at("tasks");
        std::vector<std::string> names;
        for (const json & task : prepared) {
            // (252) tuple unpacking: the stub contract's 3-element tasks.
            const std::string source = task.at(0).get<std::string>();
            // (253-255) the "_"-suffix collision loop over record["fields"].
            std::string target = "financial_line_" + std::to_string(record.at("fields").size());
            while (record.at("fields").contains(target)) {
                target += "_";
            }
            // (256-257) operator[] creates the target key (fields/constraints
            // objects themselves are KeyError domains via at()).
            record.at("fields")[target]          = child.at("fields").at(source);
            record.at("_ar_constraints")[target] = child.at("_ar_constraints").at(source);
            // (258-260)
            salts[target] = child.at("_cache_salt");
            json entry = json::array();
            entry.push_back(json(target));
            entry.push_back(task.at(1));
            entry.push_back(task.at(2));
            out_tasks.push_back(std::move(entry));
            names.push_back(std::move(target));
        }
        return names;
    };
    // (263) tasks = list(tasks) happened above (out_tasks copy); (265-277)
    // the per-band row loop: crop (pre-clamped in the reference), 2x
    // bicubic, the printed_line child request, the view-keyed stub log.
    for (const auto & [top, bottom] : *rows) {
        const rgb_bitmap view_raw = server_image_patterns::crop_clamped(
            image, 0, std::max(0, top - 3), image.width,
            std::min(image.height, bottom + 3));
        const rgb_bitmap view = resize_view_2x(view_raw);
        json child_fields = json::object();
        child_fields["printed_line"] = line_spec();
        json options = json::object();
        options["physical_row_view"] = true;
        options["identifier_view"]   = false;
        options["image_view_key"]    = "financial-line-v1:" + std::to_string(top) + ":" +
                                      std::to_string(bottom);
        json view_log = json::array();
        json view_entry = json::object();
        view_entry["width"]  = view.width;
        view_entry["height"] = view.height;
        view_entry["sha256"] = hash_sha256_hex(view.pixels.data(), view.pixels.size());
        view_log.push_back(std::move(view_entry));
        options["views"] = std::move(view_log);
        // The views channel (S3c): the row crop the log fingerprinted (the
        // reference's per-row image_views); copied - the crop is small.
        std::vector<rgb_bitmap> call_views;
        call_views.push_back(view);
        const std::vector<std::string> names = add(child_fields, options, &call_views);
        for (const std::string & name : names) {
            queries.push_back(json(name));
        }
    }
    // (278-300) the plans loop: presence gate per selected field, the
    // query_fields pop + task/record cleanup, the deep-copied spec.
    json plans = json::object();
    for (const auto & [name, kind] : selected) {
        const json & spec = request_fields.at(name); // present by construction
        // (281-288) the presence spec; instructions is str-or-missing here
        // (scope's isinstance gate), so the concatenation never crashes.
        json presence = json::object();
        presence["type"]     = "enum";
        json enum_vals = json::array();
        enum_vals.push_back(json(true));
        enum_vals.push_back(json(nullptr));
        presence["enum"]          = std::move(enum_vals);
        presence["nullable"]      = true;
        presence["instructions"] =
            presence_instructions(spec.contains("instructions")
                                      ? spec.at("instructions").get<std::string>()
                                      : std::string());
        // (289) the gate child request; [0] is unreachable-empty (the stub
        // returns one task per field - documented crash equivalent).
        json gate_fields = json::object();
        gate_fields[name] = presence;
        json gate_options = json::object();
        gate_options["physical_row_view"] = true;
        gate_options["identifier_view"]   = false;
        gate_options["image_view_key"]    = nullptr;
        gate_options["views"]             = nullptr;
        const std::vector<std::string> gate_names = add(gate_fields, gate_options, nullptr);
        if (gate_names.empty()) {
            throw std::logic_error("ifl: gate add returned no names (reference IndexError)");
        }
        const std::string gate = gate_names[0];
        // (290) previous = annotation["query_fields"] - COPIED, not
        // referenced: the child pop loop below erases from annotations
        // (L-20261216-02). pop() without default: the key is guaranteed by
        // the selected filter; at() throws the KeyError equivalent.
        const json previous = annotations.at(name).at("query_fields");
        annotations.at(name).erase("query_fields");
        // (291) tasks filter: drop {name, *previous} (order preserved).
        std::set<std::string> drop;
        drop.insert(name);
        for (const json & p : previous) {
            drop.insert(p.get<std::string>());
        }
        json survivors = json::array();
        for (const json & task : out_tasks) {
            if (!drop.count(task.at(0).get<std::string>())) {
                survivors.push_back(task);
            }
        }
        out_tasks = std::move(survivors);
        // (292-295) the child cleanup: fields pop has NO default (KeyError
        // domain - the table_rows precedent throws explicitly); the
        // constraints/annotations pops carry default None.
        for (const json & p : previous) {
            const std::string child = p.get<std::string>();
            if (!record.at("fields").contains(child)) {
                throw common_json_error("KeyError: " + child);
            }
            record.at("fields").erase(child);
            if (record.at("_ar_constraints").contains(child)) {
                record.at("_ar_constraints").erase(child);
            }
            if (annotations.contains(child)) {
                annotations.erase(child);
            }
        }
        // (296) the plan: kind + gate + deep copy of the spec.
        json plan = json::object();
        plan["kind"]     = kind;
        plan["presence"] = gate;
        plan["spec"]     = spec; // json copy is deep (deepcopy semantics)
        plans[name]      = std::move(plan);
    }
    // (297-304) record.update: existing keys replace in place, new keys
    // append in kwarg order (ordered_map assignment semantics match).
    record["_financial_line_queries"]  = std::move(queries);
    record["_financial_line_plans"]    = std::move(plans);
    record["_ar_tasks"]                = out_tasks;
    record["_ar_task_salts"]           = std::move(salts);
    record["_ar_prefix"]               = json::array();
    record["_ar_group_prefixes"]       = json::array();
    // (305) the final tasks binding returns with the mutated record.
    encoded.tasks = std::move(out_tasks);
    return encoded;
}

json ifl_assemble(const json & record, const json & predictions) {
    // (311-313) the queries gate: falsy (missing/empty) -> {}.
    const json empty_array = json::array();
    const json & queries = record.contains("_financial_line_queries")
                               ? record.at("_financial_line_queries")
                               : empty_array;
    if (!json_value_truthy(queries)) {
        return json::object();
    }
    // (314) copies: predictions[query] KeyError domain.
    std::vector<const json *> copies;
    for (const json & query : queries) {
        copies.push_back(&predictions.at(query.get<std::string>()));
    }
    // (315-323) the parse loop: str values through ifl_parse; pn_error
    // (ValueError/TypeError lineages) -> None + parse_valid false.
    std::vector<std::optional<std::pair<std::string, json>>> parsed;
    bool parse_valid = true;
    for (const json * answer : copies) {
        try {
            if (answer->contains("value") && answer->at("value").is_string()) {
                parsed.push_back(ifl_parse(answer->at("value")));
            } else {
                parsed.push_back(std::nullopt);
            }
        } catch (const pn_error & err) {
            (void) err;
            parsed.push_back(std::nullopt);
            parse_valid = false;
        }
    }
    // (325-392) the plans loop (KeyError domain: _financial_line_plans).
    const json & all_plans = record.at("_financial_line_plans");
    json result = json::object();
    for (auto pit = all_plans.begin(); pit != all_plans.end(); ++pit) {
        const std::string & name = pit.key();
        const json & plan = pit.value();
        const json & spec = plan.at("spec");
        const json & properties = spec.at("items").at("properties");
        // (328-333) the text/number property picks (insertion order; the
        // StopIteration domain is unreachable - scope guarantees one of
        // each; value["type"] KeyErrors transcribe through at()).
        std::string text_key;
        std::string number_key;
        bool have_text = false;
        bool have_number = false;
        for (auto it = properties.begin(); it != properties.end(); ++it) {
            const std::string & type = it.value().at("type").get<std::string>();
            if (!have_text && type == "text") {
                text_key = it.key();
                have_text = true;
            }
            if (!have_number && type == "number") {
                number_key = it.key();
                have_number = true;
            }
        }
        if (!have_text || !have_number) {
            throw std::logic_error("ifl: assemble next() StopIteration - missing property type");
        }
        const std::string kind = plan.at("kind").get<std::string>();
        // (334-338) the role-selected pairs (zip strict: same length).
        std::vector<std::pair<const json *, const std::pair<std::string, json> *>> selected;
        for (size_t i = 0; i < copies.size(); ++i) {
            const auto & row = parsed[i];
            if (row && ifl_role(row->first) == kind) {
                selected.emplace_back(copies[i], &row.value());
            }
        }
        // (339) the row values: {text: label, number: amount}.
        json values = json::array();
        for (const auto & [copy, row] : selected) {
            (void) copy;
            json value = json::object();
            value[text_key]   = row->first;
            value[number_key] = row->second;
            values.push_back(std::move(value));
        }
        // (340-348) presence + complete/valid + the max_items gate.
        const json & presence = predictions.at(plan.at("presence").get<std::string>());
        std::vector<const json *> relevant = copies;
        relevant.push_back(&presence);
        bool complete = true;
        for (const json * answer : relevant) {
            if (!answer->contains("complete") || !json_value_truthy(answer->at("complete"))) {
                complete = false;
                break;
            }
        }
        bool valid = parse_valid && complete;
        if (valid) {
            for (const json * answer : relevant) {
                if (!answer->contains("valid") || !json_value_truthy(answer->at("valid"))) {
                    valid = false;
                    break;
                }
            }
        }
        const int64_t maximum = spec.contains("max_items")
                                    ? spec.at("max_items").get<int64_t>()
                                    : image_rows_max_list_items;
        if (valid && static_cast<int64_t>(values.size()) > maximum) {
            valid = false;
        }
        // (349-353) the row validation: Draft202012Validator(ar.schema(
        // items)).validate per value; the first ValidationError clears it.
        if (valid) {
            const json schema = ar_schema(spec.at("items"));
            try {
                for (const json & value : values) {
                    pn_validate_schema(schema, value);
                }
            } catch (const pn_error & err) {
                if (err.type_name != "ValidationError") {
                    throw;
                }
                valid = false;
            }
        }
        // (354-368) the score gate: p_null a finite in-range number (bool
        // excluded); every copy's log_probability a finite non-positive
        // number. Non-finite values cannot travel through JSON (documented).
        const json & p_null = presence.at("p_null");
        bool scores_ok = p_null.is_number() && p_null.get<double>() >= 0.0 &&
                         p_null.get<double>() <= 1.0;
        if (scores_ok) {
            for (const json * answer : copies) {
                // missing -> the reference's answer.get() -> None -> type
                // gate fails -> the same ValueError (not a KeyError).
                if (!answer->contains("log_probability")) {
                    scores_ok = false;
                    break;
                }
                const json & lp = answer->at("log_probability");
                if (!lp.is_number() || lp.get<double>() > 0.0) {
                    scores_ok = false;
                    break;
                }
            }
        }
        if (!scores_ok) {
            throw pn_error("ValueError", "Invalid financial-line model scores");
        }
        // (369-374) event + probability: 1 - p_null when rows were selected,
        // p_null otherwise; the sum keeps int-vs-float promotion, then
        // + log(event) is double. event <= 0 -> None.
        const bool has_values = !values.empty();
        double event = 0.0;
        if (has_values) {
            event = p_null.is_number_integer()
                        ? static_cast<double>(1 - p_null.get<int64_t>())
                        : 1.0 - p_null.get<double>();
        } else {
            event = p_null.get<double>();
        }
        std::optional<double> probability;
        if (event > 0.0) {
            probability = sum_log_probability(copies) + std::log(event);
        }
        // (375-386) the answer dict (insertion order).
        json answer = json::object();
        answer["value"]             = std::move(values);
        answer["valid"]             = valid;
        answer["complete"]          = complete;
        answer["confidence"]        = 0.0;
        answer["confidence_method"] = "ar_literal_image_lines_and_scope_presence_probability";
        json confidences = json::array();
        json p_nulls = json::array();
        for (const auto & [copy, row] : selected) {
            (void) row;
            confidences.push_back(copy->at("confidence"));
            p_nulls.push_back(copy->at("p_null"));
        }
        answer["confidences"]    = std::move(confidences);
        answer["p_null"]         = p_null;
        answer["p_null_method"]  = "ar_parent_scope_presence_null_probability";
        answer["p_nulls"]        = std::move(p_nulls);
        json spans = json::array();
        for (size_t i = 0; i < selected.size(); ++i) {
            spans.push_back(json(nullptr));
        }
        answer["spans"] = std::move(spans);
        // (387-391) the probability update: log_probability appends,
        // confidence replaces in place (ordered_map assignment semantics).
        if (probability) {
            answer["log_probability"] = *probability;
            answer["confidence"]      = valid ? std::exp(*probability) : 0.0;
        }
        result[name] = std::move(answer);
    }
    // (393)
    return result;
}
