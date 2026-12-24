#pragma once

// D7 ph1 receipt_totals port - the LAST ph1 module (landing closes ph1).
// Reference: clairic_runtime/receipt_totals.py (555 lines, sha256 in the
// golden meta). Under orchestrator ruling (a′) 2026-12-16 the hybrid
// subset this module's prepare_task/validate_result hard-depend on
// (receipt_hybrid_inventory._from_sum_task / validate_result / inventory
// + transitive helpers) lands as its own leaf pair
// server-receipt-hybrid-inventory.{h,cpp} (row_omission precedent);
// that leaf includes this header for the shared surface below - the
// shared pattern engine, json layer and python mirrors live here, once.
// Helpers read: source_sums.py (eligible/prepare_task/validate_result +
// _CURRENCY_CODES), source_dates.py (candidates/_MONTH), ar.py
// (normalize_number/VERSION), grounding.py + model.py (via the committed
// shared surface). The Python reference is the golden oracle:
// tests/heuristics/gen_receipt_totals.py records its outputs;
// tests/test-receipt-totals.cpp replays the battery (hybrid-eligible
// cases included so the leaf subset is battery-verified; ph2 adds the
// module-native battery later).
//
// Public surface (receipt_totals.py line refs):
// - canonical() (88): json.dumps(sort_keys=True, ensure_ascii=False,
//   separators=(",", ":"), allow_nan=False).encode() - UTF-8 bytes; a
//   non-finite float raises ValueError "Out of range float values are not
//   JSON compliant".
// - eligible() (334): the sums.eligible record gate, then the receipt and
//   total phrase requirements and the compound-operation / round-each
//   negation scans over the instructions.
// - prepare_task() (343): json null == None. Legacy block-boolean packet
//   or hybrid paragraph packet (server_receipt_hybrid_inventory leaf);
//   hybrid gates: currency_compatible, empty
//   unresolved_fragments_without_numeric_candidates, <= MAX_BLOCKS tasks.
//   The legacy path wins whenever _blocks + _compatible_currencies accept.
// - supports_sum() (365): meet-in-the-middle subset-sum certificate over
//   the block amounts under the reference precision gate (<= 256), with
//   ar.normalize_number rounding agreement on both sides. json null ==
//   None. No consumer inside the reference tree - ported for API
//   completeness (the write-set contract lists it as public surface).
// - validate_result() (483): legacy per-block boolean validation (sum
//   delegated to sums.validate_result, then joint selection scores) or
//   hybrid dispatch on packet kind (server_receipt_hybrid_inventory leaf -
//   per-decision value/score/confidence/token-contract checks).
//
// Pattern engine: the module's 24 reference patterns run on a dedicated
// backtracking matcher (rt_regex below, implemented in the cpp; the shared
// regex VM lacks windowed search (pos/endpos), lookahead/lookbehind and
// the full Unicode ci fold, and the write-set forbids extending it).
// sre semantics the engine reproduces (probed on CPython 3.10.13; probe
// log in the generator meta):
// - ci fold is the full rule: tower (A-Z -> a-z, U+0130 -> i, U+212A -> k)
//   plus fixpoints (i <-> U+0131, s <-> U+017F) on class members and
//   literals; non-cased members match exactly.
// - \b is windowed: the before-side sees the full buffer (pos - 1 >= 0,
//   never bounded by the window start), the after-side is endpos-bounded.
// - Lookbehind matches before pos on the full buffer; lookahead is
//   endpos-bounded - at the limit a lookahead sees "nothing" (negative
//   succeeds, positive fails).
// - (?m) linebreak is U+000A only (full-BMP scan probe).
// - finditer restarts at the previous match end; zero-width matches advance
//   by one codepoint.
// - greedy repeats break out of the loop on an empty iteration (sre
//   REPEAT_MAX semantics) - no pattern in the module has an
//   empty-matchable child under +/*, so the documented min>0-empty-child
//   divergence is unreachable.
// - single-atom greedy repeats (* + ? {m,n} over one class/literal) take
//   an iterative run-length fast path (exact sre backtracking over the
//   run); composite-child repeats recurse per iteration - every such
//   window in the module is a <= 48cp gap or bounded by pattern structure.
//
// Documented domain limits (not gated; the battery stays in domain):
// 1. int literals beyond int64 are inexpressible in the port's json
//    domain: common_json::parse throws (out_of_range.406) on them, so
//    the battery stays inside int64 and the reference's exact-bignum
//    int classification lives outside the port domain.
// 2. supports_sum normalization rides through pn_normalize_number_decimal:
//    integral values beyond uint64 come back as doubles there (printed_
//    numbers' documented limit) where the reference keeps exact bignum
//    digits; the quantized-integer-beyond-int64 path raises inside pn.
// 3. str.upper() is mirrored per codepoint: ASCII a-z, U+0131 -> I,
//    U+017F -> S, U+00DF -> SS, everything else identity. Full Unicode
//    case expansions (ligatures, Greek) are outside the currency-run and
//    unit domains the module upper()es.
// 4. hybrid validate's per-decision score contract: a huge int
//    log_probability literal beyond int64 fails at common_json parse
//    time (limit 1), where the reference's math.isfinite(int)
//    OverflowError rejects the value with a message; both reject.
// 5. source_dates candidate spans are byte offsets in the committed port;
//    the module converts once per source to codepoint offsets (regex
//    matches sit on character boundaries, so the conversion is exact).
// 6. ar.normalize_number's identity passthrough for non-"number" spec
//    types is unreachable: sums.eligible gates spec type == "number"
//    before prepare_task can build the packet supports_sum re-validates.
// 7. The hybrid descriptor-uniqueness assert (receipt_hybrid_inventory.py:
//    265) is unreachable: paragraph spans are disjoint and occurrence ids
//    are unique N\d labels from one task.
// 8. fsum/isclose/exp are verbatim CPython 3.10.13 transcriptions
//    (mathmodule.c): the fsum partials algorithm including the
//    "intermediate overflow in fsum" OverflowError and the
//    "-inf + inf in fsum" ValueError; exp is the platform libm (the same
//    call the reference makes).
// 9. supports_sum catches every throw as the reference's five exception
//    classes (ArithmeticError/AttributeError/KeyError/TypeError/
//    ValueError): the port raises no exception class outside that set on
//    reachable inputs.

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "json.h"
#include "server-regex-vm.h"

namespace server_receipt_totals {

using json = common_json;
using server_regex_vm::u32;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;

// Wire constants (reference: MAX_BLOCKS et al., verbatim).
inline constexpr int64_t rt_max_blocks = 128;
inline constexpr int64_t rt_max_label_amount_gap = 24;
inline constexpr int64_t rt_max_support_blocks = 24;
inline constexpr int64_t rt_max_support_precision = 256;

// ------------------------------------------------------------ public API

// receipt_totals.py canonical() (88): the sorted compact dumps as UTF-8
// bytes; throws (ValueError message) on a non-finite float.
std::string canonical(const json & value);

// receipt_totals.py eligible() (334).
bool eligible(const json & record, const std::string & name,
              bool has_media = false);

// receipt_totals.py prepare_task() (343): json null == None.
json prepare_task(const json & record, const std::string & name,
                  bool has_media = false);

// receipt_totals.py supports_sum() (365): json null == None.
json supports_sum(const json & packet, const json & primary_value);

// receipt_totals.py validate_result() (483): hybrid kind dispatches to
// the server_receipt_hybrid_inventory leaf.
json validate_result(const json & packet, const json & decisions);

// ---------------------------------------- shared surface (both leaves)

// str(error) carrier - the same convention as server-source-sums.cpp: the
// payload is the Python str(error); an empty payload falls back to the
// class-name mirror ("Exception") at the catch sites.
struct py_error : std::runtime_error {
    explicit py_error(std::string msg) : std::runtime_error(std::move(msg)) {}
};

// Python type names for the json domain (json.loads / subscript / len /
// attribute error messages).
const char * py_typename(const json & v);

// The TypeError/KeyError/len-mirror throwers (message texts per type,
// probed against CPython 3.10.13).
[[noreturn]] void py_key_error(const std::string & key);
[[noreturn]] void py_subscript_error(const json & v);
[[noreturn]] void py_len_error(const json & v);

// Python truthiness over the json domain (dict/list/str len, number != 0,
// bool/null direct).
bool py_truthy(const json & v);

// str.strip() (Unicode whitespace) and the char-set variant.
std::string py_strip_default(std::string_view s);
std::string py_strip_chars(std::string_view s, std::u32string_view chars);

// Codepoint-domain slice -> UTF-8 string (Python slice semantics:
// clamped, inverted ranges empty).
std::string cp_slice_str(u32sv cps, size_t start, size_t end);

// sha256 of the UTF-8 bytes (hashlib.sha256(x.encode()).hexdigest()).
std::string sha256_hex(std::string_view bytes);

// json.dumps mirrors: compact = separators (",", ":"), default = the
// CPython defaults (", ", ": "). Both ensure_ascii=False.
std::string py_dumps_compact(const json & v);
std::string py_dumps_default(const json & v);

// json.loads mirrors over the codepoint domain (JSONDecodeError message +
// position reproduction). strict: the three JSON constants raise
// py_error("nonfinite_json") (the validate loops' parse_constant hook);
// default: nan/inf ride as the doubles CPython's default parse_constant
// produces (_selection_scores' raw parse). A non-str raw raises the
// TypeError message.
json py_loads_strict(std::string_view raw);
json py_loads_default(std::string_view raw);
[[noreturn]] void py_loads_type_error(const json & raw);

// math.fsum verbatim; throws py_error("intermediate overflow in fsum") /
// py_error("-inf + inf in fsum") like the reference.
double rt_fsum(const std::vector<double> & xs);
// math.isclose verbatim (tolerance sign check included).
bool rt_isclose(double a, double b, double rel_tol, double abs_tol);

// ------------------------------------------------------- pattern engine

// The module's dedicated backtracking matcher over the codepoint domain.
// Windows are [pos, endpos) with the documented sre boundary semantics;
// spans are codepoint offsets.
class rt_regex {
  public:
    using span = std::array<int64_t, 2>;
    static constexpr size_t npos = static_cast<size_t>(-1);

    explicit rt_regex(std::string pattern, bool ci = false,
                      bool multiline = false);
    ~rt_regex();

    // re.search(s, pos, endpos): leftmost match; npos endpos = end.
    std::optional<span> search(u32sv s, size_t pos = 0,
                               size_t endpos = npos) const;
    // re.finditer(s, pos, endpos): non-overlapping matches in order.
    std::vector<span> finditer(u32sv s, size_t pos = 0,
                               size_t endpos = npos) const;
    // re.match(s): anchored at position 0.
    std::optional<span> match(u32sv s) const;
    // re.fullmatch(s): anchored, consumes the whole string.
    bool fullmatch(u32sv s) const;
    // pattern.sub(repl, s): every non-overlapping match replaced by the
    // literal repl codepoints.
    u32s sub(u32sv s, u32sv repl) const;

  private:
    struct impl;
    std::unique_ptr<impl> m_impl;
};

// The compiled pattern table (reference names verbatim in the cpp; the
// hybrid leaf consumes the seven it shares).
const rt_regex & rt_re_receipt();           // _RECEIPT
const rt_regex & rt_re_requested_total();   // _REQUESTED_TOTAL
const rt_regex & rt_re_compound();          // _COMPOUND
const rt_regex & rt_re_round_each();        // _ROUND_EACH
const rt_regex & rt_re_total();             // _TOTAL
const rt_regex & rt_re_separator();         // _SEPARATOR
const rt_regex & rt_re_record();            // _RECORD
const rt_regex & rt_re_reference();         // _REFERENCE
const rt_regex & rt_re_measurement();       // _MEASUREMENT
const rt_regex & rt_re_distance_rate();     // _DISTANCE_RATE
const rt_regex & rt_re_card_reference();    // _CARD_REFERENCE
const rt_regex & rt_re_confirmation();      // _CONFIRMATION
const rt_regex & rt_re_clock();             // _CLOCK
const rt_regex & rt_re_short_date();        // _SHORT_DATE
const rt_regex & rt_re_date_cell();         // _DATE_CELL
const rt_regex & rt_re_component();         // _COMPONENT
const rt_regex & rt_re_component_connector();  // _COMPONENT_CONNECTOR
const rt_regex & rt_re_amount_gap();        // _AMOUNT_GAP
const rt_regex & rt_re_bridge();            // _BRIDGE
const rt_regex & rt_re_currency_code();     // _CURRENCY_CODE

// ------------------------------------------- battery-exposed internals

// _paragraphs(): paragraph (start, end) codepoint pairs in source order.
std::vector<std::array<int64_t, 2>> rt_paragraphs(const std::string & source);
// receipt_hybrid_inventory.metadata_spans(): metadata spans, codepoints
// (the shared implementation _blocks and the hybrid leaf both use).
std::vector<std::array<int64_t, 2>> rt_metadata_spans(const std::string & source);
// _blocks(): json array or null. paragraphs: null = derive from source,
// else an explicit array of [start, end] pairs (the hybrid override).
json rt_blocks(const json & task,
               const std::vector<std::array<int64_t, 2>> * paragraphs = nullptr);
// _compatible_currencies(task, blocks).
bool rt_compatible_currencies(const json & task, const json & blocks);

// dict[key] / list[i] access with the reference's KeyError/IndexError/
// TypeError mirrors (both leaves share these).
const json & jsub(const json & v, const char * key);
const json & jidx(const json & v, size_t i);

// non_amount(item): a metadata span swallows the candidate's left edge
// (receipt_totals._blocks and receipt_hybrid_inventory.inventory share
// the same closure logic).
bool non_amount_item(const json & item, u32sv src,
                     const std::vector<std::array<int64_t, 2>> & metadata);

// _selection_scores(): json object or null (None). expected: the
// occurrence-id list in packet order.
json rt_selection_scores(const json & decisions,
                         const std::vector<std::string> & expected);
// receipt_totals._from_sum_task(task): json null == None.
json rt_from_sum_task_legacy(const json & task);

}  // namespace server_receipt_totals