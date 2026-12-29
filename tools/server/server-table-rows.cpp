// D7 ph2 S11e Cluster A table_rows port - see server-table-rows.h for the
// surface, error contract and documented limits. Reference:
// clairic_runtime/table_rows.py @ sha256 in tests/goldens/table-rows.json.

#include "server-table-rows.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "server-ar-schema.h"
#include "server-html-rows.h"
#include "server-printed-numbers.h"
#include "server-regex-vm.h"
#include "server-unicode-classes.h"

using server_regex_vm::u32;
using server_regex_vm::u32s;
using server_regex_vm::u32sv;
using server_regex_vm::utf8_decode;
using server_regex_vm::utf8_encode;

// The shared pn_validate_schema (server-printed-numbers.cpp): the port of
// printed_numbers.py:120's Draft202012Validator(ar.schema(spec)).validate -
// the identical validation call table_rows makes through is_valid().
// Declaration lands in server-printed-numbers.h (reported to Main 2026-12-16).
void pn_validate_schema(const json & schema, const json & v);

namespace {

// ------------------------------------------------------------------ u32 kit

// re.IGNORECASE fold: ASCII + U+017F (the committed py_ci_fold precedent).
u32 ci_fold(u32 cp) {
    if (cp >= U'A' && cp <= U'Z') {
        return cp + 32;
    }
    if (cp == 0x017f) {
        return U's';
    }
    return cp;
}

u32s ci_folded(u32s s) {
    for (u32 & c : s) {
        c = ci_fold(c);
    }
    return s;
}

// ci literal compare of lit (folded at build) at position i.
bool ci_lit_at(u32sv s, size_t i, u32sv lit_folded) {
    if (i + lit_folded.size() > s.size()) {
        return false;
    }
    for (size_t k = 0; k < lit_folded.size(); ++k) {
        if (ci_fold(s[i + k]) != lit_folded[k]) {
            return false;
        }
    }
    return true;
}

bool is_word(u32 cp) {
    return unicode_classes::uc_word(cp);
}

// \b before a word-start literal at i.
bool word_boundary_before(u32sv s, size_t i) {
    return i == 0 || !is_word(s[i - 1]);
}

// \b after a word-end literal ending at end (exclusive).
bool word_boundary_after(u32sv s, size_t end) {
    return end == s.size() || !is_word(s[end]);
}


// str.find (Python): leftmost codepoint index or -1.
long long py_find(u32sv hay, u32sv needle) {
    if (needle.empty()) {
        return 0;
    }
    size_t p = hay.find(needle);
    return p == u32s::npos ? -1 : static_cast<long long>(p);
}

// str.count (Python): non-overlapping occurrences (needle non-empty at
// every reference call site; empty needle -> size+1 by Python semantics).
size_t py_count(u32sv hay, u32sv needle) {
    if (needle.empty()) {
        return hay.size() + 1;
    }
    size_t n = 0;
    size_t pos = 0;
    while (true) {
        size_t p = hay.find(needle, pos);
        if (p == u32s::npos) {
            break;
        }
        ++n;
        pos = p + needle.size();
    }
    return n;
}

// str.strip(): trim the uc_space set (== Python str.isspace, probed).
u32s py_strip(u32sv s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && unicode_classes::uc_space(s[b])) {
        ++b;
    }
    while (e > b && unicode_classes::uc_space(s[e - 1])) {
        --e;
    }
    return u32s(s.substr(b, e - b));
}

// str.rstrip(chars): trim trailing members of chars.
u32s py_rstrip_chars(u32sv s, u32sv chars) {
    size_t e = s.size();
    while (e > 0) {
        bool hit = false;
        for (u32 c : chars) {
            if (s[e - 1] == c) {
                --e;
                hit = true;
                break;
            }
        }
        if (!hit) {
            break;
        }
    }
    return u32s(s.substr(0, e));
}

// Python truthiness for json values (the server-source-rows pattern).
bool py_truthy(const json & v) {
    if (v.is_null()) {
        return false;
    }
    if (v.is_boolean()) {
        return v.get<bool>();
    }
    if (v.is_number_integer()) {
        return v.get<int64_t>() != 0;
    }
    if (v.is_number_float()) {
        return v.get<double>() != 0.0;
    }
    if (v.is_string()) {
        return !v.get<std::string>().empty();
    }
    if (v.is_array()) {
        return v.size() > 0;
    }
    if (v.is_object()) {
        return v.size() > 0;
    }
    return false;
}

// str.splitlines(keepends=True) over codepoints: \n \r \r\n \v \f \x1c
// \x1d \x1e NEL LS PS are boundaries (the server-source-rows boundary set,
// in the codepoint domain).
std::vector<u32s> py_splitlines(u32sv s) {
    std::vector<u32s> out;
    size_t start = 0;
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 0;
        u32 c = s[i];
        if (c == U'\n' || c == U'\v' || c == U'\f' || c == U'\x1c' || c == U'\x1d' ||
            c == U'\x1e' || c == U'\x85' || c == U'\u2028' || c == U'\u2029') {
            len = 1;
        } else if (c == U'\r') {
            len = (i + 1 < s.size() && s[i + 1] == U'\n') ? 2 : 1;
        }
        if (len) {
            out.emplace_back(s.substr(start, i - start + len));
            i += len;
            start = i;
        } else {
            ++i;
        }
    }
    if (start < s.size()) {
        out.emplace_back(s.substr(start));
    }
    return out;
}

// ------------------------------------------------------------ casefold kit

struct casefold_entry {
    u32 cp;
    const char * repl;  // UTF-8 replacement text
};

// GENERATED by tests/heuristics/gen_table_rows.py --emit-casefold from
// CPython 3.10.13 (codepoints where str.casefold() != identity; the
// per-codepoint model is probe-verified). Do not hand-edit between the
// markers.
// CASEFOLD-TABLE-BEGIN
static const casefold_entry k_casefold[] = {
    {0x0041, "a"},
    {0x0042, "b"},
    {0x0043, "c"},
    {0x0044, "d"},
    {0x0045, "e"},
    {0x0046, "f"},
    {0x0047, "g"},
    {0x0048, "h"},
    {0x0049, "i"},
    {0x004A, "j"},
    {0x004B, "k"},
    {0x004C, "l"},
    {0x004D, "m"},
    {0x004E, "n"},
    {0x004F, "o"},
    {0x0050, "p"},
    {0x0051, "q"},
    {0x0052, "r"},
    {0x0053, "s"},
    {0x0054, "t"},
    {0x0055, "u"},
    {0x0056, "v"},
    {0x0057, "w"},
    {0x0058, "x"},
    {0x0059, "y"},
    {0x005A, "z"},
    {0x00B5, "μ"},
    {0x00C0, "à"},
    {0x00C1, "á"},
    {0x00C2, "â"},
    {0x00C3, "ã"},
    {0x00C4, "ä"},
    {0x00C5, "å"},
    {0x00C6, "æ"},
    {0x00C7, "ç"},
    {0x00C8, "è"},
    {0x00C9, "é"},
    {0x00CA, "ê"},
    {0x00CB, "ë"},
    {0x00CC, "ì"},
    {0x00CD, "í"},
    {0x00CE, "î"},
    {0x00CF, "ï"},
    {0x00D0, "ð"},
    {0x00D1, "ñ"},
    {0x00D2, "ò"},
    {0x00D3, "ó"},
    {0x00D4, "ô"},
    {0x00D5, "õ"},
    {0x00D6, "ö"},
    {0x00D8, "ø"},
    {0x00D9, "ù"},
    {0x00DA, "ú"},
    {0x00DB, "û"},
    {0x00DC, "ü"},
    {0x00DD, "ý"},
    {0x00DE, "þ"},
    {0x00DF, "ss"},
    {0x0100, "ā"},
    {0x0102, "ă"},
    {0x0104, "ą"},
    {0x0106, "ć"},
    {0x0108, "ĉ"},
    {0x010A, "ċ"},
    {0x010C, "č"},
    {0x010E, "ď"},
    {0x0110, "đ"},
    {0x0112, "ē"},
    {0x0114, "ĕ"},
    {0x0116, "ė"},
    {0x0118, "ę"},
    {0x011A, "ě"},
    {0x011C, "ĝ"},
    {0x011E, "ğ"},
    {0x0120, "ġ"},
    {0x0122, "ģ"},
    {0x0124, "ĥ"},
    {0x0126, "ħ"},
    {0x0128, "ĩ"},
    {0x012A, "ī"},
    {0x012C, "ĭ"},
    {0x012E, "į"},
    {0x0130, "i̇"},
    {0x0132, "ĳ"},
    {0x0134, "ĵ"},
    {0x0136, "ķ"},
    {0x0139, "ĺ"},
    {0x013B, "ļ"},
    {0x013D, "ľ"},
    {0x013F, "ŀ"},
    {0x0141, "ł"},
    {0x0143, "ń"},
    {0x0145, "ņ"},
    {0x0147, "ň"},
    {0x0149, "ʼn"},
    {0x014A, "ŋ"},
    {0x014C, "ō"},
    {0x014E, "ŏ"},
    {0x0150, "ő"},
    {0x0152, "œ"},
    {0x0154, "ŕ"},
    {0x0156, "ŗ"},
    {0x0158, "ř"},
    {0x015A, "ś"},
    {0x015C, "ŝ"},
    {0x015E, "ş"},
    {0x0160, "š"},
    {0x0162, "ţ"},
    {0x0164, "ť"},
    {0x0166, "ŧ"},
    {0x0168, "ũ"},
    {0x016A, "ū"},
    {0x016C, "ŭ"},
    {0x016E, "ů"},
    {0x0170, "ű"},
    {0x0172, "ų"},
    {0x0174, "ŵ"},
    {0x0176, "ŷ"},
    {0x0178, "ÿ"},
    {0x0179, "ź"},
    {0x017B, "ż"},
    {0x017D, "ž"},
    {0x017F, "s"},
    {0x0181, "ɓ"},
    {0x0182, "ƃ"},
    {0x0184, "ƅ"},
    {0x0186, "ɔ"},
    {0x0187, "ƈ"},
    {0x0189, "ɖ"},
    {0x018A, "ɗ"},
    {0x018B, "ƌ"},
    {0x018E, "ǝ"},
    {0x018F, "ə"},
    {0x0190, "ɛ"},
    {0x0191, "ƒ"},
    {0x0193, "ɠ"},
    {0x0194, "ɣ"},
    {0x0196, "ɩ"},
    {0x0197, "ɨ"},
    {0x0198, "ƙ"},
    {0x019C, "ɯ"},
    {0x019D, "ɲ"},
    {0x019F, "ɵ"},
    {0x01A0, "ơ"},
    {0x01A2, "ƣ"},
    {0x01A4, "ƥ"},
    {0x01A6, "ʀ"},
    {0x01A7, "ƨ"},
    {0x01A9, "ʃ"},
    {0x01AC, "ƭ"},
    {0x01AE, "ʈ"},
    {0x01AF, "ư"},
    {0x01B1, "ʊ"},
    {0x01B2, "ʋ"},
    {0x01B3, "ƴ"},
    {0x01B5, "ƶ"},
    {0x01B7, "ʒ"},
    {0x01B8, "ƹ"},
    {0x01BC, "ƽ"},
    {0x01C4, "ǆ"},
    {0x01C5, "ǆ"},
    {0x01C7, "ǉ"},
    {0x01C8, "ǉ"},
    {0x01CA, "ǌ"},
    {0x01CB, "ǌ"},
    {0x01CD, "ǎ"},
    {0x01CF, "ǐ"},
    {0x01D1, "ǒ"},
    {0x01D3, "ǔ"},
    {0x01D5, "ǖ"},
    {0x01D7, "ǘ"},
    {0x01D9, "ǚ"},
    {0x01DB, "ǜ"},
    {0x01DE, "ǟ"},
    {0x01E0, "ǡ"},
    {0x01E2, "ǣ"},
    {0x01E4, "ǥ"},
    {0x01E6, "ǧ"},
    {0x01E8, "ǩ"},
    {0x01EA, "ǫ"},
    {0x01EC, "ǭ"},
    {0x01EE, "ǯ"},
    {0x01F0, "ǰ"},
    {0x01F1, "ǳ"},
    {0x01F2, "ǳ"},
    {0x01F4, "ǵ"},
    {0x01F6, "ƕ"},
    {0x01F7, "ƿ"},
    {0x01F8, "ǹ"},
    {0x01FA, "ǻ"},
    {0x01FC, "ǽ"},
    {0x01FE, "ǿ"},
    {0x0200, "ȁ"},
    {0x0202, "ȃ"},
    {0x0204, "ȅ"},
    {0x0206, "ȇ"},
    {0x0208, "ȉ"},
    {0x020A, "ȋ"},
    {0x020C, "ȍ"},
    {0x020E, "ȏ"},
    {0x0210, "ȑ"},
    {0x0212, "ȓ"},
    {0x0214, "ȕ"},
    {0x0216, "ȗ"},
    {0x0218, "ș"},
    {0x021A, "ț"},
    {0x021C, "ȝ"},
    {0x021E, "ȟ"},
    {0x0220, "ƞ"},
    {0x0222, "ȣ"},
    {0x0224, "ȥ"},
    {0x0226, "ȧ"},
    {0x0228, "ȩ"},
    {0x022A, "ȫ"},
    {0x022C, "ȭ"},
    {0x022E, "ȯ"},
    {0x0230, "ȱ"},
    {0x0232, "ȳ"},
    {0x023A, "ⱥ"},
    {0x023B, "ȼ"},
    {0x023D, "ƚ"},
    {0x023E, "ⱦ"},
    {0x0241, "ɂ"},
    {0x0243, "ƀ"},
    {0x0244, "ʉ"},
    {0x0245, "ʌ"},
    {0x0246, "ɇ"},
    {0x0248, "ɉ"},
    {0x024A, "ɋ"},
    {0x024C, "ɍ"},
    {0x024E, "ɏ"},
    {0x0345, "ι"},
    {0x0370, "ͱ"},
    {0x0372, "ͳ"},
    {0x0376, "ͷ"},
    {0x037F, "ϳ"},
    {0x0386, "ά"},
    {0x0388, "έ"},
    {0x0389, "ή"},
    {0x038A, "ί"},
    {0x038C, "ό"},
    {0x038E, "ύ"},
    {0x038F, "ώ"},
    {0x0390, "ΐ"},
    {0x0391, "α"},
    {0x0392, "β"},
    {0x0393, "γ"},
    {0x0394, "δ"},
    {0x0395, "ε"},
    {0x0396, "ζ"},
    {0x0397, "η"},
    {0x0398, "θ"},
    {0x0399, "ι"},
    {0x039A, "κ"},
    {0x039B, "λ"},
    {0x039C, "μ"},
    {0x039D, "ν"},
    {0x039E, "ξ"},
    {0x039F, "ο"},
    {0x03A0, "π"},
    {0x03A1, "ρ"},
    {0x03A3, "σ"},
    {0x03A4, "τ"},
    {0x03A5, "υ"},
    {0x03A6, "φ"},
    {0x03A7, "χ"},
    {0x03A8, "ψ"},
    {0x03A9, "ω"},
    {0x03AA, "ϊ"},
    {0x03AB, "ϋ"},
    {0x03B0, "ΰ"},
    {0x03C2, "σ"},
    {0x03CF, "ϗ"},
    {0x03D0, "β"},
    {0x03D1, "θ"},
    {0x03D5, "φ"},
    {0x03D6, "π"},
    {0x03D8, "ϙ"},
    {0x03DA, "ϛ"},
    {0x03DC, "ϝ"},
    {0x03DE, "ϟ"},
    {0x03E0, "ϡ"},
    {0x03E2, "ϣ"},
    {0x03E4, "ϥ"},
    {0x03E6, "ϧ"},
    {0x03E8, "ϩ"},
    {0x03EA, "ϫ"},
    {0x03EC, "ϭ"},
    {0x03EE, "ϯ"},
    {0x03F0, "κ"},
    {0x03F1, "ρ"},
    {0x03F4, "θ"},
    {0x03F5, "ε"},
    {0x03F7, "ϸ"},
    {0x03F9, "ϲ"},
    {0x03FA, "ϻ"},
    {0x03FD, "ͻ"},
    {0x03FE, "ͼ"},
    {0x03FF, "ͽ"},
    {0x0400, "ѐ"},
    {0x0401, "ё"},
    {0x0402, "ђ"},
    {0x0403, "ѓ"},
    {0x0404, "є"},
    {0x0405, "ѕ"},
    {0x0406, "і"},
    {0x0407, "ї"},
    {0x0408, "ј"},
    {0x0409, "љ"},
    {0x040A, "њ"},
    {0x040B, "ћ"},
    {0x040C, "ќ"},
    {0x040D, "ѝ"},
    {0x040E, "ў"},
    {0x040F, "џ"},
    {0x0410, "а"},
    {0x0411, "б"},
    {0x0412, "в"},
    {0x0413, "г"},
    {0x0414, "д"},
    {0x0415, "е"},
    {0x0416, "ж"},
    {0x0417, "з"},
    {0x0418, "и"},
    {0x0419, "й"},
    {0x041A, "к"},
    {0x041B, "л"},
    {0x041C, "м"},
    {0x041D, "н"},
    {0x041E, "о"},
    {0x041F, "п"},
    {0x0420, "р"},
    {0x0421, "с"},
    {0x0422, "т"},
    {0x0423, "у"},
    {0x0424, "ф"},
    {0x0425, "х"},
    {0x0426, "ц"},
    {0x0427, "ч"},
    {0x0428, "ш"},
    {0x0429, "щ"},
    {0x042A, "ъ"},
    {0x042B, "ы"},
    {0x042C, "ь"},
    {0x042D, "э"},
    {0x042E, "ю"},
    {0x042F, "я"},
    {0x0460, "ѡ"},
    {0x0462, "ѣ"},
    {0x0464, "ѥ"},
    {0x0466, "ѧ"},
    {0x0468, "ѩ"},
    {0x046A, "ѫ"},
    {0x046C, "ѭ"},
    {0x046E, "ѯ"},
    {0x0470, "ѱ"},
    {0x0472, "ѳ"},
    {0x0474, "ѵ"},
    {0x0476, "ѷ"},
    {0x0478, "ѹ"},
    {0x047A, "ѻ"},
    {0x047C, "ѽ"},
    {0x047E, "ѿ"},
    {0x0480, "ҁ"},
    {0x048A, "ҋ"},
    {0x048C, "ҍ"},
    {0x048E, "ҏ"},
    {0x0490, "ґ"},
    {0x0492, "ғ"},
    {0x0494, "ҕ"},
    {0x0496, "җ"},
    {0x0498, "ҙ"},
    {0x049A, "қ"},
    {0x049C, "ҝ"},
    {0x049E, "ҟ"},
    {0x04A0, "ҡ"},
    {0x04A2, "ң"},
    {0x04A4, "ҥ"},
    {0x04A6, "ҧ"},
    {0x04A8, "ҩ"},
    {0x04AA, "ҫ"},
    {0x04AC, "ҭ"},
    {0x04AE, "ү"},
    {0x04B0, "ұ"},
    {0x04B2, "ҳ"},
    {0x04B4, "ҵ"},
    {0x04B6, "ҷ"},
    {0x04B8, "ҹ"},
    {0x04BA, "һ"},
    {0x04BC, "ҽ"},
    {0x04BE, "ҿ"},
    {0x04C0, "ӏ"},
    {0x04C1, "ӂ"},
    {0x04C3, "ӄ"},
    {0x04C5, "ӆ"},
    {0x04C7, "ӈ"},
    {0x04C9, "ӊ"},
    {0x04CB, "ӌ"},
    {0x04CD, "ӎ"},
    {0x04D0, "ӑ"},
    {0x04D2, "ӓ"},
    {0x04D4, "ӕ"},
    {0x04D6, "ӗ"},
    {0x04D8, "ә"},
    {0x04DA, "ӛ"},
    {0x04DC, "ӝ"},
    {0x04DE, "ӟ"},
    {0x04E0, "ӡ"},
    {0x04E2, "ӣ"},
    {0x04E4, "ӥ"},
    {0x04E6, "ӧ"},
    {0x04E8, "ө"},
    {0x04EA, "ӫ"},
    {0x04EC, "ӭ"},
    {0x04EE, "ӯ"},
    {0x04F0, "ӱ"},
    {0x04F2, "ӳ"},
    {0x04F4, "ӵ"},
    {0x04F6, "ӷ"},
    {0x04F8, "ӹ"},
    {0x04FA, "ӻ"},
    {0x04FC, "ӽ"},
    {0x04FE, "ӿ"},
    {0x0500, "ԁ"},
    {0x0502, "ԃ"},
    {0x0504, "ԅ"},
    {0x0506, "ԇ"},
    {0x0508, "ԉ"},
    {0x050A, "ԋ"},
    {0x050C, "ԍ"},
    {0x050E, "ԏ"},
    {0x0510, "ԑ"},
    {0x0512, "ԓ"},
    {0x0514, "ԕ"},
    {0x0516, "ԗ"},
    {0x0518, "ԙ"},
    {0x051A, "ԛ"},
    {0x051C, "ԝ"},
    {0x051E, "ԟ"},
    {0x0520, "ԡ"},
    {0x0522, "ԣ"},
    {0x0524, "ԥ"},
    {0x0526, "ԧ"},
    {0x0528, "ԩ"},
    {0x052A, "ԫ"},
    {0x052C, "ԭ"},
    {0x052E, "ԯ"},
    {0x0531, "ա"},
    {0x0532, "բ"},
    {0x0533, "գ"},
    {0x0534, "դ"},
    {0x0535, "ե"},
    {0x0536, "զ"},
    {0x0537, "է"},
    {0x0538, "ը"},
    {0x0539, "թ"},
    {0x053A, "ժ"},
    {0x053B, "ի"},
    {0x053C, "լ"},
    {0x053D, "խ"},
    {0x053E, "ծ"},
    {0x053F, "կ"},
    {0x0540, "հ"},
    {0x0541, "ձ"},
    {0x0542, "ղ"},
    {0x0543, "ճ"},
    {0x0544, "մ"},
    {0x0545, "յ"},
    {0x0546, "ն"},
    {0x0547, "շ"},
    {0x0548, "ո"},
    {0x0549, "չ"},
    {0x054A, "պ"},
    {0x054B, "ջ"},
    {0x054C, "ռ"},
    {0x054D, "ս"},
    {0x054E, "վ"},
    {0x054F, "տ"},
    {0x0550, "ր"},
    {0x0551, "ց"},
    {0x0552, "ւ"},
    {0x0553, "փ"},
    {0x0554, "ք"},
    {0x0555, "օ"},
    {0x0556, "ֆ"},
    {0x0587, "եւ"},
    {0x10A0, "ⴀ"},
    {0x10A1, "ⴁ"},
    {0x10A2, "ⴂ"},
    {0x10A3, "ⴃ"},
    {0x10A4, "ⴄ"},
    {0x10A5, "ⴅ"},
    {0x10A6, "ⴆ"},
    {0x10A7, "ⴇ"},
    {0x10A8, "ⴈ"},
    {0x10A9, "ⴉ"},
    {0x10AA, "ⴊ"},
    {0x10AB, "ⴋ"},
    {0x10AC, "ⴌ"},
    {0x10AD, "ⴍ"},
    {0x10AE, "ⴎ"},
    {0x10AF, "ⴏ"},
    {0x10B0, "ⴐ"},
    {0x10B1, "ⴑ"},
    {0x10B2, "ⴒ"},
    {0x10B3, "ⴓ"},
    {0x10B4, "ⴔ"},
    {0x10B5, "ⴕ"},
    {0x10B6, "ⴖ"},
    {0x10B7, "ⴗ"},
    {0x10B8, "ⴘ"},
    {0x10B9, "ⴙ"},
    {0x10BA, "ⴚ"},
    {0x10BB, "ⴛ"},
    {0x10BC, "ⴜ"},
    {0x10BD, "ⴝ"},
    {0x10BE, "ⴞ"},
    {0x10BF, "ⴟ"},
    {0x10C0, "ⴠ"},
    {0x10C1, "ⴡ"},
    {0x10C2, "ⴢ"},
    {0x10C3, "ⴣ"},
    {0x10C4, "ⴤ"},
    {0x10C5, "ⴥ"},
    {0x10C7, "ⴧ"},
    {0x10CD, "ⴭ"},
    {0x13F8, "Ᏸ"},
    {0x13F9, "Ᏹ"},
    {0x13FA, "Ᏺ"},
    {0x13FB, "Ᏻ"},
    {0x13FC, "Ᏼ"},
    {0x13FD, "Ᏽ"},
    {0x1C80, "в"},
    {0x1C81, "д"},
    {0x1C82, "о"},
    {0x1C83, "с"},
    {0x1C84, "т"},
    {0x1C85, "т"},
    {0x1C86, "ъ"},
    {0x1C87, "ѣ"},
    {0x1C88, "ꙋ"},
    {0x1C90, "ა"},
    {0x1C91, "ბ"},
    {0x1C92, "გ"},
    {0x1C93, "დ"},
    {0x1C94, "ე"},
    {0x1C95, "ვ"},
    {0x1C96, "ზ"},
    {0x1C97, "თ"},
    {0x1C98, "ი"},
    {0x1C99, "კ"},
    {0x1C9A, "ლ"},
    {0x1C9B, "მ"},
    {0x1C9C, "ნ"},
    {0x1C9D, "ო"},
    {0x1C9E, "პ"},
    {0x1C9F, "ჟ"},
    {0x1CA0, "რ"},
    {0x1CA1, "ს"},
    {0x1CA2, "ტ"},
    {0x1CA3, "უ"},
    {0x1CA4, "ფ"},
    {0x1CA5, "ქ"},
    {0x1CA6, "ღ"},
    {0x1CA7, "ყ"},
    {0x1CA8, "შ"},
    {0x1CA9, "ჩ"},
    {0x1CAA, "ც"},
    {0x1CAB, "ძ"},
    {0x1CAC, "წ"},
    {0x1CAD, "ჭ"},
    {0x1CAE, "ხ"},
    {0x1CAF, "ჯ"},
    {0x1CB0, "ჰ"},
    {0x1CB1, "ჱ"},
    {0x1CB2, "ჲ"},
    {0x1CB3, "ჳ"},
    {0x1CB4, "ჴ"},
    {0x1CB5, "ჵ"},
    {0x1CB6, "ჶ"},
    {0x1CB7, "ჷ"},
    {0x1CB8, "ჸ"},
    {0x1CB9, "ჹ"},
    {0x1CBA, "ჺ"},
    {0x1CBD, "ჽ"},
    {0x1CBE, "ჾ"},
    {0x1CBF, "ჿ"},
    {0x1E00, "ḁ"},
    {0x1E02, "ḃ"},
    {0x1E04, "ḅ"},
    {0x1E06, "ḇ"},
    {0x1E08, "ḉ"},
    {0x1E0A, "ḋ"},
    {0x1E0C, "ḍ"},
    {0x1E0E, "ḏ"},
    {0x1E10, "ḑ"},
    {0x1E12, "ḓ"},
    {0x1E14, "ḕ"},
    {0x1E16, "ḗ"},
    {0x1E18, "ḙ"},
    {0x1E1A, "ḛ"},
    {0x1E1C, "ḝ"},
    {0x1E1E, "ḟ"},
    {0x1E20, "ḡ"},
    {0x1E22, "ḣ"},
    {0x1E24, "ḥ"},
    {0x1E26, "ḧ"},
    {0x1E28, "ḩ"},
    {0x1E2A, "ḫ"},
    {0x1E2C, "ḭ"},
    {0x1E2E, "ḯ"},
    {0x1E30, "ḱ"},
    {0x1E32, "ḳ"},
    {0x1E34, "ḵ"},
    {0x1E36, "ḷ"},
    {0x1E38, "ḹ"},
    {0x1E3A, "ḻ"},
    {0x1E3C, "ḽ"},
    {0x1E3E, "ḿ"},
    {0x1E40, "ṁ"},
    {0x1E42, "ṃ"},
    {0x1E44, "ṅ"},
    {0x1E46, "ṇ"},
    {0x1E48, "ṉ"},
    {0x1E4A, "ṋ"},
    {0x1E4C, "ṍ"},
    {0x1E4E, "ṏ"},
    {0x1E50, "ṑ"},
    {0x1E52, "ṓ"},
    {0x1E54, "ṕ"},
    {0x1E56, "ṗ"},
    {0x1E58, "ṙ"},
    {0x1E5A, "ṛ"},
    {0x1E5C, "ṝ"},
    {0x1E5E, "ṟ"},
    {0x1E60, "ṡ"},
    {0x1E62, "ṣ"},
    {0x1E64, "ṥ"},
    {0x1E66, "ṧ"},
    {0x1E68, "ṩ"},
    {0x1E6A, "ṫ"},
    {0x1E6C, "ṭ"},
    {0x1E6E, "ṯ"},
    {0x1E70, "ṱ"},
    {0x1E72, "ṳ"},
    {0x1E74, "ṵ"},
    {0x1E76, "ṷ"},
    {0x1E78, "ṹ"},
    {0x1E7A, "ṻ"},
    {0x1E7C, "ṽ"},
    {0x1E7E, "ṿ"},
    {0x1E80, "ẁ"},
    {0x1E82, "ẃ"},
    {0x1E84, "ẅ"},
    {0x1E86, "ẇ"},
    {0x1E88, "ẉ"},
    {0x1E8A, "ẋ"},
    {0x1E8C, "ẍ"},
    {0x1E8E, "ẏ"},
    {0x1E90, "ẑ"},
    {0x1E92, "ẓ"},
    {0x1E94, "ẕ"},
    {0x1E96, "ẖ"},
    {0x1E97, "ẗ"},
    {0x1E98, "ẘ"},
    {0x1E99, "ẙ"},
    {0x1E9A, "aʾ"},
    {0x1E9B, "ṡ"},
    {0x1E9E, "ss"},
    {0x1EA0, "ạ"},
    {0x1EA2, "ả"},
    {0x1EA4, "ấ"},
    {0x1EA6, "ầ"},
    {0x1EA8, "ẩ"},
    {0x1EAA, "ẫ"},
    {0x1EAC, "ậ"},
    {0x1EAE, "ắ"},
    {0x1EB0, "ằ"},
    {0x1EB2, "ẳ"},
    {0x1EB4, "ẵ"},
    {0x1EB6, "ặ"},
    {0x1EB8, "ẹ"},
    {0x1EBA, "ẻ"},
    {0x1EBC, "ẽ"},
    {0x1EBE, "ế"},
    {0x1EC0, "ề"},
    {0x1EC2, "ể"},
    {0x1EC4, "ễ"},
    {0x1EC6, "ệ"},
    {0x1EC8, "ỉ"},
    {0x1ECA, "ị"},
    {0x1ECC, "ọ"},
    {0x1ECE, "ỏ"},
    {0x1ED0, "ố"},
    {0x1ED2, "ồ"},
    {0x1ED4, "ổ"},
    {0x1ED6, "ỗ"},
    {0x1ED8, "ộ"},
    {0x1EDA, "ớ"},
    {0x1EDC, "ờ"},
    {0x1EDE, "ở"},
    {0x1EE0, "ỡ"},
    {0x1EE2, "ợ"},
    {0x1EE4, "ụ"},
    {0x1EE6, "ủ"},
    {0x1EE8, "ứ"},
    {0x1EEA, "ừ"},
    {0x1EEC, "ử"},
    {0x1EEE, "ữ"},
    {0x1EF0, "ự"},
    {0x1EF2, "ỳ"},
    {0x1EF4, "ỵ"},
    {0x1EF6, "ỷ"},
    {0x1EF8, "ỹ"},
    {0x1EFA, "ỻ"},
    {0x1EFC, "ỽ"},
    {0x1EFE, "ỿ"},
    {0x1F08, "ἀ"},
    {0x1F09, "ἁ"},
    {0x1F0A, "ἂ"},
    {0x1F0B, "ἃ"},
    {0x1F0C, "ἄ"},
    {0x1F0D, "ἅ"},
    {0x1F0E, "ἆ"},
    {0x1F0F, "ἇ"},
    {0x1F18, "ἐ"},
    {0x1F19, "ἑ"},
    {0x1F1A, "ἒ"},
    {0x1F1B, "ἓ"},
    {0x1F1C, "ἔ"},
    {0x1F1D, "ἕ"},
    {0x1F28, "ἠ"},
    {0x1F29, "ἡ"},
    {0x1F2A, "ἢ"},
    {0x1F2B, "ἣ"},
    {0x1F2C, "ἤ"},
    {0x1F2D, "ἥ"},
    {0x1F2E, "ἦ"},
    {0x1F2F, "ἧ"},
    {0x1F38, "ἰ"},
    {0x1F39, "ἱ"},
    {0x1F3A, "ἲ"},
    {0x1F3B, "ἳ"},
    {0x1F3C, "ἴ"},
    {0x1F3D, "ἵ"},
    {0x1F3E, "ἶ"},
    {0x1F3F, "ἷ"},
    {0x1F48, "ὀ"},
    {0x1F49, "ὁ"},
    {0x1F4A, "ὂ"},
    {0x1F4B, "ὃ"},
    {0x1F4C, "ὄ"},
    {0x1F4D, "ὅ"},
    {0x1F50, "ὐ"},
    {0x1F52, "ὒ"},
    {0x1F54, "ὔ"},
    {0x1F56, "ὖ"},
    {0x1F59, "ὑ"},
    {0x1F5B, "ὓ"},
    {0x1F5D, "ὕ"},
    {0x1F5F, "ὗ"},
    {0x1F68, "ὠ"},
    {0x1F69, "ὡ"},
    {0x1F6A, "ὢ"},
    {0x1F6B, "ὣ"},
    {0x1F6C, "ὤ"},
    {0x1F6D, "ὥ"},
    {0x1F6E, "ὦ"},
    {0x1F6F, "ὧ"},
    {0x1F80, "ἀι"},
    {0x1F81, "ἁι"},
    {0x1F82, "ἂι"},
    {0x1F83, "ἃι"},
    {0x1F84, "ἄι"},
    {0x1F85, "ἅι"},
    {0x1F86, "ἆι"},
    {0x1F87, "ἇι"},
    {0x1F88, "ἀι"},
    {0x1F89, "ἁι"},
    {0x1F8A, "ἂι"},
    {0x1F8B, "ἃι"},
    {0x1F8C, "ἄι"},
    {0x1F8D, "ἅι"},
    {0x1F8E, "ἆι"},
    {0x1F8F, "ἇι"},
    {0x1F90, "ἠι"},
    {0x1F91, "ἡι"},
    {0x1F92, "ἢι"},
    {0x1F93, "ἣι"},
    {0x1F94, "ἤι"},
    {0x1F95, "ἥι"},
    {0x1F96, "ἦι"},
    {0x1F97, "ἧι"},
    {0x1F98, "ἠι"},
    {0x1F99, "ἡι"},
    {0x1F9A, "ἢι"},
    {0x1F9B, "ἣι"},
    {0x1F9C, "ἤι"},
    {0x1F9D, "ἥι"},
    {0x1F9E, "ἦι"},
    {0x1F9F, "ἧι"},
    {0x1FA0, "ὠι"},
    {0x1FA1, "ὡι"},
    {0x1FA2, "ὢι"},
    {0x1FA3, "ὣι"},
    {0x1FA4, "ὤι"},
    {0x1FA5, "ὥι"},
    {0x1FA6, "ὦι"},
    {0x1FA7, "ὧι"},
    {0x1FA8, "ὠι"},
    {0x1FA9, "ὡι"},
    {0x1FAA, "ὢι"},
    {0x1FAB, "ὣι"},
    {0x1FAC, "ὤι"},
    {0x1FAD, "ὥι"},
    {0x1FAE, "ὦι"},
    {0x1FAF, "ὧι"},
    {0x1FB2, "ὰι"},
    {0x1FB3, "αι"},
    {0x1FB4, "άι"},
    {0x1FB6, "ᾶ"},
    {0x1FB7, "ᾶι"},
    {0x1FB8, "ᾰ"},
    {0x1FB9, "ᾱ"},
    {0x1FBA, "ὰ"},
    {0x1FBB, "ά"},
    {0x1FBC, "αι"},
    {0x1FBE, "ι"},
    {0x1FC2, "ὴι"},
    {0x1FC3, "ηι"},
    {0x1FC4, "ήι"},
    {0x1FC6, "ῆ"},
    {0x1FC7, "ῆι"},
    {0x1FC8, "ὲ"},
    {0x1FC9, "έ"},
    {0x1FCA, "ὴ"},
    {0x1FCB, "ή"},
    {0x1FCC, "ηι"},
    {0x1FD2, "ῒ"},
    {0x1FD3, "ΐ"},
    {0x1FD6, "ῖ"},
    {0x1FD7, "ῗ"},
    {0x1FD8, "ῐ"},
    {0x1FD9, "ῑ"},
    {0x1FDA, "ὶ"},
    {0x1FDB, "ί"},
    {0x1FE2, "ῢ"},
    {0x1FE3, "ΰ"},
    {0x1FE4, "ῤ"},
    {0x1FE6, "ῦ"},
    {0x1FE7, "ῧ"},
    {0x1FE8, "ῠ"},
    {0x1FE9, "ῡ"},
    {0x1FEA, "ὺ"},
    {0x1FEB, "ύ"},
    {0x1FEC, "ῥ"},
    {0x1FF2, "ὼι"},
    {0x1FF3, "ωι"},
    {0x1FF4, "ώι"},
    {0x1FF6, "ῶ"},
    {0x1FF7, "ῶι"},
    {0x1FF8, "ὸ"},
    {0x1FF9, "ό"},
    {0x1FFA, "ὼ"},
    {0x1FFB, "ώ"},
    {0x1FFC, "ωι"},
    {0x2126, "ω"},
    {0x212A, "k"},
    {0x212B, "å"},
    {0x2132, "ⅎ"},
    {0x2160, "ⅰ"},
    {0x2161, "ⅱ"},
    {0x2162, "ⅲ"},
    {0x2163, "ⅳ"},
    {0x2164, "ⅴ"},
    {0x2165, "ⅵ"},
    {0x2166, "ⅶ"},
    {0x2167, "ⅷ"},
    {0x2168, "ⅸ"},
    {0x2169, "ⅹ"},
    {0x216A, "ⅺ"},
    {0x216B, "ⅻ"},
    {0x216C, "ⅼ"},
    {0x216D, "ⅽ"},
    {0x216E, "ⅾ"},
    {0x216F, "ⅿ"},
    {0x2183, "ↄ"},
    {0x24B6, "ⓐ"},
    {0x24B7, "ⓑ"},
    {0x24B8, "ⓒ"},
    {0x24B9, "ⓓ"},
    {0x24BA, "ⓔ"},
    {0x24BB, "ⓕ"},
    {0x24BC, "ⓖ"},
    {0x24BD, "ⓗ"},
    {0x24BE, "ⓘ"},
    {0x24BF, "ⓙ"},
    {0x24C0, "ⓚ"},
    {0x24C1, "ⓛ"},
    {0x24C2, "ⓜ"},
    {0x24C3, "ⓝ"},
    {0x24C4, "ⓞ"},
    {0x24C5, "ⓟ"},
    {0x24C6, "ⓠ"},
    {0x24C7, "ⓡ"},
    {0x24C8, "ⓢ"},
    {0x24C9, "ⓣ"},
    {0x24CA, "ⓤ"},
    {0x24CB, "ⓥ"},
    {0x24CC, "ⓦ"},
    {0x24CD, "ⓧ"},
    {0x24CE, "ⓨ"},
    {0x24CF, "ⓩ"},
    {0x2C00, "ⰰ"},
    {0x2C01, "ⰱ"},
    {0x2C02, "ⰲ"},
    {0x2C03, "ⰳ"},
    {0x2C04, "ⰴ"},
    {0x2C05, "ⰵ"},
    {0x2C06, "ⰶ"},
    {0x2C07, "ⰷ"},
    {0x2C08, "ⰸ"},
    {0x2C09, "ⰹ"},
    {0x2C0A, "ⰺ"},
    {0x2C0B, "ⰻ"},
    {0x2C0C, "ⰼ"},
    {0x2C0D, "ⰽ"},
    {0x2C0E, "ⰾ"},
    {0x2C0F, "ⰿ"},
    {0x2C10, "ⱀ"},
    {0x2C11, "ⱁ"},
    {0x2C12, "ⱂ"},
    {0x2C13, "ⱃ"},
    {0x2C14, "ⱄ"},
    {0x2C15, "ⱅ"},
    {0x2C16, "ⱆ"},
    {0x2C17, "ⱇ"},
    {0x2C18, "ⱈ"},
    {0x2C19, "ⱉ"},
    {0x2C1A, "ⱊ"},
    {0x2C1B, "ⱋ"},
    {0x2C1C, "ⱌ"},
    {0x2C1D, "ⱍ"},
    {0x2C1E, "ⱎ"},
    {0x2C1F, "ⱏ"},
    {0x2C20, "ⱐ"},
    {0x2C21, "ⱑ"},
    {0x2C22, "ⱒ"},
    {0x2C23, "ⱓ"},
    {0x2C24, "ⱔ"},
    {0x2C25, "ⱕ"},
    {0x2C26, "ⱖ"},
    {0x2C27, "ⱗ"},
    {0x2C28, "ⱘ"},
    {0x2C29, "ⱙ"},
    {0x2C2A, "ⱚ"},
    {0x2C2B, "ⱛ"},
    {0x2C2C, "ⱜ"},
    {0x2C2D, "ⱝ"},
    {0x2C2E, "ⱞ"},
    {0x2C60, "ⱡ"},
    {0x2C62, "ɫ"},
    {0x2C63, "ᵽ"},
    {0x2C64, "ɽ"},
    {0x2C67, "ⱨ"},
    {0x2C69, "ⱪ"},
    {0x2C6B, "ⱬ"},
    {0x2C6D, "ɑ"},
    {0x2C6E, "ɱ"},
    {0x2C6F, "ɐ"},
    {0x2C70, "ɒ"},
    {0x2C72, "ⱳ"},
    {0x2C75, "ⱶ"},
    {0x2C7E, "ȿ"},
    {0x2C7F, "ɀ"},
    {0x2C80, "ⲁ"},
    {0x2C82, "ⲃ"},
    {0x2C84, "ⲅ"},
    {0x2C86, "ⲇ"},
    {0x2C88, "ⲉ"},
    {0x2C8A, "ⲋ"},
    {0x2C8C, "ⲍ"},
    {0x2C8E, "ⲏ"},
    {0x2C90, "ⲑ"},
    {0x2C92, "ⲓ"},
    {0x2C94, "ⲕ"},
    {0x2C96, "ⲗ"},
    {0x2C98, "ⲙ"},
    {0x2C9A, "ⲛ"},
    {0x2C9C, "ⲝ"},
    {0x2C9E, "ⲟ"},
    {0x2CA0, "ⲡ"},
    {0x2CA2, "ⲣ"},
    {0x2CA4, "ⲥ"},
    {0x2CA6, "ⲧ"},
    {0x2CA8, "ⲩ"},
    {0x2CAA, "ⲫ"},
    {0x2CAC, "ⲭ"},
    {0x2CAE, "ⲯ"},
    {0x2CB0, "ⲱ"},
    {0x2CB2, "ⲳ"},
    {0x2CB4, "ⲵ"},
    {0x2CB6, "ⲷ"},
    {0x2CB8, "ⲹ"},
    {0x2CBA, "ⲻ"},
    {0x2CBC, "ⲽ"},
    {0x2CBE, "ⲿ"},
    {0x2CC0, "ⳁ"},
    {0x2CC2, "ⳃ"},
    {0x2CC4, "ⳅ"},
    {0x2CC6, "ⳇ"},
    {0x2CC8, "ⳉ"},
    {0x2CCA, "ⳋ"},
    {0x2CCC, "ⳍ"},
    {0x2CCE, "ⳏ"},
    {0x2CD0, "ⳑ"},
    {0x2CD2, "ⳓ"},
    {0x2CD4, "ⳕ"},
    {0x2CD6, "ⳗ"},
    {0x2CD8, "ⳙ"},
    {0x2CDA, "ⳛ"},
    {0x2CDC, "ⳝ"},
    {0x2CDE, "ⳟ"},
    {0x2CE0, "ⳡ"},
    {0x2CE2, "ⳣ"},
    {0x2CEB, "ⳬ"},
    {0x2CED, "ⳮ"},
    {0x2CF2, "ⳳ"},
    {0xA640, "ꙁ"},
    {0xA642, "ꙃ"},
    {0xA644, "ꙅ"},
    {0xA646, "ꙇ"},
    {0xA648, "ꙉ"},
    {0xA64A, "ꙋ"},
    {0xA64C, "ꙍ"},
    {0xA64E, "ꙏ"},
    {0xA650, "ꙑ"},
    {0xA652, "ꙓ"},
    {0xA654, "ꙕ"},
    {0xA656, "ꙗ"},
    {0xA658, "ꙙ"},
    {0xA65A, "ꙛ"},
    {0xA65C, "ꙝ"},
    {0xA65E, "ꙟ"},
    {0xA660, "ꙡ"},
    {0xA662, "ꙣ"},
    {0xA664, "ꙥ"},
    {0xA666, "ꙧ"},
    {0xA668, "ꙩ"},
    {0xA66A, "ꙫ"},
    {0xA66C, "ꙭ"},
    {0xA680, "ꚁ"},
    {0xA682, "ꚃ"},
    {0xA684, "ꚅ"},
    {0xA686, "ꚇ"},
    {0xA688, "ꚉ"},
    {0xA68A, "ꚋ"},
    {0xA68C, "ꚍ"},
    {0xA68E, "ꚏ"},
    {0xA690, "ꚑ"},
    {0xA692, "ꚓ"},
    {0xA694, "ꚕ"},
    {0xA696, "ꚗ"},
    {0xA698, "ꚙ"},
    {0xA69A, "ꚛ"},
    {0xA722, "ꜣ"},
    {0xA724, "ꜥ"},
    {0xA726, "ꜧ"},
    {0xA728, "ꜩ"},
    {0xA72A, "ꜫ"},
    {0xA72C, "ꜭ"},
    {0xA72E, "ꜯ"},
    {0xA732, "ꜳ"},
    {0xA734, "ꜵ"},
    {0xA736, "ꜷ"},
    {0xA738, "ꜹ"},
    {0xA73A, "ꜻ"},
    {0xA73C, "ꜽ"},
    {0xA73E, "ꜿ"},
    {0xA740, "ꝁ"},
    {0xA742, "ꝃ"},
    {0xA744, "ꝅ"},
    {0xA746, "ꝇ"},
    {0xA748, "ꝉ"},
    {0xA74A, "ꝋ"},
    {0xA74C, "ꝍ"},
    {0xA74E, "ꝏ"},
    {0xA750, "ꝑ"},
    {0xA752, "ꝓ"},
    {0xA754, "ꝕ"},
    {0xA756, "ꝗ"},
    {0xA758, "ꝙ"},
    {0xA75A, "ꝛ"},
    {0xA75C, "ꝝ"},
    {0xA75E, "ꝟ"},
    {0xA760, "ꝡ"},
    {0xA762, "ꝣ"},
    {0xA764, "ꝥ"},
    {0xA766, "ꝧ"},
    {0xA768, "ꝩ"},
    {0xA76A, "ꝫ"},
    {0xA76C, "ꝭ"},
    {0xA76E, "ꝯ"},
    {0xA779, "ꝺ"},
    {0xA77B, "ꝼ"},
    {0xA77D, "ᵹ"},
    {0xA77E, "ꝿ"},
    {0xA780, "ꞁ"},
    {0xA782, "ꞃ"},
    {0xA784, "ꞅ"},
    {0xA786, "ꞇ"},
    {0xA78B, "ꞌ"},
    {0xA78D, "ɥ"},
    {0xA790, "ꞑ"},
    {0xA792, "ꞓ"},
    {0xA796, "ꞗ"},
    {0xA798, "ꞙ"},
    {0xA79A, "ꞛ"},
    {0xA79C, "ꞝ"},
    {0xA79E, "ꞟ"},
    {0xA7A0, "ꞡ"},
    {0xA7A2, "ꞣ"},
    {0xA7A4, "ꞥ"},
    {0xA7A6, "ꞧ"},
    {0xA7A8, "ꞩ"},
    {0xA7AA, "ɦ"},
    {0xA7AB, "ɜ"},
    {0xA7AC, "ɡ"},
    {0xA7AD, "ɬ"},
    {0xA7AE, "ɪ"},
    {0xA7B0, "ʞ"},
    {0xA7B1, "ʇ"},
    {0xA7B2, "ʝ"},
    {0xA7B3, "ꭓ"},
    {0xA7B4, "ꞵ"},
    {0xA7B6, "ꞷ"},
    {0xA7B8, "ꞹ"},
    {0xA7BA, "ꞻ"},
    {0xA7BC, "ꞽ"},
    {0xA7BE, "ꞿ"},
    {0xA7C2, "ꟃ"},
    {0xA7C4, "ꞔ"},
    {0xA7C5, "ʂ"},
    {0xA7C6, "ᶎ"},
    {0xA7C7, "ꟈ"},
    {0xA7C9, "ꟊ"},
    {0xA7F5, "ꟶ"},
    {0xAB70, "Ꭰ"},
    {0xAB71, "Ꭱ"},
    {0xAB72, "Ꭲ"},
    {0xAB73, "Ꭳ"},
    {0xAB74, "Ꭴ"},
    {0xAB75, "Ꭵ"},
    {0xAB76, "Ꭶ"},
    {0xAB77, "Ꭷ"},
    {0xAB78, "Ꭸ"},
    {0xAB79, "Ꭹ"},
    {0xAB7A, "Ꭺ"},
    {0xAB7B, "Ꭻ"},
    {0xAB7C, "Ꭼ"},
    {0xAB7D, "Ꭽ"},
    {0xAB7E, "Ꭾ"},
    {0xAB7F, "Ꭿ"},
    {0xAB80, "Ꮀ"},
    {0xAB81, "Ꮁ"},
    {0xAB82, "Ꮂ"},
    {0xAB83, "Ꮃ"},
    {0xAB84, "Ꮄ"},
    {0xAB85, "Ꮅ"},
    {0xAB86, "Ꮆ"},
    {0xAB87, "Ꮇ"},
    {0xAB88, "Ꮈ"},
    {0xAB89, "Ꮉ"},
    {0xAB8A, "Ꮊ"},
    {0xAB8B, "Ꮋ"},
    {0xAB8C, "Ꮌ"},
    {0xAB8D, "Ꮍ"},
    {0xAB8E, "Ꮎ"},
    {0xAB8F, "Ꮏ"},
    {0xAB90, "Ꮐ"},
    {0xAB91, "Ꮑ"},
    {0xAB92, "Ꮒ"},
    {0xAB93, "Ꮓ"},
    {0xAB94, "Ꮔ"},
    {0xAB95, "Ꮕ"},
    {0xAB96, "Ꮖ"},
    {0xAB97, "Ꮗ"},
    {0xAB98, "Ꮘ"},
    {0xAB99, "Ꮙ"},
    {0xAB9A, "Ꮚ"},
    {0xAB9B, "Ꮛ"},
    {0xAB9C, "Ꮜ"},
    {0xAB9D, "Ꮝ"},
    {0xAB9E, "Ꮞ"},
    {0xAB9F, "Ꮟ"},
    {0xABA0, "Ꮠ"},
    {0xABA1, "Ꮡ"},
    {0xABA2, "Ꮢ"},
    {0xABA3, "Ꮣ"},
    {0xABA4, "Ꮤ"},
    {0xABA5, "Ꮥ"},
    {0xABA6, "Ꮦ"},
    {0xABA7, "Ꮧ"},
    {0xABA8, "Ꮨ"},
    {0xABA9, "Ꮩ"},
    {0xABAA, "Ꮪ"},
    {0xABAB, "Ꮫ"},
    {0xABAC, "Ꮬ"},
    {0xABAD, "Ꮭ"},
    {0xABAE, "Ꮮ"},
    {0xABAF, "Ꮯ"},
    {0xABB0, "Ꮰ"},
    {0xABB1, "Ꮱ"},
    {0xABB2, "Ꮲ"},
    {0xABB3, "Ꮳ"},
    {0xABB4, "Ꮴ"},
    {0xABB5, "Ꮵ"},
    {0xABB6, "Ꮶ"},
    {0xABB7, "Ꮷ"},
    {0xABB8, "Ꮸ"},
    {0xABB9, "Ꮹ"},
    {0xABBA, "Ꮺ"},
    {0xABBB, "Ꮻ"},
    {0xABBC, "Ꮼ"},
    {0xABBD, "Ꮽ"},
    {0xABBE, "Ꮾ"},
    {0xABBF, "Ꮿ"},
    {0xFB00, "ff"},
    {0xFB01, "fi"},
    {0xFB02, "fl"},
    {0xFB03, "ffi"},
    {0xFB04, "ffl"},
    {0xFB05, "st"},
    {0xFB06, "st"},
    {0xFB13, "մն"},
    {0xFB14, "մե"},
    {0xFB15, "մի"},
    {0xFB16, "վն"},
    {0xFB17, "մխ"},
    {0xFF21, "ａ"},
    {0xFF22, "ｂ"},
    {0xFF23, "ｃ"},
    {0xFF24, "ｄ"},
    {0xFF25, "ｅ"},
    {0xFF26, "ｆ"},
    {0xFF27, "ｇ"},
    {0xFF28, "ｈ"},
    {0xFF29, "ｉ"},
    {0xFF2A, "ｊ"},
    {0xFF2B, "ｋ"},
    {0xFF2C, "ｌ"},
    {0xFF2D, "ｍ"},
    {0xFF2E, "ｎ"},
    {0xFF2F, "ｏ"},
    {0xFF30, "ｐ"},
    {0xFF31, "ｑ"},
    {0xFF32, "ｒ"},
    {0xFF33, "ｓ"},
    {0xFF34, "ｔ"},
    {0xFF35, "ｕ"},
    {0xFF36, "ｖ"},
    {0xFF37, "ｗ"},
    {0xFF38, "ｘ"},
    {0xFF39, "ｙ"},
    {0xFF3A, "ｚ"},
    {0x10400, "𐐨"},
    {0x10401, "𐐩"},
    {0x10402, "𐐪"},
    {0x10403, "𐐫"},
    {0x10404, "𐐬"},
    {0x10405, "𐐭"},
    {0x10406, "𐐮"},
    {0x10407, "𐐯"},
    {0x10408, "𐐰"},
    {0x10409, "𐐱"},
    {0x1040A, "𐐲"},
    {0x1040B, "𐐳"},
    {0x1040C, "𐐴"},
    {0x1040D, "𐐵"},
    {0x1040E, "𐐶"},
    {0x1040F, "𐐷"},
    {0x10410, "𐐸"},
    {0x10411, "𐐹"},
    {0x10412, "𐐺"},
    {0x10413, "𐐻"},
    {0x10414, "𐐼"},
    {0x10415, "𐐽"},
    {0x10416, "𐐾"},
    {0x10417, "𐐿"},
    {0x10418, "𐑀"},
    {0x10419, "𐑁"},
    {0x1041A, "𐑂"},
    {0x1041B, "𐑃"},
    {0x1041C, "𐑄"},
    {0x1041D, "𐑅"},
    {0x1041E, "𐑆"},
    {0x1041F, "𐑇"},
    {0x10420, "𐑈"},
    {0x10421, "𐑉"},
    {0x10422, "𐑊"},
    {0x10423, "𐑋"},
    {0x10424, "𐑌"},
    {0x10425, "𐑍"},
    {0x10426, "𐑎"},
    {0x10427, "𐑏"},
    {0x104B0, "𐓘"},
    {0x104B1, "𐓙"},
    {0x104B2, "𐓚"},
    {0x104B3, "𐓛"},
    {0x104B4, "𐓜"},
    {0x104B5, "𐓝"},
    {0x104B6, "𐓞"},
    {0x104B7, "𐓟"},
    {0x104B8, "𐓠"},
    {0x104B9, "𐓡"},
    {0x104BA, "𐓢"},
    {0x104BB, "𐓣"},
    {0x104BC, "𐓤"},
    {0x104BD, "𐓥"},
    {0x104BE, "𐓦"},
    {0x104BF, "𐓧"},
    {0x104C0, "𐓨"},
    {0x104C1, "𐓩"},
    {0x104C2, "𐓪"},
    {0x104C3, "𐓫"},
    {0x104C4, "𐓬"},
    {0x104C5, "𐓭"},
    {0x104C6, "𐓮"},
    {0x104C7, "𐓯"},
    {0x104C8, "𐓰"},
    {0x104C9, "𐓱"},
    {0x104CA, "𐓲"},
    {0x104CB, "𐓳"},
    {0x104CC, "𐓴"},
    {0x104CD, "𐓵"},
    {0x104CE, "𐓶"},
    {0x104CF, "𐓷"},
    {0x104D0, "𐓸"},
    {0x104D1, "𐓹"},
    {0x104D2, "𐓺"},
    {0x104D3, "𐓻"},
    {0x10C80, "𐳀"},
    {0x10C81, "𐳁"},
    {0x10C82, "𐳂"},
    {0x10C83, "𐳃"},
    {0x10C84, "𐳄"},
    {0x10C85, "𐳅"},
    {0x10C86, "𐳆"},
    {0x10C87, "𐳇"},
    {0x10C88, "𐳈"},
    {0x10C89, "𐳉"},
    {0x10C8A, "𐳊"},
    {0x10C8B, "𐳋"},
    {0x10C8C, "𐳌"},
    {0x10C8D, "𐳍"},
    {0x10C8E, "𐳎"},
    {0x10C8F, "𐳏"},
    {0x10C90, "𐳐"},
    {0x10C91, "𐳑"},
    {0x10C92, "𐳒"},
    {0x10C93, "𐳓"},
    {0x10C94, "𐳔"},
    {0x10C95, "𐳕"},
    {0x10C96, "𐳖"},
    {0x10C97, "𐳗"},
    {0x10C98, "𐳘"},
    {0x10C99, "𐳙"},
    {0x10C9A, "𐳚"},
    {0x10C9B, "𐳛"},
    {0x10C9C, "𐳜"},
    {0x10C9D, "𐳝"},
    {0x10C9E, "𐳞"},
    {0x10C9F, "𐳟"},
    {0x10CA0, "𐳠"},
    {0x10CA1, "𐳡"},
    {0x10CA2, "𐳢"},
    {0x10CA3, "𐳣"},
    {0x10CA4, "𐳤"},
    {0x10CA5, "𐳥"},
    {0x10CA6, "𐳦"},
    {0x10CA7, "𐳧"},
    {0x10CA8, "𐳨"},
    {0x10CA9, "𐳩"},
    {0x10CAA, "𐳪"},
    {0x10CAB, "𐳫"},
    {0x10CAC, "𐳬"},
    {0x10CAD, "𐳭"},
    {0x10CAE, "𐳮"},
    {0x10CAF, "𐳯"},
    {0x10CB0, "𐳰"},
    {0x10CB1, "𐳱"},
    {0x10CB2, "𐳲"},
    {0x118A0, "𑣀"},
    {0x118A1, "𑣁"},
    {0x118A2, "𑣂"},
    {0x118A3, "𑣃"},
    {0x118A4, "𑣄"},
    {0x118A5, "𑣅"},
    {0x118A6, "𑣆"},
    {0x118A7, "𑣇"},
    {0x118A8, "𑣈"},
    {0x118A9, "𑣉"},
    {0x118AA, "𑣊"},
    {0x118AB, "𑣋"},
    {0x118AC, "𑣌"},
    {0x118AD, "𑣍"},
    {0x118AE, "𑣎"},
    {0x118AF, "𑣏"},
    {0x118B0, "𑣐"},
    {0x118B1, "𑣑"},
    {0x118B2, "𑣒"},
    {0x118B3, "𑣓"},
    {0x118B4, "𑣔"},
    {0x118B5, "𑣕"},
    {0x118B6, "𑣖"},
    {0x118B7, "𑣗"},
    {0x118B8, "𑣘"},
    {0x118B9, "𑣙"},
    {0x118BA, "𑣚"},
    {0x118BB, "𑣛"},
    {0x118BC, "𑣜"},
    {0x118BD, "𑣝"},
    {0x118BE, "𑣞"},
    {0x118BF, "𑣟"},
    {0x16E40, "𖹠"},
    {0x16E41, "𖹡"},
    {0x16E42, "𖹢"},
    {0x16E43, "𖹣"},
    {0x16E44, "𖹤"},
    {0x16E45, "𖹥"},
    {0x16E46, "𖹦"},
    {0x16E47, "𖹧"},
    {0x16E48, "𖹨"},
    {0x16E49, "𖹩"},
    {0x16E4A, "𖹪"},
    {0x16E4B, "𖹫"},
    {0x16E4C, "𖹬"},
    {0x16E4D, "𖹭"},
    {0x16E4E, "𖹮"},
    {0x16E4F, "𖹯"},
    {0x16E50, "𖹰"},
    {0x16E51, "𖹱"},
    {0x16E52, "𖹲"},
    {0x16E53, "𖹳"},
    {0x16E54, "𖹴"},
    {0x16E55, "𖹵"},
    {0x16E56, "𖹶"},
    {0x16E57, "𖹷"},
    {0x16E58, "𖹸"},
    {0x16E59, "𖹹"},
    {0x16E5A, "𖹺"},
    {0x16E5B, "𖹻"},
    {0x16E5C, "𖹼"},
    {0x16E5D, "𖹽"},
    {0x16E5E, "𖹾"},
    {0x16E5F, "𖹿"},
    {0x1E900, "𞤢"},
    {0x1E901, "𞤣"},
    {0x1E902, "𞤤"},
    {0x1E903, "𞤥"},
    {0x1E904, "𞤦"},
    {0x1E905, "𞤧"},
    {0x1E906, "𞤨"},
    {0x1E907, "𞤩"},
    {0x1E908, "𞤪"},
    {0x1E909, "𞤫"},
    {0x1E90A, "𞤬"},
    {0x1E90B, "𞤭"},
    {0x1E90C, "𞤮"},
    {0x1E90D, "𞤯"},
    {0x1E90E, "𞤰"},
    {0x1E90F, "𞤱"},
    {0x1E910, "𞤲"},
    {0x1E911, "𞤳"},
    {0x1E912, "𞤴"},
    {0x1E913, "𞤵"},
    {0x1E914, "𞤶"},
    {0x1E915, "𞤷"},
    {0x1E916, "𞤸"},
    {0x1E917, "𞤹"},
    {0x1E918, "𞤺"},
    {0x1E919, "𞤻"},
    {0x1E91A, "𞤼"},
    {0x1E91B, "𞤽"},
    {0x1E91C, "𞤾"},
    {0x1E91D, "𞤿"},
    {0x1E91E, "𞥀"},
    {0x1E91F, "𞥁"},
    {0x1E920, "𞥂"},
    {0x1E921, "𞥃"},
};
// CASEFOLD-TABLE-END

const casefold_entry * casefold_lookup(u32 cp) {
    size_t lo = 0;
    size_t hi = sizeof(k_casefold) / sizeof(k_casefold[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (k_casefold[mid].cp < cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < sizeof(k_casefold) / sizeof(k_casefold[0]) && k_casefold[lo].cp == cp) {
        return &k_casefold[lo];
    }
    return nullptr;
}

// str.casefold(): per-codepoint table lookup (probe-verified model).
u32s py_casefold(u32sv s) {
    u32s out;
    out.reserve(s.size());
    for (u32 cp : s) {
        const casefold_entry * e = casefold_lookup(cp);
        if (e == nullptr) {
            out.push_back(cp);
        } else {
            u32s repl = utf8_decode(e->repl);
            out.insert(out.end(), repl.begin(), repl.end());
        }
    }
    return out;
}

// ------------------------------------------------------------- csv reader

// csv.reader([line], delimiter, strict=True), single-line: the probe-pinned
// CPython semantics (see header). Result: error flag + the single row (the
// flow guarantees a delimiter-bearing non-empty line, so a successful parse
// always yields exactly one row; the empty-input case maps to the reference's
// uncatchable StopIteration).
struct csv_result {
    bool error = false;
    std::string error_msg;
    std::vector<u32s> row;
    bool has_row = false;
};

csv_result csv_single_line(u32sv line, u32 delimiter) {
    csv_result res;
    const size_t n = line.size();
    enum class st_t { START, FIELD, QUOTED, CLOSED } st = st_t::START;
    u32s field;
    std::vector<u32s> row;
    bool saw_content = false;
    size_t i = 0;

    bool row_terminated = false;
    auto end_row = [&]() {
        // The final newline terminates the single record; the end-of-input
        // call must not fire a second time (Python's csv.reader yields one
        // row for "a,b\n" - a second end_row re-pushed the stale field and
        // clobbered res.row with the last field alone).
        if (row_terminated) {
            return;
        }
        row_terminated = true;
        if (saw_content) {
            row.push_back(field);
            res.row = std::move(row);
            res.has_row = true;
        } else {
            // blank line: Python's csv.reader yields no row -> the reference's
            // uncatchable StopIteration (unreachable in-flow: the delimiter
            // guard guarantees content).
            res.has_row = false;
        }
    };
    // newline rule: end-of-input newline terminates; a newline with more
    // input following is the strict-mode Error.
    auto newline_at = [&](size_t pos) -> bool {
        if (pos + 1 == n) {
            return true;  // final \n
        }
        if (line[pos] == U'\r' && pos + 2 == n && line[pos + 1] == U'\n') {
            return true;  // final \r\n
        }
        return false;
    };

    while (i < n) {
        u32 c = line[i];
        switch (st) {
        case st_t::START:
            if (c == U'"') {
                st = st_t::QUOTED;
                saw_content = true;
                ++i;
            } else if (c == delimiter) {
                row.push_back(field);
                field.clear();
                saw_content = true;
                ++i;
            } else if (c == U'\n' || c == U'\r') {
                if (!newline_at(i)) {
                    res.error = true;
                    res.error_msg =
                        "new-line character seen in unquoted field - do you need "
                        "to open the file in universal-newline mode?";
                    return res;
                }
                end_row();
                ++i;
            } else {
                st = st_t::FIELD;
                field.push_back(c);
                saw_content = true;
                ++i;
            }
            break;
        case st_t::FIELD:
            if (c == U'"') {
                field.push_back(c);  // quotechar only special at field start
                saw_content = true;
                ++i;
            } else if (c == delimiter) {
                row.push_back(field);
                field.clear();
                saw_content = true;
                ++i;
            } else if (c == U'\n' || c == U'\r') {
                if (!newline_at(i)) {
                    res.error = true;
                    res.error_msg =
                        "new-line character seen in unquoted field - do you need "
                        "to open the file in universal-newline mode?";
                    return res;
                }
                end_row();
                ++i;
            } else {
                field.push_back(c);
                saw_content = true;
                ++i;
            }
            break;
        case st_t::QUOTED:
            if (c == U'"') {
                if (i + 1 < n && line[i + 1] == U'"') {
                    field.push_back(U'"');
                    saw_content = true;
                    i += 2;
                } else {
                    st = st_t::CLOSED;
                    saw_content = true;
                    ++i;
                }
            } else {
                field.push_back(c);
                saw_content = true;
                ++i;
            }
            break;
        case st_t::CLOSED:
            if (c == delimiter) {
                row.push_back(field);
                field.clear();
                saw_content = true;
                ++i;
            } else if (c == U'\n' || c == U'\r') {
                if (!newline_at(i)) {
                    res.error = true;
                    res.error_msg =
                        "new-line character seen in unquoted field - do you need "
                        "to open the file in universal-newline mode?";
                    return res;
                }
                end_row();
                ++i;
            } else {
                res.error = true;
                res.error_msg = "'" + utf8_encode(u32s(1, delimiter)) +
                                "' expected after '\"'";
                return res;
            }
            break;
        }
    }
    if (st == st_t::QUOTED) {
        res.error = true;
        res.error_msg = "unexpected end of data";
        return res;
    }
    end_row();
    return res;
}

// cells helper: strip each cell (the reference's [cell.strip() for ...]).
std::vector<u32s> csv_strip_cells(const std::vector<u32s> & cells) {
    std::vector<u32s> out;
    out.reserve(cells.size());
    for (const u32s & c : cells) {
        out.push_back(py_strip(c));
    }
    return out;
}

// ------------------------------------------------------- json string dumps

// json.dumps(s, ensure_ascii=False): " and \\ escaped; control cps < 0x20 as
// \b \f \n \r \t or \u00xx (lowercase hex); everything else literal.
std::string py_dumps_str(u32sv s) {
    static const char * k_hex = "0123456789abcdef";
    std::string out = "\"";
    for (u32 cp : s) {
        switch (cp) {
        case U'"': out += "\\\""; break;
        case U'\\': out += "\\\\"; break;
        case U'\b': out += "\\b"; break;
        case U'\f': out += "\\f"; break;
        case U'\n': out += "\\n"; break;
        case U'\r': out += "\\r"; break;
        case U'\t': out += "\\t"; break;
        default:
            if (cp < 0x20) {
                out += "\\u00";
                out += k_hex[(cp >> 4) & 0xf];
                out += k_hex[cp & 0xf];
            } else {
                out += utf8_encode(u32s(1, cp));
            }
        }
    }
    out += "\"";
    return out;
}

// ------------------------------------------------------------ validation

// Draft202012Validator(ar.schema(spec)).is_valid(value) - the shared
// pn_validate_schema layer; a ValidationError means "not valid".
bool tr_is_valid(const json & schema, const json & value) {
    try {
        pn_validate_schema(schema, value);
        return true;
    } catch (const pn_error &) {
        return false;
    }
}

// ----------------------------------------------------- instruction scanners

struct ci_word_hit {
    size_t start = 0;
    size_t end = 0;
    bool found = false;
};

// ci \b<word>\b scan (words pre-folded; all start with word chars in the
// reference patterns). Tries every alternative at every position.
ci_word_hit ci_word_scan(u32sv s, const std::vector<u32s> & words_folded,
                         size_t from = 0) {
    for (size_t i = from; i < s.size(); ++i) {
        if (!is_word(s[i]) || !word_boundary_before(s, i)) {
            continue;
        }
        for (const u32s & w : words_folded) {
            if (ci_lit_at(s, i, w) && word_boundary_after(s, i + w.size())) {
                return {i, i + w.size(), true};
            }
        }
    }
    return {};
}

size_t ci_word_find(u32sv s, const std::vector<u32s> & words_folded, size_t from = 0) {
    ci_word_hit h = ci_word_scan(s, words_folded, from);
    return h.found ? h.start : u32s::npos;
}

const std::vector<u32s> & wrapped_words() {
    static const std::vector<u32s> w = {ci_folded(u32s(U"wrapped")),
                                        ci_folded(u32s(U"multiline")),
                                        ci_folded(u32s(U"multi-line")),
                                        ci_folded(u32s(U"continuation"))};
    return w;
}

// \b(?:separate\w*|independent\w*)\b: ci prefix + word-run; the \b after
// \w* is automatic at the run end.
bool prefix_word_run_find(u32sv s, const std::vector<u32s> & prefixes_folded) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (!is_word(s[i]) || !word_boundary_before(s, i)) {
            continue;
        }
        for (const u32s & p : prefixes_folded) {
            if (ci_lit_at(s, i, p)) {
                return true;
            }
        }
    }
    return false;
}

// \b\w+n['\u2019]t\b: word runs; the literal n inside the run (k in
// [run_start+1, run_end)), quote at the run end, ci t, \b after.
bool has_n_t_contraction(u32sv s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        if (!is_word(s[i])) {
            ++i;
            continue;
        }
        const size_t a = i;
        while (i < n && is_word(s[i])) {
            ++i;
        }
        for (size_t k = a + 1; k < i; ++k) {
            if (ci_fold(s[k]) != U'n' || k + 2 >= n) {
                continue;
            }
            u32 q = s[k + 1];
            if (q != U'\'' && q != U'\u2019') {
                continue;
            }
            if (ci_fold(s[k + 2]) != U't') {
                continue;
            }
            const size_t end = k + 3;
            if (end == n || !is_word(s[end])) {
                return true;
            }
        }
    }
    return false;
}

// re.split on a character set (empty clauses kept).
std::vector<u32s> split_chars(u32sv s, u32sv chars) {
    std::vector<u32s> out;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        for (u32 c : chars) {
            if (s[i] == c) {
                out.emplace_back(s.substr(start, i - start));
                start = i + 1;
                break;
            }
        }
    }
    out.emplace_back(s.substr(start));
    return out;
}

// re.split("(?<=[.;])(?=\s|$)|(?<=\n)", s): zero-width clause split - a
// boundary at i (1..n) when s[i-1] is '.' or ';' and s[i] is space-or-end,
// or when s[i-1] is '\n'.
std::vector<u32s> split_clauses(u32sv s) {
    std::vector<u32s> out;
    const size_t n = s.size();
    size_t start = 0;
    for (size_t i = 1; i <= n; ++i) {
        const u32 prev = s[i - 1];
        const bool alt1 = (prev == U'.' || prev == U';') &&
                          (i == n || unicode_classes::uc_space(s[i]));
        if (alt1 || prev == U'\n') {
            out.emplace_back(s.substr(start, i - start));
            start = i;
        }
    }
    out.emplace_back(s.substr(start));
    return out;
}

// ci literal word match at exactly position q (\b both sides; bases all
// start with word chars).
bool word_at(u32sv s, size_t q, const std::vector<u32s> & words_folded) {
    if (!is_word(s[q]) || !word_boundary_before(s, q)) {
        return false;
    }
    for (const u32s & w : words_folded) {
        if (ci_lit_at(s, q, w) && word_boundary_after(s, q + w.size())) {
            return true;
        }
    }
    return false;
}

// descriptions?|lines?|text at q - the greedy 's' backtracks to the
// singular; "text" carries no plural.
bool w3_match_at(u32sv s, size_t q) {
    static const u32s desc = ci_folded(u32s(U"description"));
    static const u32s line = ci_folded(u32s(U"line"));
    static const u32s text = ci_folded(u32s(U"text"));
    if (!is_word(s[q]) || !word_boundary_before(s, q)) {
        return false;
    }
    for (const u32s * base : {&desc, &line, &text}) {
        if (!ci_lit_at(s, q, *base)) {
            continue;
        }
        const size_t len = base->size();
        const bool pluralizable = (base == &desc || base == &line);
        if (pluralizable && len < s.size() && ci_fold(s[q + len]) == U's' &&
            word_boundary_after(s, q + len + 1)) {
            return true;
        }
        if (word_boundary_after(s, q + len)) {
            return true;
        }
    }
    return false;
}

// \b(join|combine)\b[^.\n]*\b(wrapped|multiline|multi-line|continuation)\b
// [^.\n]*\b(descriptions?|lines?|text)\b - the greedy gaps are existence
// scans bounded by the first excluded char ('.' or '\n').
bool positive_join_match(u32sv clause) {
    static const std::vector<u32s> w1 = {ci_folded(u32s(U"join")),
                                         ci_folded(u32s(U"combine"))};
    const size_t n = clause.size();
    for (size_t from = 0;; ) {
        ci_word_hit h1 = ci_word_scan(clause, w1, from);
        if (!h1.found) {
            return false;
        }
        bool second = false;
        for (size_t q = h1.end; q < n; ++q) {
            if (clause[q] == U'.' || clause[q] == U'\n') {
                break;
            }
            ci_word_hit h2 = ci_word_scan(clause, wrapped_words(), q);
            if (!h2.found || h2.start != q) {
                continue;
            }
            for (size_t q2 = h2.end; q2 < n; ++q2) {
                if (clause[q2] == U'.' || clause[q2] == U'\n') {
                    break;
                }
                if (w3_match_at(clause, q2)) {
                    second = true;
                    break;
                }
            }
            if (second) {
                break;
            }
        }
        if (second) {
            return true;
        }
        from = h1.start + 1;
    }
}

// \bone\s+(?:object|entry|record)\s+(?:per|for\s+each)\b[^.\n]*\brow\b
bool explicit_rows_match(u32sv s) {
    static const std::vector<u32s> one_w = {ci_folded(u32s(U"one"))};
    static const std::vector<u32s> noun_w = {ci_folded(u32s(U"object")),
                                             ci_folded(u32s(U"entry")),
                                             ci_folded(u32s(U"record"))};
    static const std::vector<u32s> row_w = {ci_folded(u32s(U"row"))};
    const size_t n = s.size();
    for (size_t from = 0;; ) {
        ci_word_hit h1 = ci_word_scan(s, one_w, from);
        if (!h1.found) {
            return false;
        }
        size_t p = h1.end;
        // \s+
        size_t q = p;
        while (q < n && unicode_classes::uc_space(s[q])) {
            ++q;
        }
        if (q == p) {
            from = h1.start + 1;
            continue;
        }
        // (object|entry|record) - literal, no \b
        size_t noun_end = u32s::npos;
        for (const u32s & w : noun_w) {
            if (ci_lit_at(s, q, w)) {
                noun_end = q + w.size();
                break;
            }
        }
        if (noun_end == u32s::npos) {
            from = h1.start + 1;
            continue;
        }
        p = noun_end;
        // \s+
        q = p;
        while (q < n && unicode_classes::uc_space(s[q])) {
            ++q;
        }
        if (q == p) {
            from = h1.start + 1;
            continue;
        }
        // (per | for\s+each) + \b
        bool group_ok = false;
        size_t after = u32s::npos;
        static const u32s per_w = ci_folded(u32s(U"per"));
        static const u32s for_w = ci_folded(u32s(U"for"));
        static const u32s each_w = ci_folded(u32s(U"each"));
        if (ci_lit_at(s, q, per_w)) {
            after = q + per_w.size();
            if (word_boundary_after(s, after)) {
                group_ok = true;
            }
        }
        if (!group_ok && ci_lit_at(s, q, for_w)) {
            size_t r = q + for_w.size();
            size_t t = r;
            while (t < n && unicode_classes::uc_space(s[t])) {
                ++t;
            }
            if (t > r && ci_lit_at(s, t, each_w)) {
                after = t + each_w.size();
                if (word_boundary_after(s, after)) {
                    group_ok = true;
                }
            }
        }
        if (!group_ok) {
            from = h1.start + 1;
            continue;
        }
        // [^.\n]* then \brow\b
        for (size_t r = after; r < n; ++r) {
            if (s[r] == U'.' || s[r] == U'\n') {
                break;
            }
            ci_word_hit hr = ci_word_scan(s, row_w, r);
            if (hr.found && hr.start == r) {
                return true;
            }
        }
        from = h1.start + 1;
    }
}

// re.match("\s*Only\b[^.\n]*\brows\b", s, IGNORECASE) - anchored at 0.
bool only_rows_match(u32sv s) {
    static const std::vector<u32s> only_w = {ci_folded(u32s(U"only"))};
    static const std::vector<u32s> rows_w = {ci_folded(u32s(U"rows"))};
    const size_t n = s.size();
    size_t p = 0;
    while (p < n && unicode_classes::uc_space(s[p])) {
        ++p;
    }
    if (!ci_lit_at(s, p, only_w[0])) {
        return false;
    }
    size_t after = p + only_w[0].size();
    if (!word_boundary_after(s, after)) {
        return false;
    }
    for (size_t q = after; q < n; ++q) {
        if (s[q] == U'.' || s[q] == U'\n') {
            break;
        }
        ci_word_hit h = ci_word_scan(s, rows_w, q);
        if (h.found && h.start == q) {
            return true;
        }
    }
    return false;
}

// \b(?:summar\w*|calculat\w*|combin\w*|group\w*|aggregat\w*|deduplicat\w*)\b
// |\buse\b[^.\n]*\bas\b
bool summar_or_use_as(u32sv s) {
    static const std::vector<u32s> prefixes = {ci_folded(u32s(U"summar")),
                                               ci_folded(u32s(U"calculat")),
                                               ci_folded(u32s(U"combin")),
                                               ci_folded(u32s(U"group")),
                                               ci_folded(u32s(U"aggregat")),
                                               ci_folded(u32s(U"deduplicat"))};
    static const std::vector<u32s> use_w = {ci_folded(u32s(U"use"))};
    static const std::vector<u32s> as_w = {ci_folded(u32s(U"as"))};
    const size_t n = s.size();
    for (size_t i = 0; i < n; ++i) {
        if (!is_word(s[i]) || !word_boundary_before(s, i)) {
            continue;
        }
        // alternative 1: prefix + \w* (run-end \b automatic)
        for (const u32s & p : prefixes) {
            if (ci_lit_at(s, i, p)) {
                return true;
            }
        }
        // alternative 2: \buse\b + gap + \bas\b
        ci_word_hit h = ci_word_scan(s, use_w, i);
        if (h.found && h.start == i) {
            for (size_t q = h.end; q < n; ++q) {
                if (s[q] == U'.' || s[q] == U'\n') {
                    break;
                }
                ci_word_hit ha = ci_word_scan(s, as_w, q);
                if (ha.found && ha.start == q) {
                    return true;
                }
            }
        }
    }
    return false;
}

// \b(?:exact|verbatim)\b[^.\n]*\b(?:printed|row)\b[^.\n]*\blabel\b
bool label_instruction_match(u32sv s) {
    static const std::vector<u32s> w1 = {ci_folded(u32s(U"exact")),
                                         ci_folded(u32s(U"verbatim"))};
    static const std::vector<u32s> w2 = {ci_folded(u32s(U"printed")),
                                         ci_folded(u32s(U"row"))};
    static const std::vector<u32s> w3 = {ci_folded(u32s(U"label"))};
    const size_t n = s.size();
    for (size_t from = 0;; ) {
        ci_word_hit h1 = ci_word_scan(s, w1, from);
        if (!h1.found) {
            return false;
        }
        bool found = false;
        for (size_t q = h1.end; q < n && !found; ++q) {
            if (s[q] == U'.' || s[q] == U'\n') {
                break;
            }
            ci_word_hit h2 = ci_word_scan(s, w2, q);
            if (!h2.found || h2.start != q) {
                continue;
            }
            for (size_t q2 = h2.end; q2 < n; ++q2) {
                if (s[q2] == U'.' || s[q2] == U'\n') {
                    break;
                }
                ci_word_hit h3 = ci_word_scan(s, w3, q2);
                if (h3.found && h3.start == q2) {
                    found = true;
                    break;
                }
            }
        }
        if (found) {
            return true;
        }
        from = h1.start + 1;
    }
}

// re.fullmatch(":?-{3,}:?", cell)
bool dashes_fullmatch(u32sv cell) {
    size_t i = 0;
    if (i < cell.size() && cell[i] == U':') {
        ++i;
    }
    size_t dashes = 0;
    while (i < cell.size() && cell[i] == U'-') {
        ++i;
        ++dashes;
    }
    if (dashes < 3) {
        return false;
    }
    if (i < cell.size() && cell[i] == U':') {
        ++i;
    }
    return i == cell.size();
}

// "<table" + \b (IGNORECASE)
bool html_table_trigger(u32sv s) {
    static const u32s lit = ci_folded(u32s(U"<table"));
    for (size_t i = 0; i + lit.size() <= s.size(); ++i) {
        if (ci_lit_at(s, i, lit) && word_boundary_after(s, i + lit.size())) {
            return true;
        }
    }
    return false;
}

} // namespace

tr_error::tr_error(std::string type_name, std::string message)
    : std::invalid_argument(std::move(message)), type_name(std::move(type_name)) {}

// ---------------------------------------------------------------- constants

const std::string TR_LOCAL_SCOPE_INPUT =
    "The row to classify is provided in the requested field instructions.";

// ------------------------------------------------- _column / _header_keys

std::string tr_column(const std::string & value) {
    u32s folded = py_casefold(utf8_decode(value));
    u32s out;
    for (u32 cp : folded) {
        if (is_word(cp) && cp != U'_') {
            out.push_back(cp);
        }
    }
    return utf8_encode(out);
}

std::vector<std::string> tr_header_keys(const std::vector<std::string> & cells,
                                        const json & names) {
    std::vector<std::string> keys;
    keys.reserve(cells.size());
    for (const std::string & cell : cells) {
        std::string key = tr_column(cell);
        if (key == "qty" && !names.contains("qty") && names.contains("quantity")) {
            key = "quantity";
        }
        keys.push_back(std::move(key));
    }
    return keys;
}

// ------------------------------------------------- join_wrapped_descriptions

bool tr_join_wrapped_descriptions(const std::string & instructions) {
    u32s s = utf8_decode(instructions);
    bool positive = false;
    static const std::vector<u32s> joining_w = {ci_folded(u32s(U"join")),
                                                ci_folded(u32s(U"combine")),
                                                ci_folded(u32s(U"merge"))};
    static const std::vector<u32s> neg_w = {ci_folded(u32s(U"not")), ci_folded(u32s(U"no")),
                                            ci_folded(u32s(U"never")),
                                            ci_folded(u32s(U"without"))};
    static const std::vector<u32s> prefixes = {ci_folded(u32s(U"separate")),
                                               ci_folded(u32s(U"independent"))};
    for (const u32s & clause : split_chars(s, U".;\n")) {
        const bool wrapped = ci_word_find(clause, wrapped_words()) != u32s::npos;
        const bool joining = ci_word_find(clause, joining_w) != u32s::npos;
        const bool negative = ci_word_find(clause, neg_w) != u32s::npos ||
                              prefix_word_run_find(clause, prefixes) ||
                              has_n_t_contraction(clause);
        if (negative && (wrapped || joining)) {
            return false;
        }
        positive = positive || positive_join_match(clause);
    }
    return positive;
}

// ---------------------------------------------------------------- _source_row

std::optional<json> tr_source_row(const std::vector<std::string> & cells,
                                  const std::vector<std::string> & keys,
                                  const std::string & line_str, size_t offset,
                                  const json & properties, const json & names) {
    // zip(keys, cells, strict=True) - the in-flow callers pre-check the
    // lengths; the direct entry re-raises the reference's ValueError.
    if (keys.size() != cells.size()) {
        throw tr_error("ValueError",
                       keys.size() < cells.size()
                           ? "zip() argument 2 is longer than argument 1"
                           : "zip() argument 2 is shorter than argument 1");
    }
    const u32s line = utf8_decode(line_str);
    json values = json::object();
    json spans = json::object();
    for (size_t idx = 0; idx < keys.size(); ++idx) {
        const std::string & key = keys[idx];
        const std::string & cell = cells[idx];
        if (!names.contains(key)) {
            throw tr_error("KeyError", key);
        }
        const std::string name = names.at(key).get<std::string>();
        if (!properties.contains(name)) {
            throw tr_error("KeyError", name);
        }
        const json & spec = properties.at(name);
        // The reference evaluates spec["type"] only in the non-empty-cell
        // branch; a missing type on an empty cell surfaces from ar.schema
        // below, exactly as in the reference.
        if (!cell.empty() && !spec.contains("type")) {
            throw tr_error("KeyError", "type");
        }
        const bool number_spec = spec.contains("type") &&
                                 spec.at("type").is_string() &&
                                 spec.at("type").get<std::string>() == "number";
        json value;
        if (cell.empty()) {
            value = json(nullptr);
        } else if (number_spec) {
            try {
                value = pn_normalize(json(cell), spec);
            } catch (const pn_error & e) {
                // reference: except (ValueError, TypeError, OverflowError,
                // ValidationError) -> the row is None; anything else (the
                // pn KeyError class) propagates like the reference.
                const std::string & tn = e.type_name;
                if (tn == "ValueError" || tn == "TypeError" || tn == "OverflowError" ||
                    tn == "ValidationError") {
                    return std::nullopt;
                }
                throw;
            }
        } else {
            value = json(cell);
        }
        if (!tr_is_valid(ar_schema(spec), value)) {
            return std::nullopt;
        }
        values[name] = value;
        long long start = -1;
        if (!cell.empty()) {
            const u32s cell_u = utf8_decode(cell);
            if (py_count(line, cell_u) == 1) {
                start = py_find(line, cell_u);
            }
        }
        if (start >= 0) {
            const u32s cell_u = utf8_decode(cell);
            json arr = json::array();
            arr.push_back(json(static_cast<int64_t>(offset + static_cast<size_t>(start))));
            arr.push_back(json(static_cast<int64_t>(offset + static_cast<size_t>(start) +
                                                     cell_u.size())));
            spans[name] = arr;
        } else {
            spans[name] = json(nullptr);
        }
    }
    // properties the keys never reached: validate None, fill null/null.
    for (const auto & [pname, pspec] : properties.items()) {
        if (!values.contains(pname)) {
            if (!tr_is_valid(ar_schema(pspec), json(nullptr))) {
                return std::nullopt;
            }
            values[pname] = json(nullptr);
            spans[pname] = json(nullptr);
        }
    }
    json row = json::object();
    row["line"] = json(utf8_encode(py_rstrip_chars(line, U"\r\n")));
    row["values"] = values;
    row["spans"] = spans;
    return row;
}

// ----------------------------------------------------------- _wrapped_rows

std::optional<json> tr_wrapped_rows(const json & rows, const json & properties) {
    std::vector<std::string> texts;
    std::vector<std::string> numbers;
    for (const auto & [name, spec] : properties.items()) {
        if (!spec.is_object()) {
            throw tr_error("TypeError", "property spec must be an object");
        }
        if (!spec.contains("type")) {
            throw tr_error("KeyError", "type");
        }
        if (spec.at("type").is_string()) {
            const std::string t = spec.at("type").get<std::string>();
            if (t == "text") {
                texts.push_back(name);
            } else if (t == "number") {
                numbers.push_back(name);
            }
        }
    }
    if (texts.size() != 1 || numbers.empty()) {
        return rows;
    }
    const std::string & text = texts[0];
    json joined = json::array();
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const json & row = rows.at(ri);
        bool merge = false;
        u32s prev_val;
        u32s row_val;
        if (!joined.empty()) {
            const json & previous = joined.back();
            const json & prev_v = previous.at("values").at(text);
            const json & row_v = row.at("values").at(text);
            // Python 'and' chain, same order.
            if (py_truthy(prev_v) && py_truthy(row_v) &&
                !previous.at("spans").at(text).is_null() &&
                !row.at("spans").at(text).is_null()) {
                prev_val = utf8_decode(prev_v.get<std::string>());
                row_val = utf8_decode(row_v.get<std::string>());
                bool all_prev_none = true;
                for (const std::string & key : numbers) {
                    if (!previous.at("values").at(key).is_null()) {
                        all_prev_none = false;
                        break;
                    }
                }
                bool any_row_present = false;
                for (const std::string & key : numbers) {
                    if (!row.at("values").at(key).is_null()) {
                        any_row_present = true;
                        break;
                    }
                }
                const long long row_pos = py_find(
                    utf8_decode(row.at("line").get<std::string>()), row_val);
                const long long prev_pos = py_find(
                    utf8_decode(previous.at("line").get<std::string>()), prev_val);
                if (all_prev_none && any_row_present && row_pos >= prev_pos + 2) {
                    merge = true;
                }
            }
        }
        if (merge) {
            const json & previous = joined.back();
            u32s value = prev_val;
            value.push_back(U' ');
            value.insert(value.end(), row_val.begin(), row_val.end());
            if (!tr_is_valid(ar_schema(properties.at(text)), json(utf8_encode(value)))) {
                return std::nullopt;
            }
            json merged = json::object();
            merged["line"] = json(previous.at("line").get<std::string>() + "\n" +
                                  row.at("line").get<std::string>());
            json mvalues = row.at("values");
            mvalues[text] = json(utf8_encode(value));  // in-place overwrite
            json mspans = row.at("spans");
            mspans[text] = json(nullptr);
            merged["values"] = mvalues;
            merged["spans"] = mspans;
            joined.back() = merged;
        } else {
            joined.push_back(row);
        }
    }
    return joined;
}

// ------------------------------------------------------- _html_candidates

std::optional<json> tr_html_candidates(const std::string & source,
                                       const json & properties, const json & names) {
    // The html_rows std::logic_error (unbalanced-markup AssertionError)
    // propagates like the reference's uncaught AssertionError.
    const std::optional<json> tables = html_rows_tables(source);
    if (!tables.has_value() || !tables->is_array() || tables->size() != 1) {
        return std::nullopt;
    }
    const json & table0 = tables->at(0);
    if (!table0.is_array() || table0.size() < 2) {
        return std::nullopt;
    }
    const json & header = table0.at(0);
    std::vector<std::string> keys;
    for (const auto & cell : header.at("cells")) {
        keys.push_back(tr_column(cell.get<std::string>()));
    }
    if (keys.size() < 2) {
        return std::nullopt;
    }
    for (size_t i = 1; i < keys.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (keys[i] == keys[j]) {
                return std::nullopt;  // len(set(keys)) != len(keys)
            }
        }
    }
    for (const std::string & key : keys) {
        if (!names.contains(key)) {
            return std::nullopt;
        }
    }
    json rows = json::array();
    for (size_t bi = 1; bi < table0.size(); ++bi) {
        const json & row = table0.at(bi);
        const json & cells_j = row.at("cells");
        if (cells_j.size() != keys.size()) {
            return std::nullopt;
        }
        std::vector<std::string> cells;
        bool any_cell = false;
        for (const auto & c : cells_j) {
            cells.push_back(c.get<std::string>());
            if (!cells.back().empty()) {
                any_cell = true;
            }
        }
        if (!any_cell) {
            return std::nullopt;
        }
        auto parsed = tr_source_row(cells, keys, row.at("line").get<std::string>(),
                                    static_cast<size_t>(row.at("offset").get<int64_t>()),
                                    properties, names);
        if (!parsed.has_value()) {
            return std::nullopt;
        }
        // The parser spans overwrite the _source_row line-find spans.
        const json & spans_j = row.at("spans");
        if (spans_j.size() != keys.size()) {
            throw tr_error("ValueError",
                           spans_j.size() < keys.size()
                               ? "zip() argument 2 is shorter than argument 1"
                               : "zip() argument 2 is longer than argument 1");
        }
        for (size_t ki = 0; ki < keys.size(); ++ki) {
            const std::string name = names.at(keys[ki]).get<std::string>();
            (*parsed)["spans"][name] = spans_j.at(ki);
        }
        rows.push_back(*parsed);
    }
    return rows;
}

// -------------------------------------------------------------- candidates

std::optional<json> tr_candidates(const std::string & source, const json & properties,
                                  bool wrapped) {
    // Gate: every spec is a text/number spec without truthy knowledge.
    for (const auto & [name, spec] : properties.items()) {
        (void) name;
        if (!spec.contains("type")) {
            throw tr_error("KeyError", "type");
        }
        const bool t_ok = spec.at("type").is_string() &&
                          (spec.at("type").get<std::string>() == "text" ||
                           spec.at("type").get<std::string>() == "number");
        if (!t_ok) {
            return std::nullopt;
        }
        if (spec.contains("knowledge") && py_truthy(spec.at("knowledge"))) {
            return std::nullopt;
        }
    }
    json names = json::object();
    for (const auto & [name, spec] : properties.items()) {
        (void) spec;
        names[tr_column(name)] = json(name);
    }
    if (names.size() != properties.size()) {
        return std::nullopt;  // _column collision
    }
    const u32s src = utf8_decode(source);
    if (html_table_trigger(src)) {
        return tr_html_candidates(source, properties, names);
    }
    const std::vector<u32s> lines = py_splitlines(src);
    std::vector<size_t> offsets;
    size_t off = 0;
    for (const u32s & l : lines) {
        offsets.push_back(off);
        off += l.size();
    }
    std::vector<std::optional<json>> tables;
    const u32 delims[4] = {U'|', U'\t', U',', U';'};
    for (u32 delim : delims) {
        const bool is_pipe = (delim == U'|');
        for (size_t index = 0; index < lines.size(); ++index) {
            const u32s & line = lines[index];
            if (py_find(line, u32s(1, delim)) < 0) {
                continue;
            }
            const csv_result hres = csv_single_line(line, delim);
            if (hres.error) {
                continue;  // csv.Error on the header line: skip
            }
            if (!hres.has_row) {
                throw tr_error("StopIteration", "next(csv.reader(...)) on an empty reader");
            }
            std::vector<std::string> header;
            for (const u32s & c : hres.row) {
                header.push_back(utf8_encode(py_strip(c)));
            }
            const bool leading = is_pipe && header.size() > 2 && header[0].empty();
            const bool trailing = is_pipe && header.size() > 2 &&
                                  header[header.size() - 1].empty();
            if (trailing) {
                header.pop_back();
            }
            if (leading) {
                header.erase(header.begin());
            }
            const std::vector<std::string> keys = tr_header_keys(header, names);
            bool keys_ok = keys.size() >= 2;
            if (keys_ok) {
                for (size_t i = 1; i < keys.size() && keys_ok; ++i) {
                    for (size_t j = 0; j < i; ++j) {
                        if (keys[i] == keys[j]) {
                            keys_ok = false;
                            break;
                        }
                    }
                }
            }
            if (keys_ok) {
                for (const std::string & k : keys) {
                    if (!names.contains(k)) {
                        keys_ok = false;
                        break;
                    }
                }
            }
            if (!keys_ok) {
                continue;
            }
            std::vector<json> row_jsons;
            bool header_failed = false;
            for (size_t row_index = index + 1; row_index < lines.size(); ++row_index) {
                const u32s & text = lines[row_index];
                if (py_find(text, u32s(1, delim)) < 0) {
                    break;
                }
                const csv_result cres = csv_single_line(text, delim);
                if (cres.error) {
                    return std::nullopt;  // csv.Error on a body line: None
                }
                if (!cres.has_row) {
                    throw tr_error("StopIteration",
                                   "next(csv.reader(...)) on an empty reader");
                }
                std::vector<std::string> cells;
                for (const u32s & c : cres.row) {
                    cells.push_back(utf8_encode(py_strip(c)));
                }
                if (trailing && !cells.empty() && cells.back().empty()) {
                    cells.pop_back();
                }
                if (leading && !cells.empty() && cells.front().empty()) {
                    cells.erase(cells.begin());
                }
                if (cells.size() != keys.size()) {
                    return std::nullopt;
                }
                if (row_jsons.empty()) {
                    bool all_dash = true;
                    for (const std::string & c : cells) {
                        if (!dashes_fullmatch(utf8_decode(c))) {
                            all_dash = false;
                            break;
                        }
                    }
                    if (all_dash) {
                        continue;  // alignment row before the first data row
                    }
                }
                bool any_cell = false;
                for (const std::string & c : cells) {
                    if (!c.empty()) {
                        any_cell = true;
                        break;
                    }
                }
                if (!any_cell) {
                    return std::nullopt;
                }
                auto row = tr_source_row(cells, keys, utf8_encode(text),
                                         offsets[row_index], properties, names);
                if (!row.has_value()) {
                    return std::nullopt;
                }
                row_jsons.push_back(*row);
            }
            (void) header_failed;
            if (wrapped) {
                json rows_arr = json::array();
                for (const json & r : row_jsons) {
                    rows_arr.push_back(r);
                }
                tables.push_back(tr_wrapped_rows(rows_arr, properties));
            } else {
                json arr = json::array();
                for (const json & r : row_jsons) {
                    arr.push_back(r);
                }
                tables.push_back(arr);
            }
        }
    }
    if (tables.size() != 1) {
        return std::nullopt;
    }
    return tables[0];
}

// ------------------------------------------------------ _scope_instruction

// ci \b<base>s?\b style role word with the run-end boundary; the mode
// selects the plural extension (tax takes "es", goods is the literal
// plural, the rest a single optional s).
enum class role_mode { opt_s, opt_es, literal };
bool role_word_at(u32sv s, size_t i, u32sv base, role_mode mode) {
    if (!is_word(s[i]) || !word_boundary_before(s, i) || !ci_lit_at(s, i, base)) {
        return false;
    }
    size_t end = i + base.size();
    if (mode == role_mode::opt_es) {
        if (end + 2 <= s.size() && ci_fold(s[end]) == U'e' && ci_fold(s[end + 1]) == U's') {
            end += 2;
        }
    } else if (mode == role_mode::opt_s) {
        if (end < s.size() && ci_fold(s[end]) == U's') {
            ++end;
        }
    }
    return word_boundary_after(s, end);
}

std::optional<std::string> tr_scope_instruction(const std::string & instructions) {
    const u32s s = utf8_decode(instructions);
    // requested = re.split("[.\n]|\bExclude\b", s, maxsplit=1, IGNORECASE)[0]
    size_t cut = s.size();
    static const u32s exclude_w = ci_folded(u32s(U"exclude"));
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == U'.' || s[i] == U'\n') {
            cut = i;
            break;
        }
        if (is_word(s[i]) && word_boundary_before(s, i) && ci_lit_at(s, i, exclude_w) &&
            word_boundary_after(s, i + exclude_w.size())) {
            cut = i;
            break;
        }
    }
    const u32s requested = s.substr(0, cut);
    static const u32s fee_b = ci_folded(u32s(U"fee"));
    static const u32s tax_b = ci_folded(u32s(U"tax"));
    static const std::vector<u32s> goods_bs = {ci_folded(u32s(U"charge")),
                                               ci_folded(u32s(U"goods")),
                                               ci_folded(u32s(U"product")),
                                               ci_folded(u32s(U"service"))};
    static const role_mode goods_modes[4] = {role_mode::opt_s, role_mode::literal,
                                             role_mode::opt_s, role_mode::opt_s};
    bool r_fee = false;
    bool r_tax = false;
    bool r_goods = false;
    for (size_t i = 0; i < requested.size(); ++i) {
        if (!r_fee && role_word_at(requested, i, fee_b, role_mode::opt_s)) {
            r_fee = true;
        }
        if (!r_tax && role_word_at(requested, i, tax_b, role_mode::opt_es)) {
            r_tax = true;
        }
        for (size_t w = 0; w < goods_bs.size(); ++w) {
            // charges?/products?/services? carry the optional s; "goods"
            // is the literal plural.
            if (!r_goods && role_word_at(requested, i, goods_bs[w], goods_modes[w])) {
                r_goods = true;
                break;
            }
        }
    }
    const int sum = static_cast<int>(r_fee) + static_cast<int>(r_tax) +
                    static_cast<int>(r_goods);
    if (sum != 1) {
        return std::nullopt;
    }
    const std::string priority =
        "Evaluate exclusions first for this exact row; an exclusion overrides a "
        "general category match. ";
    if (r_fee) {
        return priority +
               "Include only a separately printed fee or surcharge. A billed product or "
               "service charge, tax, total or payment is not a fee merely because it has "
               "a monetary amount. The row label must explicitly establish that it is a "
               "fee or surcharge. ";
    }
    if (r_tax) {
        return priority +
               "Include only an explicitly identified tax, such as sales tax, VAT or "
               "GST. A product, service charge, fee, total or payment is not a tax "
               "merely because it has an amount. ";
    }
    return priority +
           "Include only billed goods or service charges. A separately identified tax, "
           "fee, surcharge, payment, subtotal or total is excluded, even though it is a "
           "monetary charge. ";
}

// ------------------------------------------------ membership_instructions kit

// Python type names for the port's TypeError messages (the reference's
// exception strings name the offending type).
const char * tr_py_type(const json & v) {
    if (v.is_null()) {
        return "NoneType";
    }
    if (v.is_boolean()) {
        return "bool";
    }
    if (v.is_number_integer()) {
        return "int";
    }
    if (v.is_number_float()) {
        return "float";
    }
    if (v.is_string()) {
        return "str";
    }
    if (v.is_array()) {
        return "list";
    }
    return "dict";
}

// spec.get("instructions", "") with the reference's re-on-non-str TypeError
// (re.* on a non-str raises "expected string or bytes-like object").
std::string tr_instructions_str(const json & spec) {
    if (!spec.contains("instructions")) {
        return "";
    }
    const json & v = spec.at("instructions");
    if (!v.is_string()) {
        throw tr_error("TypeError", "expected string or bytes-like object");
    }
    return v.get<std::string>();
}

// The trigger regex: [\r\n`"“”] | (?<!\w)'[^'\r\n]+'(?!\w) | ‘[^’]+’ |
// \b(?:literal|verbatim|quoted|quote|quotation|code|snippet|block|note|
// label|phrase)\b (ci).
bool membership_trigger_scan(u32sv s) {
    for (u32 c : s) {
        if (c == U'\r' || c == U'\n' || c == U'`' || c == U'"' || c == 0x201C ||
            c == 0x201D) {
            return true;
        }
    }
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != U'\'' || (i > 0 && is_word(s[i - 1]))) {
            continue;
        }
        size_t j = i + 1;
        while (j < s.size() && s[j] != U'\'' && s[j] != U'\r' && s[j] != U'\n') {
            ++j;
        }
        if (j > i + 1 && j < s.size() && s[j] == U'\'' &&
            (j + 1 == s.size() || !is_word(s[j + 1]))) {
            return true;
        }
    }
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != 0x2018) {
            continue;
        }
        size_t j = i + 1;
        while (j < s.size() && s[j] != 0x2019) {
            ++j;
        }
        if (j > i + 1 && j < s.size()) {
            return true;
        }
    }
    static const std::vector<u32s> words = {ci_folded(u32s(U"literal")),
                                            ci_folded(u32s(U"verbatim")),
                                            ci_folded(u32s(U"quoted")),
                                            ci_folded(u32s(U"quote")),
                                            ci_folded(u32s(U"quotation")),
                                            ci_folded(u32s(U"code")),
                                            ci_folded(u32s(U"snippet")),
                                            ci_folded(u32s(U"block")),
                                            ci_folded(u32s(U"note")),
                                            ci_folded(u32s(U"label")),
                                            ci_folded(u32s(U"phrase"))};
    for (size_t i = 0; i < s.size(); ++i) {
        if (word_at(s, i, words)) {
            return true;
        }
    }
    return false;
}

// \s+ run end.
size_t nj_skip_ws(u32sv s, size_t i) {
    while (i < s.size() && unicode_classes::uc_space(s[i])) {
        ++i;
    }
    return i;
}

// do\s+not | don't | never (ci; the pattern carries no \b).
bool nj_verb_neg(u32sv s, size_t q, size_t & end) {
    static const u32s do_w = ci_folded(u32s(U"do"));
    static const u32s not_w = ci_folded(u32s(U"not"));
    static const u32s dont_w = ci_folded(u32s(U"don't"));
    static const u32s never_w = ci_folded(u32s(U"never"));
    if (ci_lit_at(s, q, do_w)) {
        const size_t k = nj_skip_ws(s, q + 2);
        if (k > q + 2 && ci_lit_at(s, k, not_w)) {
            end = k + 3;
            return true;
        }
    }
    if (ci_lit_at(s, q, dont_w)) {
        end = q + 5;
        return true;
    }
    if (ci_lit_at(s, q, never_w)) {
        end = q + 5;
        return true;
    }
    return false;
}

// join | combine | merge (ci).
bool nj_verb_join(u32sv s, size_t q, size_t & end) {
    static const std::vector<u32s> verbs = {ci_folded(u32s(U"join")),
                                            ci_folded(u32s(U"combine")),
                                            ci_folded(u32s(U"merge"))};
    for (const u32s & w : verbs) {
        if (ci_lit_at(s, q, w)) {
            end = q + w.size();
            return true;
        }
    }
    return false;
}

// The target: (?:(?:wrapped|multiline|multi-line|continuation)\s+)?
// (?:descriptions?(?:\s+lines?)?|lines?|(?:distinct|separate|duplicate|
// repeated|physical)\s+rows?) - ci substrings, no \b. Collects every
// possible end (the greedy s? backtracking included); the caller's
// existence DFS makes the order irrelevant.
std::vector<size_t> nj_target_ends(u32sv s, size_t q) {
    static const std::vector<u32s> wrapped_ws = {ci_folded(u32s(U"wrapped")),
                                                 ci_folded(u32s(U"multiline")),
                                                 ci_folded(u32s(U"multi-line")),
                                                 ci_folded(u32s(U"continuation"))};
    static const u32s desc_w = ci_folded(u32s(U"description"));
    static const u32s line_w = ci_folded(u32s(U"line"));
    static const u32s row_w = ci_folded(u32s(U"row"));
    static const std::vector<u32s> adj_ws = {ci_folded(u32s(U"distinct")),
                                             ci_folded(u32s(U"separate")),
                                             ci_folded(u32s(U"duplicate")),
                                             ci_folded(u32s(U"repeated")),
                                             ci_folded(u32s(U"physical"))};
    std::vector<size_t> ends;
    const auto s_at = [&](size_t p) { return p < s.size() && ci_fold(s[p]) == U's'; };
    auto main = [&](size_t pos) {
        // descriptions?(?:\s+lines?)?
        if (ci_lit_at(s, pos, desc_w)) {
            const size_t e = pos + desc_w.size();
            for (int plural = 0; plural < 2; ++plural) {
                size_t base = e;
                if (plural == 0) {
                    if (!s_at(e)) {
                        continue;  // no 's': the plural branch is dead
                    }
                    base = e + 1;
                }
                const size_t k = nj_skip_ws(s, base);
                if (k > base && ci_lit_at(s, k, line_w)) {
                    const size_t le = k + line_w.size();
                    ends.push_back(le);
                    if (s_at(le)) {
                        ends.push_back(le + 1);
                    }
                }
                ends.push_back(base);  // the optional group skipped
            }
        }
        // lines?
        if (ci_lit_at(s, pos, line_w)) {
            const size_t le = pos + line_w.size();
            ends.push_back(le);
            if (s_at(le)) {
                ends.push_back(le + 1);
            }
        }
        // (adj)\s+rows?
        for (const u32s & adj : adj_ws) {
            if (ci_lit_at(s, pos, adj)) {
                const size_t k = nj_skip_ws(s, pos + adj.size());
                if (k > pos + adj.size() && ci_lit_at(s, k, row_w)) {
                    const size_t re = k + row_w.size();
                    ends.push_back(re);
                    if (s_at(re)) {
                        ends.push_back(re + 1);
                    }
                }
            }
        }
    };
    // Optional wrapped prefix: the word + \s+ required.
    for (const u32s & w : wrapped_ws) {
        if (ci_lit_at(s, q, w)) {
            const size_t k = nj_skip_ws(s, q + w.size());
            if (k > q + w.size()) {
                main(k);
            }
        }
    }
    main(q);
    return ends;
}

// \s*[.;]?\s* at the end of the clause.
bool nj_trailing(u32sv s, size_t pos) {
    size_t t = nj_skip_ws(s, pos);
    if (t < s.size() && (s[t] == U'.' || s[t] == U';')) {
        ++t;
    }
    t = nj_skip_ws(s, t);
    return t == s.size();
}

// (?:\s+or\s+(?:join|combine|merge)\s+target)*\s*[.;]?\s* $ at pos.
bool nj_rep(u32sv s, size_t pos) {
    const size_t k = nj_skip_ws(s, pos);
    if (k > pos && k + 2 <= s.size() && ci_fold(s[k]) == U'o' &&
        ci_fold(s[k + 1]) == U'r') {
        const size_t j = nj_skip_ws(s, k + 2);
        if (j > k + 2) {
            size_t vend2;
            if (nj_verb_join(s, j, vend2)) {
                const size_t j2 = nj_skip_ws(s, vend2);
                if (j2 > vend2) {
                    for (size_t e : nj_target_ends(s, j2)) {
                        if (nj_rep(s, e)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    return nj_trailing(s, pos);
}

// The negative_join fullmatch: \s*(?:do\s+not|don't|never)\s+
// (?:join|combine|merge)\s+target (?:\s+or\s+(?:join|combine|merge)\s+
// target)*\s*[.;]?\s* (ci). The verb group is REQUIRED between the negation
// and the target ("do not separate rows" is not a negative join).
bool nj_fullmatch(u32sv s) {
    const size_t i0 = nj_skip_ws(s, 0);
    size_t vend;
    if (!nj_verb_neg(s, i0, vend)) {
        return false;
    }
    const size_t i = nj_skip_ws(s, vend);
    if (i == vend) {
        return false;  // \s+ after the negation group
    }
    size_t vjen;
    if (!nj_verb_join(s, i, vjen)) {
        return false;
    }
    const size_t t = nj_skip_ws(s, vjen);
    if (t == vjen) {
        return false;  // \s+ between the verb and the target
    }
    for (size_t e : nj_target_ends(s, t)) {
        if (nj_rep(s, e)) {
            return true;
        }
    }
    return false;
}

std::string tr_membership_instructions(const std::string & instructions) {
    const u32s s = utf8_decode(instructions);
    if (membership_trigger_scan(s)) {
        return instructions;
    }
    const std::vector<u32s> clauses = split_clauses(s);
    bool any_full = false;
    for (const u32s & c : clauses) {
        if (nj_fullmatch(c)) {
            any_full = true;
            break;
        }
    }
    if (!any_full) {
        return instructions;
    }
    u32s joined;
    for (const u32s & c : clauses) {
        if (!nj_fullmatch(c)) {
            joined.append(c);
        }
    }
    return utf8_encode(py_strip(joined));
}

// ---------------------------------------------------------------- scoped_pairs

std::optional<json> tr_scoped_pairs(const std::string & source, const json & spec) {
    const std::string instructions = tr_instructions_str(spec);
    const std::optional<std::string> scope_instruction =
        tr_scope_instruction(instructions);
    if (!spec.contains("items")) {
        throw tr_error("KeyError", "items");
    }
    const json & items = spec.at("items");
    if (!items.contains("properties")) {
        throw tr_error("KeyError", "properties");
    }
    const json & properties = items.at("properties");
    if (properties.size() != 2 || !scope_instruction.has_value()) {
        return std::nullopt;
    }
    // re.match("\s*Only\b[^.\n]*\brows\b", instructions, IGNORECASE)
    if (!only_rows_match(utf8_decode(instructions))) {
        return std::nullopt;
    }
    // summar/calculat/... or \buse\b...\bas\b gate
    if (summar_or_use_as(utf8_decode(instructions))) {
        return std::nullopt;
    }
    std::vector<std::string> texts;
    std::vector<std::string> numbers;
    for (const auto & [name, child] : properties.items()) {
        if (child.contains("type") && child.at("type").is_string()) {
            const std::string t = child.at("type").get<std::string>();
            if (t == "text") {
                texts.push_back(name);
            } else if (t == "number") {
                numbers.push_back(name);
            }
        }
        if (child.contains("knowledge") && py_truthy(child.at("knowledge"))) {
            return std::nullopt;
        }
    }
    if (texts.size() != 1 || numbers.size() != 1) {
        return std::nullopt;
    }
    // \b(?:exact|verbatim)\b[^.\n]*\b(?:printed|row)\b[^.\n]*\blabel\b
    // on the text child's instructions.
    if (!label_instruction_match(
            utf8_decode(tr_instructions_str(properties.at(texts[0]))))) {
        return std::nullopt;
    }
    json names = json::object();
    for (const auto & [name, child] : properties.items()) {
        (void) child;
        names[tr_column(name)] = json(name);
    }
    if (names.size() != properties.size()) {
        return std::nullopt;
    }
    const std::vector<std::string> keys = {tr_column(texts[0]), tr_column(numbers[0])};
    std::vector<json> tables;
    const u32 delims[3] = {U'|', U'\t', U';'};
    const std::vector<u32s> lines = py_splitlines(utf8_decode(source));
    for (u32 delim : delims) {
        json rows_arr = json::array();
        size_t offset = 0;
        for (const u32s & line : lines) {
            if (py_find(line, u32s(1, delim)) >= 0) {
                const csv_result cres = csv_single_line(line, delim);
                if (cres.error) {
                    return std::nullopt;  // scoped_pairs catches: None
                }
                if (!cres.has_row) {
                    throw tr_error("StopIteration",
                                   "next(csv.reader(...)) on an empty reader");
                }
                std::vector<std::string> cells;
                for (const u32s & c : cres.row) {
                    cells.push_back(utf8_encode(py_strip(c)));
                }
                if (cells.size() != 2) {
                    return std::nullopt;
                }
                bool all_cells = true;
                for (const std::string & c : cells) {
                    if (c.empty()) {
                        all_cells = false;
                        break;
                    }
                }
                if (!all_cells) {
                    return std::nullopt;
                }
                auto row = tr_source_row(cells, keys, utf8_encode(line), offset,
                                         properties, names);
                if (!row.has_value()) {
                    return std::nullopt;
                }
                (*row)["eligibility_only"] = json(true);
                (*row)["scope_instruction"] = json(*scope_instruction);
                rows_arr.push_back(*row);
            }
            offset += line.size();
        }
        if (rows_arr.size() >= 2) {
            tables.push_back(rows_arr);
        }
    }
    if (tables.size() != 1) {
        return std::nullopt;
    }
    return tables[0];
}

// -------------------------------------------------------------------- prepare

json tr_prepare(const std::string & source, const json & fields, bool has_media,
                bool allow_scoped_pairs) {
    json result = json::object();
    if (has_media) {
        return result;
    }
    for (const auto & [name, spec] : fields.items()) {
        // spec.get("type") != "list" or not isinstance(item, dict) or
        // item.get("type") != "object" -> continue (short-circuit order).
        if (!spec.contains("type") || !spec.at("type").is_string() ||
            spec.at("type").get<std::string>() != "list") {
            continue;
        }
        if (!spec.contains("items") || !spec.at("items").is_object()) {
            continue;
        }
        const json & item = spec.at("items");
        if (!item.contains("type") || !item.at("type").is_string() ||
            item.at("type").get<std::string>() != "object") {
            continue;
        }
        const std::string instructions = tr_instructions_str(spec);
        const bool explicit_rows = explicit_rows_match(utf8_decode(instructions));
        const bool wrapped = tr_join_wrapped_descriptions(instructions);
        std::optional<json> rows;
        if (explicit_rows) {
            if (!item.contains("properties")) {
                throw tr_error("KeyError", "properties");
            }
            rows = tr_candidates(source, item.at("properties"), wrapped);
        } else if (allow_scoped_pairs) {
            rows = tr_scoped_pairs(source, spec);
        }
        if (rows.has_value() && !rows->empty()) {
            // max_items gate: spec.get("max_items", 32).
            long long max_items = 32;
            if (spec.contains("max_items")) {
                const json & mi = spec.at("max_items");
                if (mi.is_boolean()) {
                    max_items = mi.get<bool>() ? 1 : 0;
                } else if (mi.is_number_integer()) {
                    max_items = mi.get<int64_t>();
                } else if (mi.is_number_float()) {
                    max_items = static_cast<long long>(mi.get<double>());
                } else {
                    throw tr_error("TypeError",
                                   std::string(
                                       "'<=' not supported between instances of 'int' and '") +
                                       tr_py_type(mi) + "'");
                }
            }
            if (static_cast<long long>(rows->size()) <= max_items) {
                if (!item.contains("properties")) {
                    throw tr_error("KeyError", "properties");
                }
                const json & props = item.at("properties");
                bool missing_columns = false;
                for (const auto & [key, child] : props.items()) {
                    if (child.contains("type") && child.at("type").is_string() &&
                        child.at("type").get<std::string>() == "number") {
                        bool all_none = true;
                        for (const json & row : *rows) {
                            const json & v = row.at("values").at(key);
                            if (!v.is_null()) {
                                all_none = false;
                                break;
                            }
                        }
                        if (all_none) {
                            missing_columns = true;
                            break;
                        }
                    }
                }
                if (missing_columns) {
                    for (json & row : *rows) {
                        row["eligibility_only"] = json(true);
                    }
                }
                result[name] = *rows;
            }
        }
    }
    return result;
}

// ------------------------------------------------------------------- row_spec

json tr_row_spec(const json & spec, const json & row, bool eligibility) {
    std::vector<std::string> missing;
    for (const auto & [name, value] : row.at("values").items()) {
        if (value.is_null()) {
            missing.push_back(name);
        }
    }
    std::string missing_instruction;
    if (!missing.empty()) {
        missing_instruction =
            "Missing cells or entire columns do not exclude an otherwise matching "
            "row. These source cells are missing and must remain null: ";
        for (size_t i = 0; i < missing.size(); ++i) {
            if (i) {
                missing_instruction += ", ";
            }
            missing_instruction += missing[i];
        }
        missing_instruction += ". ";
    }
    const std::string scope = tr_membership_instructions(tr_instructions_str(spec));
    if (eligibility) {
        std::string row_scope;
        if (row.contains("scope_instruction")) {
            const json & v = row.at("scope_instruction");
            if (!v.is_string()) {
                throw tr_error("TypeError",
                               std::string("can only concatenate str (not \"") +
                                   tr_py_type(v) + "\") to str");
            }
            row_scope = v.get<std::string>();
        }
        json out = json::object();
        out["type"] = json("boolean");
        out["nullable"] = json(false);
        out["instructions"] = json(
            "Classify exactly this physical source row for inclusion in the "
            "requested list. Return true if and only if this row satisfies the "
            "requested list instructions. Return false if the row is excluded, "
            "unrelated, or does not belong to the requested list, even though it "
            "exists. This is an eligibility decision, not a request to copy its "
            "cells. " +
            missing_instruction + row_scope + "Requested list instructions: " + scope +
            "\nExact physical source row: " + row.at("line").get<std::string>());
        return out;
    }
    if (!spec.contains("items")) {
        throw tr_error("KeyError", "items");
    }
    const json & items = spec.at("items");
    if (!items.contains("properties")) {
        throw tr_error("KeyError", "properties");
    }
    json properties = json::object();
    for (const auto & [name, child] : items.at("properties").items()) {
        if (!row.at("values").contains(name)) {
            throw tr_error("KeyError", name);
        }
        const json & value = row.at("values").at(name);
        json new_child = child;  // {**child}
        new_child["nullable"] = json(value.is_null());
        json enum_arr = json::array();
        enum_arr.push_back(value);
        new_child["enum"] = enum_arr;
        properties[name] = new_child;
    }
    json out = items;  // {**spec["items"]}
    out["properties"] = properties;
    out["nullable"] = json(true);
    out["instructions"] = json(
        scope + "\nRead only this exact physical source row: " +
        py_dumps_str(utf8_decode(row.at("line").get<std::string>())) +
        "\nReturn null if this row does not satisfy the requested scope. "
        "Otherwise copy its cells together. " + missing_instruction +
        "Do not substitute a different row. Missing cells are null. This query "
        "has no list ordinal to count.");
    return out;
}

// ------------------------------------------------------- local_scope_context

std::pair<json, json> tr_local_scope_context(const json & rows, const json & queries,
                                             size_t offset) {
    json empty = json::object();
    if (rows.empty()) {
        return {empty, empty};
    }
    for (const json & row : rows) {
        if (!row.contains("scope_instruction") ||
            !py_truthy(row.at("scope_instruction"))) {
            return {empty, empty};
        }
    }
    // zip(queries, rows, strict=True)
    if (queries.size() != rows.size()) {
        throw tr_error("ValueError",
                       queries.size() < rows.size()
                           ? "zip() argument 2 is longer than argument 1"
                           : "zip() argument 2 is shorter than argument 1");
    }
    // dict.fromkeys(queries, LOCAL_SCOPE_INPUT): first-occurrence order.
    json inputs = json::object();
    for (const json & q : queries) {
        const std::string key = q.get<std::string>();
        if (!inputs.contains(key)) {
            inputs[key] = json(TR_LOCAL_SCOPE_INPUT);
        }
    }
    // {query: f"source_scope_{offset + index}"} over enumerate(pairs, 1):
    // a repeated query keeps its first position, takes the last value.
    json names = json::object();
    for (size_t idx = 0; idx < queries.size(); ++idx) {
        const std::string key = queries.at(idx).get<std::string>();
        names[key] = json("source_scope_" + std::to_string(offset + idx + 1));
    }
    return {inputs, names};
}

// ------------------------------------------------------------------ assemble

double tr_num(const json & v) {
    if (v.is_boolean()) {  // Python bool compares as int
        return v.get<bool>() ? 1.0 : 0.0;
    }
    if (v.is_number_integer()) {
        return static_cast<double>(v.get<int64_t>());
    }
    return v.get<double>();
}

json tr_assemble(const json & predictions, const json & rows, const json & queries,
                 bool eligibility) {
    std::vector<json> checks;
    for (const json & q : queries) {
        const std::string name = q.get<std::string>();
        if (!predictions.contains(name)) {
            throw tr_error("KeyError", name);
        }
        checks.push_back(predictions.at(name));
    }
    // zip(rows, checks, strict=True)
    if (rows.size() != checks.size()) {
        throw tr_error("ValueError",
                       rows.size() < checks.size()
                           ? "zip() argument 2 is longer than argument 1"
                           : "zip() argument 2 is shorter than argument 1");
    }
    std::vector<size_t> selected;
    for (size_t i = 0; i < checks.size(); ++i) {
        const json & answer = checks.at(i);
        bool take;
        if (eligibility) {
            take = answer.contains("value") && answer.at("value").is_boolean() &&
                   answer.at("value").get<bool>();
        } else {
            take = answer.contains("value") && !answer.at("value").is_null();
        }
        if (take) {
            selected.push_back(i);
        }
    }
    bool valid = true;
    for (const json & answer : checks) {
        const bool v = answer.contains("valid") ? py_truthy(answer.at("valid")) : false;
        const bool c =
            answer.contains("complete") ? py_truthy(answer.at("complete")) : false;
        if (!v || !c) {
            valid = false;
        }
    }
    bool scored = true;
    json p_null = json(0.0);
    std::string p_null_method;
    if (eligibility) {
        // type(answer.get("value")) is bool over every check.
        for (const json & answer : checks) {
            if (!(answer.contains("value") && answer.at("value").is_boolean())) {
                valid = false;
            }
        }
        // p_excluded: int/float (not bool), finite, 0 <= score <= 1.
        scored = true;
        for (const json & answer : checks) {
            if (!answer.contains("p_excluded")) {
                scored = false;
                break;
            }
            const json & score = answer.at("p_excluded");
            if (!(score.is_number() && !score.is_boolean())) {
                scored = false;
                break;
            }
            const double d = tr_num(score);
            if (!std::isfinite(d) || d < 0 || d > 1) {
                scored = false;
                break;
            }
        }
        valid = valid && scored;
        if (scored) {
            bool all_pos = true;
            double sum = 0.0;
            for (const json & answer : checks) {
                const double d = tr_num(answer.at("p_excluded"));
                if (!(d > 0)) {
                    all_pos = false;
                    break;
                }
                sum += std::log(d);
            }
            // exp(sum(log(p))) over all checks; 0.0 unless every p > 0.
            p_null = json(all_pos ? std::exp(sum) : 0.0);
        }
        p_null_method = scored ? "product_source_row_exclusion_probabilities"
                               : "unavailable_source_row_exclusion_probability";
    } else {
        if (checks.empty()) {
            throw tr_error("ValueError", "min() arg is an empty sequence");
        }
        // min(get("p_null", 0.0)): the winning json value keeps its type;
        // the first element is never compared (a single non-number passes
        // through min() like in the reference; bool compares as int).
        bool first = true;
        for (const json & answer : checks) {
            json v;
            if (answer.contains("p_null")) {
                v = answer.at("p_null");
            } else {
                v = json(0.0);
            }
            if (first) {
                p_null = v;
                first = false;
                continue;
            }
            // Python 'v < best'.
            const bool vn = v.is_number() || v.is_boolean();
            const bool bn = p_null.is_number() || p_null.is_boolean();
            if (vn && bn) {
                if (tr_num(v) < tr_num(p_null)) {
                    p_null = v;
                }
            } else {
                throw tr_error("TypeError",
                               std::string("'<' not supported between instances of '") +
                                   tr_py_type(v) + "' and '" + tr_py_type(p_null) + "'");
            }
        }
        p_null_method = "minimum_source_row_null_probability";
    }
    double log_probability = 0.0;
    const char * sum_tn = "int";  // Python's sum() starts from int 0
    bool lp_sum_is_int = true;    // an all-int sum stays int, like Python
    for (const json & answer : checks) {
        if (answer.contains("log_probability")) {
            const json & lp = answer.at("log_probability");
            if (!lp.is_number() && !lp.is_boolean()) {
                throw tr_error("TypeError",
                               std::string("unsupported operand type(s) for +: '") +
                                   sum_tn + "' and '" + tr_py_type(lp) + "'");
            }
            if (lp.is_number_float()) {
                sum_tn = "float";
                lp_sum_is_int = false;
            }
            log_probability += tr_num(lp);
        } else {
            log_probability += -INFINITY;
            sum_tn = "float";
            lp_sum_is_int = false;
        }
    }
    const bool lp_none = !std::isfinite(log_probability);
    json result = json::object();
    json value_arr = json::array();
    json confidences = json::array();
    json p_nulls = json::array();
    json spans_arr = json::array();
    json property_spans = json::array();
    for (size_t i : selected) {
        const json & answer = checks.at(i);
        if (eligibility) {
            value_arr.push_back(rows.at(i).at("values"));  // dict(row["values"])
        } else {
            value_arr.push_back(answer.at("value"));
        }
        confidences.push_back(
            answer.contains("confidence") ? answer.at("confidence") : json(0.0));
        const char * const pk = eligibility ? "p_excluded" : "p_null";
        p_nulls.push_back(answer.contains(pk) ? answer.at(pk) : json(0.0));
        spans_arr.push_back(json(nullptr));
        property_spans.push_back(rows.at(i).at("spans"));
    }
    result["value"] = value_arr;
    result["valid"] = json(valid);
    result["complete"] = json(valid);
    double confidence = 0.0;
    if (valid && !lp_none) {
        confidence = std::exp(std::min(0.0, log_probability));
    }
    result["confidence"] = json(confidence);
    result["confidence_method"] =
        json(std::string(eligibility ? "ar_source_row_eligibility_probability"
                                     : "ar_source_row_sequence_probability"));
    result["p_null"] = p_null;
    result["p_null_method"] = json(p_null_method);
    result["confidences"] = confidences;
    result["p_nulls"] = p_nulls;
    result["spans"] = spans_arr;
    result["property_spans"] = property_spans;
    if (!lp_none) {
        result["log_probability"] = lp_sum_is_int
            ? json(static_cast<int64_t>(log_probability))
            : json(log_probability);
    }
    if (eligibility && !scored) {
        result.erase("p_nulls");
    }
    if (!valid) {
        result["failure_reason"] = json(std::string(
            eligibility && !scored ? "source_row_eligibility_unscored"
                                   : "source_row_read_incomplete"));
    }
    return result;
}
