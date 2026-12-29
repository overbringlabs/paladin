// D5 golden replay for the generative decode port (S12b)
// (tools/server/server-generative-decode).
//
// Replays the battery recorded by the reference oracle generator:
//   python3 tests/heuristics/gen_generative_decode.py --ref <clairic_runtime dir>
// writes tests/heuristics/generative-decode.json. The step_oracle section is
// a torch replay of the reference _ConstrainedScores (ast-extracted from
// native.py): the same logits rows + grammar masks drive the ported loop core
// here, compared with the recorded chosen ids (exact), logprobs and
// first-step captures (special-aware, 1e-5 tolerance - the reference computes
// float32 log_softmax and promotes via .tolist()). The accounting section
// mirrors native.py:404-417/:429-433 over synthetic streams; the grammar
// sections compile the reference-EMITTED strings through the real GBNM
// sampler against the qwen35 vocab fixture; constraint satisfaction steers a
// mock logits stream through the real grammar sampler (allowed-token
// derivations + a violating-token negative control).
//
// usage: test-generative-decode <goldens.json> <vocab.gguf> [filter-regex]

#include "testing.h"

#include "server-generative-decode.h"

#include "common.h"
#include "llama.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

namespace gd = server_generative_decode;

namespace {

std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "test-generative-decode: cannot open " << path << "\n";
        std::exit(2);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string clip(const std::string & s, size_t max_len = 80) {
    return s.size() <= max_len ? s : s.substr(0, max_len) + "...";
}

// Golden float encoding: JSON number, or "inf"/"-inf"/"nan" string (the
// generator cannot write bare Infinity/NaN literals into strict JSON).
double dec_special(const json & v) {
    if (v.is_number()) {
        return v.get<double>();
    }
    const std::string s = v.get<std::string>();
    if (s == "inf")  return  std::numeric_limits<double>::infinity();
    if (s == "-inf") return -std::numeric_limits<double>::infinity();
    if (s == "nan")  return  std::numeric_limits<double>::quiet_NaN();
    std::cerr << "test-generative-decode: bad special float: " << s << "\n";
    std::exit(2);
}

// Special-aware float comparison: NaN == NaN, signed infinities exact,
// finite values within 1e-5 (float32 log_softmax vs float64 record).
bool sp_eq(double got, double want) {
    if (std::isnan(want)) {
        return std::isnan(got);
    }
    if (std::isinf(want)) {
        return got == want;
    }
    if (std::isinf(got) || std::isnan(got)) {
        return false;
    }
    return std::fabs(got - want) <= 1e-5;
}

void check_num(testing & t, const std::string & name, double got, const json & want) {
    ++t.assertions;
    if (sp_eq(got, dec_special(want))) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "NUM MISMATCH : " << name << " got=" << got
          << " want=" << want.dump_safe() << "\n";
}

void check_tok(testing & t, const std::string & name, llama_token got, llama_token want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "TOKEN MISMATCH : " << name << " got=" << got << " want=" << want << "\n";
}

void check_str(testing & t, const std::string & name, const std::string & got,
               const std::string & want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "STRING MISMATCH : " << name << "\n";
    t.out << t.indent() << "  got :  " << clip(got, 200) << "\n";
    t.out << t.indent() << "  want:  " << clip(want, 200) << "\n";
}

void check_bool(testing & t, const std::string & name, bool got, bool want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "BOOL MISMATCH : " << name << " got=" << got << " want=" << want << "\n";
}

void check_int(testing & t, const std::string & name, int got, int want) {
    ++t.assertions;
    if (got == want) {
        return;
    }
    ++t.failures;
    t.out << t.indent() << "INT MISMATCH : " << name << " got=" << got << " want=" << want << "\n";
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 8);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()),
                               /* add_special = */ false, /* parse_special = */ false);
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()),
                           false, false);
    }
    if (n < 0) {
        std::cerr << "test-generative-decode: tokenize failed for: " << clip(text) << "\n";
        std::exit(2);
    }
    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

// A candidate-array fixture for driving the real grammar sampler over small
// synthetic logits rows (the entry's mask plumbing, test-local).
struct sampler_fixture {
    llama_sampler                 * grammar = nullptr;
    std::vector<llama_token_data>   candidates;
    llama_token_data_array          cur_p {};

    explicit sampler_fixture(const llama_vocab * vocab, const std::string & gbnf)
        : grammar(llama_sampler_init_grammar(vocab, gbnf.c_str(), "root")),
          candidates(static_cast<size_t>(llama_vocab_n_tokens(vocab))) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            candidates[i] = llama_token_data{ static_cast<llama_token>(i), 0.0f, 0.0f };
        }
        cur_p = llama_token_data_array{ candidates.data(), candidates.size(), -1, false };
    }

    ~sampler_fixture() {
        if (grammar != nullptr) {
            llama_sampler_free(grammar);
        }
    }

    bool ok() const { return grammar != nullptr; }

    // in-place mask: fill candidates from buf, apply the grammar, write back
    void mask(float * buf, int n_logits) {
        for (int i = 0; i < n_logits; ++i) {
            candidates[static_cast<size_t>(i)].logit = buf[i];
        }
        llama_sampler_apply(grammar, &cur_p);
        for (int i = 0; i < n_logits; ++i) {
            buf[i] = candidates[static_cast<size_t>(i)].logit;
        }
    }

    void accept(llama_token token) {
        llama_sampler_accept(grammar, token);
    }
};

// rows[k] -> forward hook copying step k's logits row into the loop buffer.
gd::decode_loop_hooks row_hooks(std::vector<std::vector<float>> & rows,
                                std::function<void(float *, int)> mask,
                                std::function<void(llama_token)> accept) {
    gd::decode_loop_hooks hooks;
    hooks.forward = [&](int step, float * buf) {
        const std::vector<float> & row = rows[static_cast<size_t>(step)];
        for (size_t i = 0; i < row.size(); ++i) {
            buf[i] = row[i];
        }
    };
    hooks.mask   = std::move(mask);
    hooks.accept = std::move(accept);
    return hooks;
}

// --------------------------------------------------------------------------
// sections
// --------------------------------------------------------------------------

// {"parameters", "expect": ebnf-verbatim|converts|error, ...}
void test_grammar_dispatch(testing & t, const json & goldens, const llama_vocab * vocab) {
    const json & cases = goldens.at("sections").at("grammar_dispatch");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = "grammar_dispatch[" + std::to_string(k) + "] " +
                                 c.at("name").get<std::string>();
        const json params = c.at("parameters");
        const std::string expect = c.at("expect").get<std::string>();

        if (expect == "error") {
            ++t.assertions;
            try {
                const std::string got = gd::grammar_to_gbnf(params);
                ++t.failures;
                t.out << t.indent() << "EXPECTED DISPATCH ERROR : " << name
                      << " got result: " << clip(got) << "\n";
            } catch (const std::exception & e) {
                check_str(t, name, e.what(), c.at("error").get<std::string>());
            }
            continue;
        }

        std::string gbnf;
        try {
            gbnf = gd::grammar_to_gbnf(params);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED DISPATCH THROW : " << name << ": " << e.what() << "\n";
            continue;
        }

        if (expect == "ebnf-verbatim") {
            check_str(t, name, gbnf, c.at("gbnf").get<std::string>());
        } else if (expect == "converts") {
            ++t.assertions;
            if (gbnf.find(c.at("contains").get<std::string>()) == std::string::npos) {
                ++t.failures;
                t.out << t.indent() << "CONVERTED GRAMMAR MISSING "
                      << c.at("contains").get<std::string>() << " : " << name
                      << "\n  got: " << clip(gbnf, 200) << "\n";
            }
        } else {
            ++t.failures;
            t.out << t.indent() << "UNKNOWN EXPECT: " << name << "\n";
            continue;
        }

        // the GBNM must accept the converted/verbatim text against the real vocab
        ++t.assertions;
        sampler_fixture fx(vocab, gbnf);
        if (!fx.ok()) {
            ++t.failures;
            t.out << t.indent() << "GRAMMAR COMPILE FAILED : " << name << "\n";
        }
    }
}

void test_caps(testing & t, const json & goldens) {
    const json & caps = goldens.at("meta").at("caps");
    for (const json & v : caps.at("accepted")) {
        const int want = v.get<int>();
        try {
            check_int(t, "cap accepted " + std::to_string(want),
                      gd::cap_for_max_new_tokens(want), want);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "CAP THREW : " << want << " : " << e.what() << "\n";
        }
    }
    for (const json & v : caps.at("rejected")) {
        const int bad = v.get<int>();
        ++t.assertions;
        bool threw = false;
        try {
            gd::cap_for_max_new_tokens(bad);
        } catch (const std::exception & e) {
            threw = std::string(e.what()).find("max_new_tokens") != std::string::npos;
        }
        if (!threw) {
            ++t.failures;
            t.out << t.indent() << "CAP NOT ENFORCED: " << bad << "\n";
        }
    }
}

void test_step_oracle(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("step_oracle");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = "step_oracle[" + std::to_string(k) + "] " +
                                 c.at("name").get<std::string>();
        const int n_logits = c.at("n_logits").get<int>();
        const int n_steps  = c.at("n_steps").get<int>();

        std::vector<std::vector<float>> rows;
        for (const json & row : c.at("rows")) {
            std::vector<float> r;
            r.reserve(row.size());
            for (const json & v : row) {
                r.push_back(static_cast<float>(dec_special(v)));
            }
            rows.push_back(std::move(r));
        }

        std::vector<char> allowed(static_cast<size_t>(n_logits), 0);
        for (const json & v : c.at("allowed")) {
            allowed[static_cast<size_t>(v.get<int>())] = 1;
        }
        std::vector<llama_token> score_ids;
        for (const json & v : c.at("score_ids")) {
            score_ids.push_back(v.get<llama_token>());
        }

        auto mask = [&](float * buf, int) {
            for (int i = 0; i < n_logits; ++i) {
                if (!allowed[static_cast<size_t>(i)]) {
                    buf[i] = -INFINITY;
                }
            }
        };

        const std::vector<llama_token> no_stop;
        gd::decode_accounting acc;
        try {
            acc = gd::run_constrained_decode(row_hooks(rows, mask, nullptr),
                                             n_logits, n_steps,
                                             no_stop, score_ids, /* capture = */ true);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED THROW : " << name << ": " << e.what() << "\n";
            continue;
        }

        const json & want_chosen = c.at("expected_chosen");
        check_int(t, name + " steps", static_cast<int>(acc.output_ids.size()),
                  static_cast<int>(want_chosen.size()));
        for (size_t i = 0; i < want_chosen.size() && i < acc.output_ids.size(); ++i) {
            check_tok(t, name + " chosen[" + std::to_string(i) + "]",
                      acc.output_ids[i], want_chosen[i].at(1).get<llama_token>());
            check_num(t, name + " logprob[" + std::to_string(i) + "]",
                      acc.output_token_logprobs[i].first, want_chosen[i].at(0));
        }

        const json & want_first = c.at("expected_first");
        check_int(t, name + " first size", static_cast<int>(acc.first.size()),
                  static_cast<int>(want_first.size()));
        for (size_t i = 0; i < want_first.size() && i < acc.first.size(); ++i) {
            check_num(t, name + " first[" + std::to_string(i) + "] logprob",
                      acc.first[i].first, want_first[i].at(0));
            check_tok(t, name + " first[" + std::to_string(i) + "] id",
                      acc.first[i].second, want_first[i].at(1).get<llama_token>());
        }
    }
}

void test_accounting(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("accounting");
    const std::string consistency_error =
        goldens.at("meta").at("error_strings").at("consistency").at("value").get<std::string>();

    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = "accounting[" + std::to_string(k) + "] " +
                                 c.at("name").get<std::string>();
        const int n_logits = c.at("n_logits").get<int>();
        const int cap      = c.at("cap").get<int>();

        // steer each step's argmax onto the recorded stream token
        std::vector<std::vector<float>> rows;
        for (const json & v : c.at("stream")) {
            std::vector<float> row(static_cast<size_t>(n_logits), 0.0f);
            row[static_cast<size_t>(v.get<int>())] = 10.0f; // unique max
            rows.push_back(std::move(row));
        }

        std::vector<llama_token> stop_ids;
        for (const json & v : c.at("stop_token_ids")) {
            stop_ids.push_back(v.get<llama_token>());
        }

        gd::decode_accounting acc;
        try {
            acc = gd::run_constrained_decode(row_hooks(rows, nullptr, nullptr),
                                             n_logits, cap, stop_ids, {}, /* capture = */ true);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED THROW : " << name << ": " << e.what() << "\n";
            continue;
        }

        const json & want = c.at("expected");
        check_int(t, name + " completion", acc.completion_tokens,
                  want.at("completion_tokens").get<int>());
        check_bool(t, name + " finished_by_stop", acc.finished_by_stop,
                   want.at("finish_reason").at("type").get<std::string>() == "stop");
        check_int(t, name + " output size", static_cast<int>(acc.output_ids.size()),
                  static_cast<int>(want.at("output_ids").size()));
        for (size_t i = 0; i < want.at("output_ids").size() && i < acc.output_ids.size(); ++i) {
            check_tok(t, name + " output[" + std::to_string(i) + "]",
                      acc.output_ids[i], want.at("output_ids")[i].get<llama_token>());
        }
        if (acc.finished_by_stop) {
            check_tok(t, name + " matched", acc.matched_stop_token,
                      want.at("finish_reason").at("matched").get<llama_token>());
        } else {
            check_tok(t, name + " no match token", acc.matched_stop_token, LLAMA_TOKEN_NULL);
        }
        // :421 guarantee holds on the recorded streams
        ++t.assertions;
        try {
            gd::check_token_logprob_consistency(acc.output_ids, acc.output_token_logprobs);
        } catch (const std::exception &) {
            ++t.failures;
            t.out << t.indent() << "CONSISTENCY FALSE POSITIVE : " << name << "\n";
        }
    }

    // tamper paths: the exact :421 string on drift
    {
        const std::vector<llama_token> ids = {5, 9, 31};
        std::vector<std::pair<double, llama_token>> lps = {
            {-0.5, 5}, {-0.25, 9}, {-0.125, 31},
        };

        ++t.assertions;
        try {
            gd::check_token_logprob_consistency(ids, lps); // clean stream passes
        } catch (const std::exception &) {
            ++t.failures;
            t.out << t.indent() << "CONSISTENCY: clean stream threw\n";
        }

        std::vector<std::pair<double, llama_token>> tampered = lps;
        tampered[1].second = 10; // drift
        ++t.assertions;
        try {
            gd::check_token_logprob_consistency(ids, tampered);
            ++t.failures;
            t.out << t.indent() << "CONSISTENCY: tampered stream must throw\n";
        } catch (const std::exception & e) {
            check_str(t, "consistency tamper", e.what(), consistency_error);
        }

        std::vector<std::pair<double, llama_token>> shorter(lps.begin(), lps.end() - 1);
        ++t.assertions;
        try {
            gd::check_token_logprob_consistency(ids, shorter);
            ++t.failures;
            t.out << t.indent() << "CONSISTENCY: short logprob stream must throw\n";
        } catch (const std::exception & e) {
            check_str(t, "consistency short", e.what(), consistency_error);
        }
    }
}

void test_constraints(testing & t, const json & goldens, const llama_vocab * vocab) {
    // the "single"-candidate grammar from the reference emit battery:
    // root ::= "null" | "[" p0 "]"  with  p0 ::= "\"<id>\""
    const json & cases = goldens.at("sections").at("grammar_ebnf");
    const json & c = cases.at(0);
    const std::string ebnf = c.at("ebnf").get<std::string>();
    const std::string id   = c.at("ids").at(0).get<std::string>();
    const llama_token eos  = llama_vocab_eos(vocab);
    const int n_vocab      = llama_vocab_n_tokens(vocab);

    // derivations in the grammar's language, tokenized against the real vocab
    const std::vector<std::string> derivations = {"null", "[\"" + id + "\"]"};
    for (const std::string & text : derivations) {
        const std::string name = "constraint derivation " + clip(text, 24);
        std::vector<llama_token> ids = tokenize(vocab, text);
        check_str(t, name + " roundtrip", common_detokenize(vocab, ids, true), text);

        // steer: step k boosts ids[k]; after the derivation the grammar is
        // terminal, so the eos step stops the loop (eos in stop_token_ids).
        std::vector<llama_token> stream = ids;
        stream.push_back(eos);
        std::vector<std::vector<float>> rows;
        for (size_t k = 0; k < stream.size(); ++k) {
            std::vector<float> row(static_cast<size_t>(n_vocab), 0.0f);
            row[static_cast<size_t>(stream[k])] = 100.0f; // unique max
            rows.push_back(std::move(row));
        }

        sampler_fixture fx(vocab, ebnf);
        if (!fx.ok()) {
            ++t.failures;
            t.out << t.indent() << "GRAMMAR COMPILE FAILED : " << name << "\n";
            continue;
        }

        gd::decode_accounting acc;
        try {
            acc = gd::run_constrained_decode(row_hooks(rows,
                    [&](float * buf, int n) { fx.mask(buf, n); },
                    [&](llama_token tok) { fx.accept(tok); }),
                    n_vocab, static_cast<int>(stream.size()) + 2, {eos}, {}, true);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED THROW : " << name << ": " << e.what() << "\n";
            continue;
        }

        check_int(t, name + " completion", acc.completion_tokens, static_cast<int>(stream.size()));
        check_bool(t, name + " finished_by_stop", acc.finished_by_stop, true);
        check_tok(t, name + " matched eos", acc.matched_stop_token, eos);
        const bool size_ok =
            static_cast<int>(acc.output_ids.size()) == static_cast<int>(stream.size());
        check_int(t, name + " output size", static_cast<int>(acc.output_ids.size()),
                  static_cast<int>(stream.size()));
        for (size_t i = 0; i < stream.size() && i < acc.output_ids.size(); ++i) {
            check_tok(t, name + " token[" + std::to_string(i) + "]", acc.output_ids[i], stream[i]);
            // every emitted token survived the grammar (finite logprob)
            ++t.assertions;
            if (i < acc.output_token_logprobs.size() &&
                !std::isfinite(acc.output_token_logprobs[i].first)) {
                ++t.failures;
                t.out << t.indent() << "CONSTRAINT VIOLATION (non-finite logprob) : " << name
                      << " step " << i << "\n";
            }
        }
        // text = output minus the stop token (:416), special tokens rendered
        if (size_ok && !acc.output_ids.empty()) {
            std::vector<llama_token> text_ids(acc.output_ids.begin(), acc.output_ids.end() - 1);
            check_str(t, name + " text", common_detokenize(vocab, text_ids, true), text);
        }
    }

    // negative control: logits that favor a grammar-violating token. Without
    // the mask the violating token wins; with the mask the allowed steered
    // token wins (the grammar is what constrains, not the logits).
    {
        const std::string name = "constraint negative-control";
        const std::vector<llama_token> null_ids = tokenize(vocab, "null");
        const std::vector<llama_token> vio_ids  = tokenize(vocab, "x");
        if (null_ids.empty() || vio_ids.empty() || null_ids[0] == vio_ids[0]) {
            ++t.failures;
            t.out << t.indent() << "NEGATIVE CONTROL SETUP FAILED\n";
            return;
        }
        std::vector<float> row(static_cast<size_t>(n_vocab), 0.0f);
        row[static_cast<size_t>(vio_ids[0])]  = 200.0f;
        row[static_cast<size_t>(null_ids[0])] = 100.0f;
        std::vector<std::vector<float>> rows = {row};

        const std::vector<llama_token> no_stop;
        gd::decode_accounting unconstrained;
        try {
            unconstrained = gd::run_constrained_decode(row_hooks(rows, nullptr, nullptr),
                                                       n_vocab, 1, no_stop, {}, true);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED THROW : " << name
                  << " (unconstrained) : " << e.what() << "\n";
            return;
        }
        check_int(t, name + " unconstrained size", static_cast<int>(unconstrained.output_ids.size()), 1);
        if (!unconstrained.output_ids.empty()) {
            check_tok(t, name + " unconstrained picks violation",
                      unconstrained.output_ids[0], vio_ids[0]);
        }

        sampler_fixture fx(vocab, ebnf);
        if (!fx.ok()) {
            ++t.failures;
            t.out << t.indent() << "GRAMMAR COMPILE FAILED : " << name << "\n";
            return;
        }
        gd::decode_accounting constrained;
        try {
            constrained = gd::run_constrained_decode(row_hooks(rows,
                    [&](float * buf, int n) { fx.mask(buf, n); },
                    [&](llama_token tok) { fx.accept(tok); }),
                    n_vocab, 1, no_stop, {}, true);
        } catch (const std::exception & e) {
            ++t.failures;
            t.out << t.indent() << "UNEXPECTED THROW : " << name
                  << " (constrained) : " << e.what() << "\n";
            return;
        }
        check_int(t, name + " constrained size", static_cast<int>(constrained.output_ids.size()), 1);
        if (!constrained.output_ids.empty()) {
            check_tok(t, name + " constrained rejects violation",
                      constrained.output_ids[0], null_ids[0]);
            ++t.assertions;
            if (!std::isfinite(constrained.output_token_logprobs[0].first)) {
                ++t.failures;
                t.out << t.indent() << "CONSTRAINT VIOLATION (non-finite logprob) : "
                      << name << "\n";
            }
        }
    }
}

void test_json_schema_compile(testing & t, const json & goldens, const llama_vocab * vocab) {
    const json & cases = goldens.at("sections").at("grammar_json_schema");
    for (size_t k = 0; k < cases.size(); ++k) {
        const json & c = cases.at(k);
        const std::string name = "json_schema_compile[" + std::to_string(k) + "] " +
                                 c.at("name").get<std::string>();
        for (const char * form : {"json_schema_text", "json_schema_object"}) {
            json params = json::object();
            params["json_schema"] = c.at(form);
            std::string gbnf;
            try {
                gbnf = gd::grammar_to_gbnf(params);
            } catch (const std::exception & e) {
                ++t.failures;
                t.out << t.indent() << "CONVERSION FAILED (" << form << ") : " << name << ": "
                      << e.what() << "\n";
                continue;
            }
            ++t.assertions;
            if (gbnf.empty()) {
                ++t.failures;
                t.out << t.indent() << "EMPTY GRAMMAR : " << name << " (" << form << ")\n";
                continue;
            }
            sampler_fixture fx(vocab, gbnf);
            if (!fx.ok()) {
                ++t.failures;
                t.out << t.indent() << "GRAMMAR COMPILE FAILED : " << name
                      << " (" << form << ")\n";
            }
        }
    }
}

void test_detok(testing & t, const llama_vocab * vocab) {
    for (const char * text : {"null", "false", "[\"12345\"]"}) {
        const std::vector<llama_token> ids = tokenize(vocab, text);
        check_str(t, "detok roundtrip " + clip(text, 16),
                  common_detokenize(vocab, ids, true), text);
    }
}

void test_entry_order(testing & t, const json & goldens) {
    // The empty-prompt path (native.py:327-328) returns before the first ctx
    // dereference, and cap validation runs before both - a null ctx is the
    // deliberate probe of that ordering (no decode can happen).
    const json & c = goldens.at("sections").at("grammar_ebnf").at(0);
    json grammar_params = json::object();
    grammar_params["ebnf"] = c.at("ebnf");

    gd::decode_request req;
    req.grammar = grammar_params;
    req.prompt_tokens = {};
    req.max_new_tokens = 8;

    gd::decode_result res;
    try {
        res = gd::generative_decode(nullptr, req);
    } catch (const std::exception & e) {
        ++t.failures;
        t.out << t.indent() << "EMPTY PROMPT THREW : " << e.what() << "\n";
        return;
    }
    check_int(t, "empty prompt completion", res.completion_tokens, 0);
    check_int(t, "empty prompt output size", static_cast<int>(res.output_ids.size()), 0);
    check_bool(t, "empty prompt not stopped", res.finished_by_stop, false);
    check_str(t, "empty prompt text", res.text, "");

    // cap validation precedes the empty-prompt short-circuit
    req.max_new_tokens = 7;
    ++t.assertions;
    try {
        gd::generative_decode(nullptr, req);
        ++t.failures;
        t.out << t.indent() << "BAD CAP DID NOT THROW\n";
    } catch (const std::exception & e) {
        ++t.assertions;
        if (std::string(e.what()).find("max_new_tokens") == std::string::npos) {
            ++t.failures;
            t.out << t.indent() << "BAD CAP WRONG MESSAGE: " << e.what() << "\n";
        }
    }

    // batch shape: N empty-prompt requests -> N empty results, order preserved
    gd::decode_request req_a = req;
    req_a.max_new_tokens = 2048;
    gd::decode_request req_b = req;
    req_b.max_new_tokens = 256;
    try {
        const std::vector<gd::decode_result> batch =
            gd::generative_decode_batch(nullptr, {req_a, req_b});
        check_int(t, "batch size", static_cast<int>(batch.size()), 2);
        if (batch.size() == 2) {
            check_int(t, "batch[0] completion", batch[0].completion_tokens, 0);
            check_int(t, "batch[1] completion", batch[1].completion_tokens, 0);
        }
    } catch (const std::exception & e) {
        ++t.failures;
        t.out << t.indent() << "BATCH THREW : " << e.what() << "\n";
    }
}

void test_first_lookup(testing & t, const json & goldens) {
    const json & cases = goldens.at("sections").at("step_oracle");
    for (const json & c : cases) {
        if (c.at("name").get<std::string>() != "basic-masked-argmax") {
            continue;
        }
        const json & first = c.at("expected_first");
        std::vector<std::pair<double, llama_token>> table;
        for (const json & entry : first) {
            table.emplace_back(dec_special(entry.at(0)), entry.at(1).get<llama_token>());
        }
        // score_ids were [0, 3]
        const auto hit0 = gd::first_logprob_by_id(table, 0);
        const auto hit3 = gd::first_logprob_by_id(table, 3);
        const auto miss = gd::first_logprob_by_id(table, 1);
        ++t.assertions;
        if (!hit0.has_value() || !sp_eq(*hit0, dec_special(first.at(0).at(0)))) {
            ++t.failures;
            t.out << t.indent() << "FIRST LOOKUP id 0 failed\n";
        }
        ++t.assertions;
        if (!hit3.has_value() || !sp_eq(*hit3, dec_special(first.at(1).at(0)))) {
            ++t.failures;
            t.out << t.indent() << "FIRST LOOKUP id 3 failed\n";
        }
        check_bool(t, "first lookup miss", miss.has_value(), false);
        return;
    }
    ++t.failures;
    t.out << t.indent() << "basic-masked-argmax case missing from goldens\n";
}

// xgrammar parity tightening: EOG tokens outside the stop set are masked;
// expectations derive from the fixture vocab at runtime (vocab-invariant
// logic, like the constraints section's tokenization - no goldens needed).
void test_eog_tightening(testing & t, const llama_vocab * vocab) {
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const llama_token eos = llama_vocab_eos(vocab);

    int n_eog = 0;
    int n_normal = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (llama_vocab_is_eog(vocab, static_cast<llama_token>(i))) {
            ++n_eog;
        } else {
            ++n_normal;
        }
    }
    ++t.assertions;
    if (n_eog == 0 || n_normal == 0) {
        ++t.failures;
        t.out << t.indent() << "EOG TIGHTEN: fixture vocab lacks an EOG/normal split\n";
        return;
    }

    // stop set {eos}: eos keeps its logits, every other EOG is masked,
    // non-EOG entries are untouched
    std::vector<float> buf(static_cast<size_t>(n_vocab), 1.0f);
    gd::mask_eog_outside_stops(buf.data(), n_vocab, vocab, { eos });
    int bad_eos = 0;
    int bad_eog = 0;
    int bad_normal = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float v = buf[static_cast<size_t>(i)];
        if (i == eos) {
            if (v != 1.0f) { ++bad_eos; }
        } else if (llama_vocab_is_eog(vocab, static_cast<llama_token>(i))) {
            if (v != -INFINITY) { ++bad_eog; }
        } else if (v != 1.0f) {
            ++bad_normal;
        }
    }
    check_num(t, "eog tightening: eos kept", bad_eos, 0);
    check_num(t, "eog tightening: non-stop eog masked", bad_eog, 0);
    check_num(t, "eog tightening: non-eog untouched", bad_normal, 0);

    // direct empty stop set: every EOG masked (including eos) - unreachable
    // behind the entry, which always resolves at least the vocab eos
    std::vector<float> buf2(static_cast<size_t>(n_vocab), 1.0f);
    gd::mask_eog_outside_stops(buf2.data(), n_vocab, vocab, {});
    ++t.assertions;
    if (buf2[static_cast<size_t>(eos)] != -INFINITY) {
        ++t.failures;
        t.out << t.indent() << "EOG TIGHTEN: empty stop set must mask eos\n";
    }
}

}  // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc < 3) {
        std::cerr << "usage: test-generative-decode <goldens.json> <vocab.gguf> [filter-regex]\n"
                  << "goldens: tests/heuristics/generative-decode.json "
                     "(regenerate: tests/heuristics/gen_generative_decode.py)\n"
                  << "vocab:   models/ggml-vocab-clairic.gguf (clairic architecture)\n";
        return 2;
    }
    if (argc > 3) {
        t.set_filter(argv[3]);
    }

    const json goldens = json::parse(read_file(argv[1]));

    llama_backend_init();

    // vocab-only model load (test-tokenizer-0 precedent): the grammar sampler,
    // tokenization and detokenization need the real vocab, not a model.
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[2], mparams);
    if (model == nullptr) {
        std::cerr << "test-generative-decode: failed to load vocab '" << argv[2] << "'\n";
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    t.test("grammar_dispatch",    [&](testing &) { test_grammar_dispatch(t, goldens, vocab); });
    t.test("caps",                [&](testing &) { test_caps(t, goldens); });
    t.test("step_oracle",         [&](testing &) { test_step_oracle(t, goldens); });
    t.test("accounting",          [&](testing &) { test_accounting(t, goldens); });
    t.test("constraints",         [&](testing &) { test_constraints(t, goldens, vocab); });
    t.test("json_schema_compile", [&](testing &) { test_json_schema_compile(t, goldens, vocab); });
    t.test("detok",               [&](testing &) { test_detok(t, vocab); });
    t.test("entry_order",         [&](testing &) { test_entry_order(t, goldens); });
    t.test("first_lookup",        [&](testing &) { test_first_lookup(t, goldens); });
    t.test("eog_tightening",     [&](testing &) { test_eog_tightening(t, vocab); });

    llama_model_free(model);

    return t.summary();
}