#pragma once

// layout of the typed-extraction head readouts (clairic), shared by every backend that
// implements GGML_OP_EXTRACT_ROW_DECODE and GGML_OP_EXTRACT_SPAN_SCORES.
//
// the raw row is the fused logit row of the head (LLAMA_EXTRACT_ROW_* in src/llama-ext.h);
// the processed row is what the PR's CPU-only server readout computed from it: every
// log_softmax, logsumexp, temperature and group blend, done once per query by the backend.
// the server keeps only the selection, the assembly and the spec-dependent parts.
//
// the llama-side mirror of both layouts is asserted against these constants in
// src/llama-ext.h; when changing a layout, change it here first.

#include "ggml.h"

//
// raw row layout (input of GGML_OP_EXTRACT_ROW_DECODE), mirrors LLAMA_EXTRACT_ROW_*
//

#define GGML_EXTRACT_RAW_NULL            0     // 1: the field has no value
#define GGML_EXTRACT_RAW_EXPONENT        1     // 29: zero, then the powers of ten from -12 to 15
#define GGML_EXTRACT_RAW_BINS            30    // 256: bins of the range of an estimate
#define GGML_EXTRACT_RAW_BIN_OFFSET      286   // 256: position inside each bin
#define GGML_EXTRACT_RAW_OVERFLOW        542   // 2: below and above the range
#define GGML_EXTRACT_RAW_ESTIMATE_GATE   544   // 1: weight of the digits against the bins
#define GGML_EXTRACT_RAW_ESTIMATE_SPREAD 545   // 5: log temperature of the exponent and of the first 4 digits
#define GGML_EXTRACT_RAW_DIGITS          550   // 24 slots of 10: 12 of the number, 4 of the year, 2 each of the day, hour, minute, second
#define GGML_EXTRACT_RAW_MONTHS          790   // 12
#define GGML_EXTRACT_RAW_SIGNS           802   // 2: positive, negative
#define GGML_EXTRACT_RAW_GROUPS          804   // 10 groups of 1000: learned scores of the 3-digit groups
// the span pointer of a number query, computed by GGML_OP_EXTRACT_SPAN_SCORES
#define GGML_EXTRACT_RAW_COPY_GATE       10804 // 1: the logit of the copy gate, no sigmoid yet
#define GGML_EXTRACT_RAW_COPY_BEST       10805 // 1: argmax span index, i * GGML_EXTRACT_SPAN_WIDTH + length
#define GGML_EXTRACT_RAW_COPY_PROB       10806 // 1: its softmax probability
#define GGML_EXTRACT_RAW_SIZE            10807

//
// sizes and constants of the decode
//

#define GGML_EXTRACT_N_DIGIT         12    // digits of a number
#define GGML_EXTRACT_N_EXPONENT      29    // classes of the exponent
#define GGML_EXTRACT_N_CLASS         28    // the nonzero exponent classes
#define GGML_EXTRACT_N_SIGN          2
#define GGML_EXTRACT_N_MONTH         12
#define GGML_EXTRACT_N_SLOT          24    // digit slots: 12 number, 4 year, 2 each of day, hour, minute, second
#define GGML_EXTRACT_N_YEAR          400   // years composed of 4 digit slots
#define GGML_EXTRACT_YEAR_LOW        1800
#define GGML_EXTRACT_N_GROUP         10    // 3-digit groups of the number
#define GGML_EXTRACT_N_GROUP_CLASS   1000
#define GGML_EXTRACT_GROUP_LOW       (-4)  // the first group holds the digits of 10^-12 to 10^-10
#define GGML_EXTRACT_N_BIN           256
#define GGML_EXTRACT_N_EDGE_DIGIT    4     // digits an estimate reads lexically
#define GGML_EXTRACT_MIN_EXPONENT    (-12)
#define GGML_EXTRACT_MAX_EXPONENT    15
#define GGML_EXTRACT_SPAN_WIDTH      64    // lengths of a span pointer, GGML_OP_EXTRACT_SPAN_SCORES
#define GGML_EXTRACT_POINTER_SCALE   0.0625f // 1 / sqrt(256), the scale of the pointer dot products
#define GGML_EXTRACT_MASKED          (-1e9f) // an impossible digit

//
// processed row layout (output of GGML_OP_EXTRACT_ROW_DECODE)
//

#define GGML_EXTRACT_PROC_NULL            0     // 1: raw pass-through
#define GGML_EXTRACT_PROC_DIGITS          1     // 240: log_softmax of every slot, the digit 0 of slot 0 masked after it
#define GGML_EXTRACT_PROC_EXPONENT        241   // 29: log_softmax
#define GGML_EXTRACT_PROC_SIGNS           270   // 2: log_softmax
#define GGML_EXTRACT_PROC_MONTHS          272   // 12: log_softmax
#define GGML_EXTRACT_PROC_YEAR            284   // 401: the composed years of 1800..2199 and the outside, log_softmax of all
#define GGML_EXTRACT_PROC_DAY             685   // 31: the composed days 1..31, log_softmax
#define GGML_EXTRACT_PROC_HOUR            716   // 24: log_softmax
#define GGML_EXTRACT_PROC_MINUTE          740   // 60: log_softmax
#define GGML_EXTRACT_PROC_SECOND          800   // 60: log_softmax
#define GGML_EXTRACT_PROC_GROUP_BEST      860   // 10: the argmax class of every group blend
#define GGML_EXTRACT_PROC_GROUP_LOGP      870   // 10: its log_softmax value
#define GGML_EXTRACT_PROC_GROUP_UP        880   // 30: logsumexp of the classes rounding up, per group and place
#define GGML_EXTRACT_PROC_GROUP_DOWN      910   // 30: logsumexp of the classes rounding down
#define GGML_EXTRACT_PROC_EST_NONZERO     940   // 28: probability of every nonzero exponent class, normalized
#define GGML_EXTRACT_PROC_EST_BELOW       968   // 28: the cumulative probability below every class
#define GGML_EXTRACT_PROC_EST_DPROB       996   // 40: tempered digit probabilities of the first 4 slots
#define GGML_EXTRACT_PROC_EST_BDIGIT      1036  // 40: the cumulative probability below every digit
#define GGML_EXTRACT_PROC_EST_ZERO        1076  // 1: probability of the zero exponent class
#define GGML_EXTRACT_PROC_EST_SIGN        1077  // 2: exp of the sign log_softmax
#define GGML_EXTRACT_PROC_BINS            1079  // 256: log_softmax
#define GGML_EXTRACT_PROC_BIN_OFFSET      1335  // 256: raw pass-through
#define GGML_EXTRACT_PROC_OVERFLOW        1591  // 2: raw pass-through
#define GGML_EXTRACT_PROC_EST_GATE        1593  // 1: raw pass-through
#define GGML_EXTRACT_PROC_COPY_GATE       1594  // 1: raw pass-through, the logit of the copy gate
#define GGML_EXTRACT_PROC_COPY_BEST       1595  // 1: pass-through of the span pointer
#define GGML_EXTRACT_PROC_COPY_PROB       1596  // 1: pass-through of the span pointer
#define GGML_EXTRACT_PROC_SIZE            1597

static_assert(GGML_EXTRACT_PROC_SIZE == GGML_EXTRACT_ROW_DECODE_NROWS,
        "GGML_EXTRACT_PROC_SIZE != GGML_EXTRACT_ROW_DECODE_NROWS");