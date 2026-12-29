#pragma once

// D7 ph1 port of clairic_runtime/row_omission.py - prepare()/merge(), the
// recovery pass that re-runs unresolved image-row children against a
// completed row inventory. The Python reference is the golden oracle:
// tests/heuristics/gen_row_omission.py records its outputs into
// tests/heuristics/row-omission.json; tests/test-row-omission.cpp replays
// the battery against this port.
//
// Verbatim semantics (reference row_omission.py:11-190):
// - prepare: recovery-flag gate, task-name uniqueness, then one pass over
//   the extraction-contract field annotations. A parent qualifies when its
//   annotation is exactly {"image_row_fields"}, the queries are a
//   non-empty duplicate-free list present in predictions, the field spec
//   is an inventory without knowledge, the inventory prediction is
//   valid+complete over a non-empty label-only row list within
//   min(max_items, 32-default, len(queries)), every row label is a
//   non-whitespace string, and every query is a known prediction. The
//   parent's items.properties text keys (type == "text", no knowledge)
//   feed image_rows._select; the parent proceeds only when conflicts are
//   non-empty and every selected (non-conflict) proposal is
//   valid+complete. Each conflicting row's child must pass the annotation
//   {"parent", "index": row+1} match, the object/_image_row_proposal/
//   no-knowledge spec gate, a valid+complete prediction whose value is a
//   non-empty all-null dict, a non-null-media task entry, and a native
//   one-key constraint whose parsed schema deep-equals ar.schema(child_spec)
//   and whose properties cover every text key. Any failure drops the whole
//   parent (for/else); surviving parents contribute their per-child
//   {"json_schema": json.dumps({"anyOf": branches})} constraint (one
//   deepcopy branch per text key with that key's type forced to "string"),
//   their task entries and their recorded context. repair = {**record,
//   _ar_tasks/_ar_constraints replaced, _ar_prefix null, the two group
//   lists emptied, both recovery flags true}.
// - merge: per context, stamp every retry child unconditionally with the
//   account pair (tokens = original + alternative-or-0, retry_input_tokens
//   = original-or-0 + len(task ids)); a child becomes a candidate when its
//   alternative is valid+complete with a dict value holding at least one
//   non-null cell. Re-select on {**result, **candidates}; accepted when
//   there are no conflicts, `unchanged` holds and every child produced a
//   candidate; on acceptance the candidates replace their entries.
//   Evidence per context in the reference's fixed key order.
//
// The two `is` identity checks reduce to name/column equality. Python
// object identity between predictions[child] and a selected proposal
// (proposals[chosen[i]] = predictions[queries[chosen[i]]]) holds iff the
// query names are equal - queries are duplicate-free (prepare gate) and
// the no-aliasing domain gives one object per prediction key - iff
// chosen[i] == index. The plan therefore carries, per context, the
// chosen assignment the reference discards (contexts_chosen), and:
// - prepare's identity guard reduces to "exists i not in conflicts with
//   chosen[i] == index". It is unreachable in domain: the preceding
//   all-null-value guard makes the child's column match nothing (cost
//   1e9 for every row), so any row assigned that column is itself a
//   conflict and filtered out by `previous is not None`. Probed: 14,424
//   in-domain evaluations, 0 fires (gen_row_omission development).
// - merge's unchanged reduces to "for every recorded selected entry that
//   is not null: not a new conflict, chosen_new[i] == chosen_orig[i], and
//   queries[chosen_orig[i]] not among the context's children". The
//   children clause is unreachable for surviving contexts by the same
//   cost argument; it is kept because the reference evaluates it.
//
// json.dumps byte-compatibility (the constraint strings): separators
// ", " / ": ", ensure_ascii escaping (short escapes for \b \f \n \r \t;
// \u00xx lowercase for every cp < 0x20 or >= 0x7f; BMP as \uxxxx, astral
// as surrogate pairs), ints decimal, floats in Python repr form. The
// float formatter reproduces repr()'s positional/scientific switch
// (scientific iff exp < -4 or exp >= 16, two-digit minimum exponent) over
// shortest round-trip digits; domain is schema-scale values (contract
// constraints), where both rules agree.
//
// str.strip() whitespace: the FULL Python str.isspace() set - enumerated
// by probe (29 codepoints: 0x09-0x0d, 0x1c-0x20, 0x85, 0xa0, 0x1680,
// 0x2000-0x200a, 0x2028-0x2029, 0x202f, 0x205f, 0x3000) in py_space_len;
// no whitespace domain limit remains. Battery pins U+1680/U+3000/
// U+2000/U+202f/U+205f label cases (skip_label_*_only,
// happy/inner separator case).
//
// Crash-equivalents, out of domain - the reference raises where noted,
// the port returns None / drops the parent, and the battery never records
// them. Each is unreachable behind the cited machine-construction site
// (records/annotations/predictions are built by backend code, never by
// request JSON; the single prepare/merge call site is backend.py:1117):
// - record["fields"] / record["_ar_tasks"] present: the record literal
//   carries "fields" (backend.py:196); "_ar_tasks" is assigned before
//   prepare runs (backend.py:782).
// - _ar_tasks a list of (name, ids, media) 3-tuples, names JSON strings,
//   ids tokenizer int lists: tasks.append sites over ar.names(record)
//   keys with tokenizer.encode ids (backend.py:742-762, 782).
// - annotations objects: every extraction annotation is machine-written
//   as a dict - {"parent", "index"} (backend.py:155), {"query_fields"} /
//   {"source_fields", ...} (backend.py:157-165), "image_row_fields" via
//   pop of the machine-built list (image_rows.py:41); stored at
//   backend.py:189. The row_omission.py:25 non-dict AttributeError is
//   therefore unreachable (it fires only on hand-built records).
// - fields/predictions object segments: decoder answer dicts are built
//   by literal (backend.py:295-303); field specs pass
//   contracts.validate_public_fields (backend.py:82).
// - native json_schema a parseable string: grounding.py:335 returns
//   {"json_schema": json.dumps(...)} (grounding.py:401, 408); the
//   fallback branch is json.dumps(ar.schema(...)) (backend.py:790-797).
// - predictions["tokens"] present in merge: the answer literal always
//   carries "tokens" (backend.py:300).
// - Invalid UTF-8 never reaches a record: the HTTP boundary parses the
//   body as strict UTF-8 JSON (api.py:110 PredictRequest, FastAPI/
//   pydantic); the port's decoder substitutes U+FFFD instead of crashing.
//
// merge's record parameter is unused: the reference reads only the plan's
// repair dict there (row_omission.py:139-190); the signature is kept.

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

// Same-type alias redeclaration is legal when server-common.h is also included.
using json = common_json;

// prepare()'s return, expanded: the reference tuple (repair, contexts)
// plus the per-context chosen assignments the reference discards after
// conflict derivation - merge's `unchanged` identity reduction consumes
// them (no-aliasing reduction proven above). contexts_chosen is parallel
// to contexts; neither is part of the recorded golden shape.
struct row_omission_plan {
    json repair;
    json contexts;
    std::vector<std::vector<int>> contexts_chosen;
};

// prepare(): the recovery plan, or empty when no parent qualifies (the
// reference returns None). (reference: row_omission.prepare(),
// row_omission.py:11-130.)
std::optional<row_omission_plan> row_omission_prepare(const json & record,
                                                      const json & predictions);

// merge(): (result predictions, evidence) for one retry round. The plan
// must come from this port's prepare on the same record/predictions.
// (reference: row_omission.merge(), row_omission.py:133-190.)
std::pair<json, json> row_omission_merge(const json & record,
                                         const json & predictions,
                                         const json & alternatives,
                                         const row_omission_plan & plan);
