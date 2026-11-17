"""Independent, read-only oracles for actual Scheme3 compiler artifacts.

Only the unordered outer cache map is sorted. Cache storage mode, all accepted,
rejected and uncertain indices, every parser-state field and packed mask word
remain observable. Grammar byte ranges are checked as ordered set images, not
as equal JSON bytes. Nothing produced here is passed into the candidate build.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


def json_value(value):
    if hasattr(value, "serialize_json"):
        value = value.serialize_json()
    return json.loads(value) if isinstance(value, str) else copy.deepcopy(value)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def first_difference(left, right, path="$"):
    if type(left) is not type(right):
        return {"path": path, "native": repr(left)[:240], "candidate": repr(right)[:240]}
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return {"path": path, "native_keys": sorted(left), "candidate_keys": sorted(right)}
        for key in sorted(left):
            if left[key] != right[key]:
                return first_difference(left[key], right[key], path + "." + key)
    elif isinstance(left, list):
        if len(left) != len(right):
            return {"path": path, "native_length": len(left), "candidate_length": len(right)}
        for index, (a, b) in enumerate(zip(left, right)):
            if a != b:
                return first_difference(a, b, path + f"[{index}]")
    elif left != right:
        return {"path": path, "native": repr(left)[:240], "candidate": repr(right)[:240]}
    return None


def comparison(left, right):
    return {"equal": left == right, "native_sha256": digest(left), "candidate_sha256": digest(right),
            "first_difference": first_difference(left, right)}


def cache_rows(value):
    rows = value["adaptive_token_mask_cache"]
    if isinstance(rows, dict):
        rows = list(rows.items())
    return sorted(rows, key=lambda row: canonical(row[0]))


def range_image(lower, upper, table):
    """Independent set-image implementation; never import the translator."""
    values = sorted(table[byte] for byte in range(lower, upper + 1))
    groups = []
    for byte in values:
        if groups and byte == groups[-1][1] + 1:
            groups[-1][1] = byte
        else:
            groups.append([byte, byte])
    return groups


def expected_graph(original, table):
    result = copy.deepcopy(original)
    source = original["edges"]
    output, offsets = [], [0]
    for start, end in zip(source["indptr_"], source["indptr_"][1:]):
        for lower, upper, target in source["data_"][start:end]:
            if lower < 0:
                # Token ID/rule/repeat/EOS control labels are not byte labels.
                output.append([lower, upper, target])
            else:
                assert 0 <= lower <= upper <= 255, "non-byte positive edge"
                output.extend([a, b, target] for a, b in range_image(lower, upper, table))
        offsets.append(len(output))
    result["edges"] = {"data_": output, "indptr_": offsets}
    result["edge_num"] = len(output)
    return result


def graph_in_original_coordinates(graph, inverse=None):
    """Diagnostic normal form: each original byte has its ordered target list.

    This makes inverse relabeling visible without pretending that a permuted
    interval can always be restored by mapping only its two endpoints. The
    stricter ordered edge-group comparison is still required separately.
    """
    result = {"states": [], "edge_aux_data": copy.deepcopy(graph["edge_aux_data"])}
    data, offsets = graph["edges"]["data_"], graph["edges"]["indptr_"]
    for start, end in zip(offsets, offsets[1:]):
        labels = [[] for _ in range(256)]
        control = []
        for lower, upper, target in data[start:end]:
            if lower < 0:
                control.append([lower, upper, target])
            else:
                for byte in range(lower, upper + 1):
                    labels[inverse[byte] if inverse is not None else byte].append(target)
        result["states"].append({"byte_targets": {str(byte): targets for byte, targets in enumerate(labels) if targets},
                                 "ordered_control_edges": control})
    return result


def reachable_edge_count(graph, start):
    pending, seen = [start], set()
    data, offsets = graph["edges"]["data_"], graph["edges"]["indptr_"]
    count = 0
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        rows = data[offsets[node]:offsets[node + 1]]
        count += len(rows)
        pending.extend(row[2] for row in rows)
    return count


def grammar_conjugacy(native, candidate, permutation):
    """Normalize documented names/AST slots, check every other graph field.

    Expected physical range splitting changes edge counts. Body/lookahead slot
    IDs, rule budgets, capture/lazy/temperature, suffix counts, epsilon/control
    edges and auxiliary payloads remain exact; unknown fields are not ignored.
    """
    table = permutation.table
    expected = copy.deepcopy(native)
    expected.pop("__VERSION__", None)
    actual = copy.deepcopy(candidate)
    actual.pop("__VERSION__", None)
    for index, rule in enumerate(expected["rules"]):
        rule[0] = f"r{index}"
    slots = len(expected["grammar_expr_indptr"])
    expected["grammar_expr_indptr"] = list(range(0, 2 * slots, 2))
    expected["grammar_expr_data"] = [5, 0] * slots
    if expected["complete_fsm"] is not None:
        expected["complete_fsm"] = expected_graph(expected["complete_fsm"], table)
    for entry in expected["per_rule_fsms"]:
        entry[0][0] = expected_graph(entry[0][0], table)
        entry[0][4] = entry[0][0]["edge_num"]
        entry[1] = reachable_edge_count(entry[0][0], entry[0][1])
    result = comparison(expected, actual)
    result.update(native_rules=len(native["rules"]), candidate_rules=len(candidate["rules"]),
                  normalization=["rule names rN", "source AST replaced by empty slots", "byte range set images and physical edge counts"])
    inverse = {mixed: original for original, mixed in enumerate(table)}
    original_graphs = [entry[0][0] for entry in native["per_rule_fsms"]]
    mixed_graphs = [entry[0][0] for entry in candidate["per_rule_fsms"]]
    if native["complete_fsm"] is not None and candidate["complete_fsm"] is not None:
        original_graphs.append(native["complete_fsm"])
        mixed_graphs.append(candidate["complete_fsm"])
    result["inverse_byte_graphs"] = comparison(
        [graph_in_original_coordinates(graph) for graph in original_graphs],
        [graph_in_original_coordinates(graph, inverse) for graph in mixed_graphs])
    return result


def tokenizer_comparison(native, candidate, permutation):
    restored = copy.deepcopy(candidate)
    restore = lambda text: permutation.restore(text.encode("latin-1")).decode("latin-1")
    restored["decoded_vocab"] = [restore(text) for text in restored["decoded_vocab"]]
    restored["sorted_decoded_vocab"] = [[token_id, restore(text)] for token_id, text in restored["sorted_decoded_vocab"]]
    return comparison(native, restored)


def plan_comparison(native, candidate, permutation):
    restored = copy.deepcopy(candidate)
    inverse = {mixed: original for original, mixed in enumerate(permutation.table)}
    restored["ascii_bytes"] = [inverse[value] for value in restored["ascii_bytes"]]
    for observer in restored["observers"]:
        for node in observer["nodes"]:
            for edge in node["edges"]:
                edge[0] = inverse[edge[0]]
    original = copy.deepcopy(native)
    # The field is optional only in the native/default representation. Expand
    # that semantic default explicitly and inverse-map every candidate label.
    # Keeping the ordered 192 values catches a wrong transport; dropping the
    # new field would conceal precisely the character-budget defect being fixed.
    if "utf8_start_bytes" in original or "utf8_start_bytes" in restored:
        original.setdefault("utf8_start_bytes", native_utf8_start_bytes())
        restored["utf8_start_bytes"] = [
            inverse[byte] for byte in restored.get("utf8_start_bytes", native_utf8_start_bytes())
        ]
    return comparison(original, restored)


def native_utf8_start_bytes():
    """Native starts-codepoint predicate; partial bytes are not decoded."""
    return [byte for byte in range(256) if byte < 128 or byte >= 192]


def metadata_comparison(native, candidate, permutation):
    original = {key: copy.deepcopy(value) for key, value in native.items()
                if key not in ("grammar", "adaptive_token_mask_cache")}
    restored = {key: copy.deepcopy(value) for key, value in candidate.items()
                if key not in ("grammar", "adaptive_token_mask_cache")}
    predicate = None
    if "utf8_start_bytes" in original or "utf8_start_bytes" in restored:
        inverse = {mixed: plain for plain, mixed in enumerate(permutation.table)}
        original.setdefault("utf8_start_bytes", native_utf8_start_bytes())
        observed = restored.get("utf8_start_bytes", native_utf8_start_bytes())
        restored["utf8_start_bytes"] = [inverse[byte] for byte in observed]
        predicate = comparison(original["utf8_start_bytes"], restored["utf8_start_bytes"])
        predicate["byte_classifications_checked"] = 256
        predicate["classification_equal"] = all(
            (byte in original["utf8_start_bytes"]) == (permutation.table[byte] in observed)
            for byte in range(256)
        )
    result = comparison(original, restored)
    if predicate is not None:
        result["utf8_start_predicate"] = predicate
        result["normalization"] = "Expand absent native default; inverse-map all candidate predicate labels."
    return result


def compiled_comparison(native, candidate, permutation, *, original_plan=None, mixed_plan=None, archive=None):
    left, right = json_value(native), json_value(candidate)
    a, b = cache_rows(left), cache_rows(right)
    # Keep every non-grammar/cache field. Only the transported character
    # predicate has a new explicit, mathematically defined normal form.
    result = {"cache": comparison(a, b), "metadata": metadata_comparison(left, right, permutation),
              "grammar": grammar_conjugacy(left["grammar"], right["grammar"], permutation)}
    result["cache"].update(native_entries=len(a), candidate_entries=len(b))
    if hasattr(native, "tokenizer_info") and hasattr(candidate, "tokenizer_info"):
        result["tokenizer"] = tokenizer_comparison(json_value(native.tokenizer_info), json_value(candidate.tokenizer_info), permutation)
    if original_plan is not None and mixed_plan is not None:
        result["plan"] = plan_comparison(original_plan, mixed_plan, permutation)
    result["all_equal"] = all(value["equal"] for value in result.values())
    if archive is not None:
        archive = Path(archive)
        archive.mkdir(parents=True, exist_ok=True)
        for name, value in (("compiled.native.json", left), ("compiled.mixed.json", right),
                            ("cache.native.normalized.json", a), ("cache.mixed.normalized.json", b),
                            ("compiled-comparison.json", result)):
            (archive / name).write_text(canonical(value) + "\n")
    return result


def replay_full_masks(native, candidate, token_ids, *, stop_ids, append_eos=True, permutation=None,
                      max_rollback_tokens=2, check_rollback=True):
    """Observe both real matchers on identical histories without hiding defects.

    Acceptance and mask permission are separate: a native mask/accept conflict
    is retained even when candidate equals native. Compare a post-witness mask
    and EOS only when the common history is accepted. A finite trace is evidence,
    never a proof for all strings of an unbounded grammar.
    """
    import torch
    import xgrammar as xgr
    width = native.tokenizer_info.vocab_size
    assert width == candidate.tokenizer_info.vocab_size
    kwargs = dict(override_stop_tokens=list(stop_ids), max_rollback_tokens=max_rollback_tokens)
    left, right = xgr.GrammarMatcher(native, **kwargs), xgr.GrammarMatcher(candidate, **kwargs)
    a, b = xgr.allocate_token_bitmask(1, width), xgr.allocate_token_bitmask(1, width)
    result = {"mask_width": width, "mask_words": (width + 31) // 32, "steps": [],
              "full_mask_comparisons": 0, "first_divergence": None, "native_mask_accept_conflicts": []}

    def diverge(details):
        if result["first_divergence"] is None:
            result["first_divergence"] = details

    def mask(position):
        na, nb = left.fill_next_token_bitmask(a), right.fill_next_token_bitmask(b)
        if not na:
            a.fill_(-1)
        if not nb:
            b.fill_(-1)
        equal = na == nb and torch.equal(a, b)
        result["full_mask_comparisons"] += 1
        record = {"position": position, "native_need_apply": na, "candidate_need_apply": nb,
                  "equal": equal, "native_sha256": hashlib.sha256(a.numpy().tobytes()).hexdigest(),
                  "candidate_sha256": hashlib.sha256(b.numpy().tobytes()).hexdigest()}
        if hasattr(left, "temperature"):
            record["native_rule_temperature"] = left.temperature
            record["candidate_rule_temperature"] = right.temperature
            if left.temperature != right.temperature:
                diverge({"kind": "rule_temperature", "position": position,
                         "native": left.temperature, "candidate": right.temperature})
        if not equal:
            changed = torch.nonzero(a != b).tolist()
            ids = []
            for _, word in changed[:12]:
                bits = (int(a[0, word]) ^ int(b[0, word])) & 0xffffffff
                ids.extend(word * 32 + bit for bit in range(32) if bits & (1 << bit))
            record.update(changed_words=len(changed), example_differing_ids=ids[:20])
            diverge({"kind": "full_mask", **record})
        return record

    history = []
    for position, token in enumerate(token_ids):
        if left.is_terminated() or right.is_terminated():
            diverge({"kind": "premature_termination", "position": position,
                     "native": left.is_terminated(), "candidate": right.is_terminated()})
            break
        step = mask(position)
        assert 0 <= token < width
        pa, pb = [bool(int(m[0, token // 32]) & (1 << (token % 32))) for m in (a, b)]
        aa, ab = left.accept_token(token), right.accept_token(token)
        sa, sb = [left.is_completed(), left.is_terminated()], [right.is_completed(), right.is_terminated()]
        step.update(token_id=token, native_allowed=pa, candidate_allowed=pb, native_accepted=aa,
                    candidate_accepted=ab, native_state=sa, candidate_state=sb)
        result["steps"].append(step)
        if pa != aa:
            result["native_mask_accept_conflicts"].append({"position": position, "token_id": token, "allowed": pa, "accepted": aa})
        if (pa, aa, sa) != (pb, ab, sb):
            diverge({"kind": "accept_or_state", **step})
        if not aa or not ab:
            break
        history.append(token)
    result["witness_tokens_consumed"] = len(history)
    result["witness_all_accepted"] = len(history) == len(token_ids)
    result["native_completed_before_eos"] = left.is_completed()
    result["candidate_completed_before_eos"] = right.is_completed()
    if result["witness_all_accepted"] and not left.is_terminated() and not right.is_terminated():
        result["next_mask"] = mask(len(history))
        if append_eos and left.is_completed() and stop_ids:
            eos = list(stop_ids)[-1]
            pa, pb = [bool(int(m[0, eos // 32]) & (1 << (eos % 32))) for m in (a, b)]
            aa, ab = left.accept_token(eos), right.accept_token(eos)
            result["eos"] = {"id": eos, "native_allowed": pa, "candidate_allowed": pb, "native_accepted": aa, "candidate_accepted": ab}
            if pa != aa:
                result["native_mask_accept_conflicts"].append({"position": len(history), "token_id": eos, "allowed": pa, "accepted": aa})
            if (pa, aa) != (pb, ab):
                diverge({"kind": "EOS", **result["eos"]})
            if aa and ab:
                history.append(eos)
    if check_rollback and history and result["witness_all_accepted"]:
        count = min(max_rollback_tokens, len(history))
        left.rollback(count)
        right.rollback(count)
        rollback = []
        for index, token in enumerate(history[-count:]):
            step = mask(len(history) - count + index)
            aa, ab = left.accept_token(token), right.accept_token(token)
            step.update(token_id=token, native_accepted=aa, candidate_accepted=ab)
            if aa != ab:
                diverge({"kind": "rollback_reaccept", **step})
            rollback.append(step)
            if not aa or not ab:
                break
        result["rollback"] = rollback
    result.update(native_completed=left.is_completed(), candidate_completed=right.is_completed(),
                  native_terminated=left.is_terminated(), candidate_terminated=right.is_terminated())
    if (left.is_completed(), left.is_terminated()) != (right.is_completed(), right.is_terminated()):
        diverge({"kind": "final_state"})
    # Additional native metadata outputs are observations, not HTTP integration claims.
    if hasattr(left, "get_captures"):
        ca, cb = left.get_captures(), right.get_captures()
        normalize = lambda values, restore: [(name, (permutation.restore(value) if restore and permutation else value).hex()) for name, value in values]
        result["captures"] = comparison(normalize(ca, False), normalize(cb, True))
        if not result["captures"]["equal"]:
            diverge({"kind": "captures", **result["captures"]})
    result["equivalent_on_trace"] = result["first_divergence"] is None
    return result
