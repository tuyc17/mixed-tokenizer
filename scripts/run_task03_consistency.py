#!/usr/bin/env python3
"""Reproduce T03 real-XGrammar compatibility checks, without model weights.

quick is an explicit preflight, not the S3 acceptance matrix. full preserves
the reviewed 14,300 x 100 operation traces and 114,400 minimum mask quota.
Every report records actual work and incomplete/failed groups. The script
never substitutes native A results for the independent language oracle C.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import time
import traceback
import unittest
from bisect import bisect_right
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from fixtures import SHA256Stream
from task03_fixtures import (
    CATALOG_SHA256,
    CYCLE_COUNTS,
    MASK_WORDS,
    POSITIVE_IDS,
    PROFILE_IDS,
    VOCAB_SIZE,
    grammar_fixture,
    long_cycle_witness,
    semantic_oracle,
    test_permutation,
)
from test_task03_faults import T03FaultInjectionTests
from test_task03_grammar import (
    CheckCounts,
    T03GrammarTests,
    backend,
    check_semantics,
    compare_state,
    compile_pair,
    full_mask,
    generated_nfas,
    generated_sources,
    graph_conjugacy,
    isolated_trial,
    source_grammar,
)

from mixed_tokenizer.grammar_ir import (
    XGRAMMAR_COMMIT,
    _translate_fsm,
    mapped_ranges,
)


class CoverageBlocked(RuntimeError):
    """A required witness/quota could not be established; never a pass."""


def dump_json(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


class Report:
    def __init__(self, path, suite, artifacts):
        self.path = path
        self.data = {
            "format": "scheme3-t03-consistency-v1",
            "suite": suite,
            "scope": "compiler/Matcher; runtime service and real model E2E are separate reports",
            "quick_is_full_acceptance": False,
            "catalog_sha256": CATALOG_SHA256,
            "xgrammar_base_commit": XGRAMMAR_COMMIT,
            "compiler_options": {"max_threads": 1, "cache_enabled": False},
            "artifacts": str(artifacts.resolve()),
            "full_s3_quotas": {
                "fixed_fixture_profile_pairs": 143,
                "valid_prefixes_per_pair_or_bounded_exhaustion": 128,
                "isolated_accept_scans_per_pair": "root/intermediate/completed, when they exist; all 248320 IDs",
                "operation_traces": 14300,
                "macro_steps_per_trace": 100,
                "operation_trace_min_full_masks": 114400,
                "generated_sources": 64,
                "generated_source_profiles": ["P1", "P4", "P6"],
                "generated_source_checkpoints": 16,
                "byte_nfas": 64,
                "byte_nfa_profiles": 11,
                "long_loop_counts": list(CYCLE_COUNTS),
            },
            "groups": [],
            "status": "RUNNING",
            "not_claimed_by_this_report": [
                "real vLLM model inference / API / scheduler / deployment",
                "27B weights and 910B3 execution",
                "MTP or other speculative decoding",
                "service-time known-defect rejection (DF03/DF06)",
                "performance or future edge-cloud transfer qualification",
                "all S3 fault injection witnesses; unlisted mutations are not covered",
                "lookahead non-completed empty-state Advance-success case; completion/empty-active-state has a concrete witness",
            ],
            "execution_source_sha256": {
                relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
                for relative in (
                    "scripts/run_task03_consistency.py",
                    "tests/test_task03_grammar.py",
                    "tests/test_task03_faults.py",
                    "tests/task03_fixtures.py",
                    "src/mixed_tokenizer/grammar_ir.py",
                )
            },
        }
        self.flush()

    def flush(self):
        dump_json(self.path, self.data)

    def run(self, name, function, summarize=lambda value: value):
        started = time.monotonic()
        print(f"[T03] {name}", flush=True)
        row = {"name": name, "status": "RUNNING"}
        self.data["groups"].append(row)
        self.flush()
        try:
            value = function()
            row.update(status="PASS", result=summarize(value))
            return value
        except CoverageBlocked as error:
            row.update(status="BLOCKED", error=str(error))
        except Exception as error:  # noqa: BLE001 -- archive a failing group and continue independent evidence
            row.update(
                status="FAIL",
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(),
            )
        finally:
            row["elapsed_seconds"] = round(time.monotonic() - started, 6)
            self.flush()
        return None

    def finish(self):
        statuses = {row["status"] for row in self.data["groups"]}
        if "FAIL" in statuses:
            status = "FAIL"
        elif "BLOCKED" in statuses or "RUNNING" in statuses:
            status = "BLOCKED"
        elif self.data["suite"] == "quick":
            status = "QUICK_PREFLIGHT_PASS_NOT_FULL_ACCEPTANCE"
        else:
            status = "EXECUTED_COMPILER_GROUPS_PASS_SEE_SCOPE_LIMITS"
        self.data["status"] = status
        self.flush()
        return 1 if status in {"FAIL", "BLOCKED"} else 0


def load_target_tokenizer(source_dir):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        source_dir, local_files_only=True, trust_remote_code=False
    )
    info = backend().TokenizerInfo.from_huggingface(tokenizer, vocab_size=VOCAB_SIZE)
    data = json.loads(info.serialize_json())
    if data["vocab_size"] != VOCAB_SIZE or data["stop_token_ids"] != [248046]:
        raise CoverageBlocked(
            "source-dir does not match frozen target vocabulary / XGrammar EOS"
        )
    for token_id, raw in (
        (201, b"\r"),
        (317, b"\r\n"),
        (5744, b"\r\r\n"),
        (4494, b"ba"),
    ):
        if data["decoded_vocab"][token_id].encode("latin-1") != raw:
            raise CoverageBlocked(f"target ID {token_id} bytes differ from approved S3")
    return tokenizer, info


def synthetic_suite():
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.TestSuite(
            [
                unittest.defaultTestLoader.loadTestsFromTestCase(T03GrammarTests),
                unittest.defaultTestLoader.loadTestsFromTestCase(
                    T03FaultInjectionTests
                ),
            ]
        )
    )
    details = {"tests_run": result.testsRun, "log": stream.getvalue()}
    if not result.wasSuccessful():
        raise AssertionError(details["log"])
    return details


def witnesses(fixture_id):
    """Readable original bytes; canonical and single-byte ID paths are distinct."""
    return {
        "F01": [b"a", b"ab", b"ac"],
        "F02": [b"", b"a", b"abca", b"cccc"],
        "F03": [text.encode() for text in ("é", "中", "😀")],
        "F04": [b'"<|image_pad|>"'],
        "F05": [b"d", b"abd", b"abacd"],
        "F06": [
            json.dumps(text, ensure_ascii=False).encode()
            for text in ("a", "ab", "é", "中", "😀", "<|image_pad|>")
        ],
        "F07": [b'{"ok":true,"v":"a"}', '{"ok":false,"v":"中"}'.encode()],
        "F08": [b"[]", b"[0]", b"[1,9]"],
        "F09": [text.encode() for text in ("d", "de", "é", "中😀")],
        "F10": [b""],
        "F11": [b'{"action":"run_tests","path":"tests/a.py"}'],
        "F12": [text.encode() for text in ("é!", "中😀!")],
        "F15": [b'"a"', b'"abc"'],
    }[fixture_id]


def byte_token_map(pair):
    result = {}
    excluded = set(pair.original_ti["stop_token_ids"]) | set(
        pair.original_ti["special_token_ids"]
    )
    for token_id, spelling in enumerate(pair.original_ti["decoded_vocab"]):
        raw = spelling.encode("latin-1")
        if len(raw) == 1 and token_id not in excluded:
            result.setdefault(raw[0], token_id)
    if len(result) != 256:
        raise CoverageBlocked(
            f"target tokenizer has only {len(result)} ordinary byte IDs"
        )
    return result


def encode_witness(tokenizer, raw, byte_ids, mode):
    if mode == "byte_ids":
        return [byte_ids[byte] for byte in raw]
    return tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False)


def prefix_matrix(pair, fixture_id, tokenizer, quota, counts, artifact_path):
    """S3 named witnesses first, then ID-length / ascending-ID BFS.

    The gzip JSONL file records allowed edges and every visited mask. A natural
    exhausted queue, a depth limit, and a resource limit are different results.
    We do not merge histories with identical output bytes or parser states.
    """
    byte_ids = byte_token_map(pair)
    seen, records, terminals = set(), [], 0
    complete_history = intermediate_history = None
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    queue, expanded, depth_cutoffs, failed_edges = deque([()]), 0, 0, 0
    with gzip.open(artifact_path, "wt", encoding="utf-8") as archive:

        def observe(history, reason):
            nonlocal complete_history, intermediate_history, terminals
            if history in seen:
                return None
            matchers = pair.matchers(history)
            seen.add(history)
            check_semantics(pair, fixture_id, history, matchers[0], counts)
            if matchers[0].is_terminated():
                terminals += 1
                archive.write(
                    json.dumps({"history": history, "terminal": True, "reason": reason})
                    + "\n"
                )
                return None
            allowed, metadata = full_mask(pair, matchers, counts)
            row = {
                "history": history,
                "allowed_ids": allowed,
                **metadata,
                "reason": reason,
            }
            archive.write(json.dumps(row) + "\n")
            records.append(row)
            if matchers[0].is_completed() and complete_history is None:
                complete_history = history
            # A state can be completed and still be a proper prefix (a in
            # {a,ab,ac}). Such a state must receive the intermediate ID scan.
            if history and intermediate_history is None:
                intermediate_history = history
            return allowed

        # These paths give the full scan phase reproducible intermediate and
        # completed states even when root alone has thousands of legal IDs.
        for raw in witnesses(fixture_id):
            for mode in ("canonical", "byte_ids"):
                ids = encode_witness(tokenizer, raw, byte_ids, mode)
                if pair.original_bytes(ids) != raw:
                    raise AssertionError(
                        "canonical tokenization does not reconstruct witness"
                    )
                for length in range(len(ids) + 1):
                    observe(tuple(ids[:length]), f"witness:{mode}")
                observe(
                    tuple(ids + pair.original_ti["stop_token_ids"][:1]),
                    f"witness:{mode}:eos",
                )

        while queue and len(records) < quota:
            history = queue.popleft()
            expanded += 1
            if expanded > 100000:
                raise CoverageBlocked(
                    "prefix BFS expanded 100000 nodes without satisfying quota/exhaustion"
                )
            allowed = observe(history, "breadth_first")
            if allowed is None:
                matchers = pair.matchers(history)
                if matchers[0].is_terminated():
                    continue
                allowed, _ = full_mask(pair, matchers, counts)
            if len(history) >= 128:
                if allowed:
                    depth_cutoffs += 1
                archive.write(
                    json.dumps({"history": history, "depth_cutoff": True}) + "\n"
                )
                continue
            for token_id in allowed:
                trial = isolated_trial(pair, history, [token_id], counts)
                if trial != (True,):
                    failed_edges += 1
                    archive.write(
                        json.dumps({"history": history, "failed_allowed_id": token_id})
                        + "\n"
                    )
                    raise AssertionError(
                        f"native mask allows an accept-rejected token {token_id} at {history}"
                    )
                queue.append(history + (token_id,))
        result = {
            "quota": quota,
            "nonterminated_unique_prefixes": len(records),
            "terminal_prefixes": terminals,
            "expanded_nodes": expanded,
            "depth_limit": 128,
            "depth_cutoffs": depth_cutoffs,
            "failed_allowed_edges": failed_edges,
            "queue_exhausted": not queue,
            "evidence": str(artifact_path.resolve()),
            "completion": "quota_reached"
            if len(records) >= quota
            else (
                "bounded_depth_exhaustion" if depth_cutoffs else "natural_exhaustion"
            ),
        }
        if len(records) < quota and queue:
            raise CoverageBlocked(
                "prefix search stopped without a quota/exhaustion reason"
            )
    return result, {
        "root": (),
        "intermediate": intermediate_history,
        "completed": complete_history,
    }


def all_id_scans(pair, scan_histories, counts, full):
    """An isolated real Matcher is rebuilt for every ID; failures are discarded."""
    results = []
    for state_name, history in scan_histories.items():
        if history is None:
            results.append(
                {"state": state_name, "status": "NOT_APPLICABLE_NO_SUCH_STATE"}
            )
            continue
        ids = (
            range(pair.vocab_size)
            if full
            else sorted(
                set(range(256))
                | set(pair.original_ti["stop_token_ids"])
                | {pair.vocab_size - 1}
            )
        )
        accepted, digest = 0, hashlib.sha256()
        for token_id in ids:
            outcome = isolated_trial(pair, history, [token_id], counts)[0]
            accepted += outcome
            digest.update(bytes((outcome,)))
        results.append(
            {
                "state": state_name,
                "history": list(history),
                "ids_tested": len(ids),
                "accepted": accepted,
                "acceptance_sha256": digest.hexdigest(),
                "full_vocab_scan": full,
            }
        )
    return results


def rejected_id_by_rank(allowed, vocab_size, rank):
    """Find the r-th denied ID without constructing a 248,320-element list.

    This preserves S3's ascending-ID selection and consumes exactly the same
    one draw(N - allowed_count) as materializing the denied set would consume.
    """
    if not 0 <= rank < vocab_size - len(allowed):
        raise ValueError("denied-ID rank out of range")
    low, high = rank, rank + len(allowed)
    while low < high:
        middle = (low + high) // 2
        missing_through_middle = middle + 1 - bisect_right(allowed, middle)
        if missing_through_middle > rank:
            high = middle
        else:
            low = middle + 1
    return low


def operation_traces(pair, fixture_id, profile, counts, full, artifact_path):
    """Replay the exact approved deterministic reset/accept/rollback recipe."""
    trace_count, macro_count = (100, 100) if full else (1, 10)
    initial_masks = counts.full_masks
    min_masks = 8 if full else 1
    archived = []
    for trace in range(trace_count):
        stream = SHA256Stream(f"S3-R3-H/{fixture_id}/{profile}/{trace}")
        matchers, history = pair.matchers(), []
        before, event_hash, api_calls = counts.full_masks, hashlib.sha256(), 0

        def fill(matchers=matchers, event_hash=event_hash):
            nonlocal api_calls
            api_calls += 2
            allowed, metadata = full_mask(pair, matchers, counts)
            event_hash.update(json.dumps(metadata, sort_keys=True).encode())
            return allowed

        for macro in range(macro_count):
            if macro % 10 == 0:
                if matchers[0].is_terminated():
                    for matcher in matchers:
                        matcher.rollback(1)
                    del history[-1:]
                    api_calls += 2
                fill()
                continue
            if matchers[0].is_terminated():
                if stream.draw(2) == 0:
                    for matcher in matchers:
                        matcher.reset()
                    history.clear()
                else:
                    amount = 1 + stream.draw(len(history))
                    for matcher in matchers:
                        matcher.rollback(amount)
                    del history[-amount:]
                api_calls += 2
            else:
                action = stream.draw(6)
                if action == 0:
                    fill()
                elif action == 1:
                    allowed = fill()
                    if not allowed:
                        for matcher in matchers:
                            matcher.reset()
                        history.clear()
                        event_hash.update(b"empty-mask")
                    else:
                        token_id = allowed[stream.draw(len(allowed))]
                        result = [
                            matcher.accept_token(token_id) for matcher in matchers
                        ]
                        if result != [True, True]:
                            raise AssertionError(
                                f"reference allowed/accept conflict: trace={trace}, macro={macro}, ID={token_id}, results={result}"
                            )
                        history.append(token_id)
                        check_semantics(pair, fixture_id, history, matchers[0], counts)
                    api_calls += 2
                elif action == 2:
                    ids = [stream.draw(pair.vocab_size) for _ in range(stream.draw(5))]
                    isolated_trial(pair, history, ids, counts)
                    if not matchers[0].is_terminated():
                        fill()
                        full_mask(pair, pair.matchers(history), counts)
                elif action == 3:
                    amount = stream.draw(len(history) + 1)
                    for matcher in matchers:
                        matcher.rollback(amount)
                    if amount:
                        del history[-amount:]
                    api_calls += 2
                elif action == 4:
                    for matcher in matchers:
                        matcher.reset()
                    history.clear()
                    api_calls += 2
                else:
                    allowed = fill()
                    denied_count = pair.vocab_size - len(allowed)
                    if denied_count:
                        token_id = rejected_id_by_rank(
                            allowed, pair.vocab_size, stream.draw(denied_count)
                        )
                        isolated_trial(pair, history, [token_id], counts)
                    # Compare the unchanged subject to fresh replay, not to a
                    # failed speculative copy whose state is unspecified.
                    reference = pair.matchers(history)
                    original_ids, original_meta = full_mask(pair, matchers, counts)
                    api_calls += 2
                    replay_ids, replay_meta = full_mask(pair, reference, counts)
                    if (original_ids, original_meta) != (replay_ids, replay_meta):
                        raise AssertionError("isolated rejection changed primary state")
            compare_state(*matchers)
            event_hash.update(json.dumps([macro, history]).encode())
        mask_count = counts.full_masks - before
        if mask_count < min_masks:
            raise CoverageBlocked(f"trace {trace} has only {mask_count} full masks")
        archived.append(
            {
                "trace": trace,
                "seed": f"S3-R3-H/{fixture_id}/{profile}/{trace}",
                "macro_steps": macro_count,
                "full_masks": mask_count,
                "main_matcher_mutating_and_fill_calls": api_calls,
                "api_call_count_scope": "both main Matchers accept/fill/reset/rollback; isolated-copy construction/replay and state queries excluded",
                "event_sha256": event_hash.hexdigest(),
            }
        )
    dump_json(artifact_path, archived)
    return {
        "traces": trace_count,
        "macro_steps_per_trace": macro_count,
        "full_masks": counts.full_masks - initial_masks,
        "manifest": str(artifact_path.resolve()),
    }


def fixed_pair_run(info, tokenizer, fixture_id, profile, full, artifacts):
    started = time.monotonic()
    folder = artifacts / "fixed" / fixture_id / profile
    pair = compile_pair(
        source_grammar(fixture_id), info, test_permutation(profile), artifact_dir=folder
    )
    counts = CheckCounts()
    intermediate_artifacts = pair.archive(folder)
    f15_diagnostic = None
    if fixture_id == "F15":
        raw = b'"aaaa"'
        ids = tokenizer.encode(raw.decode(), add_special_tokens=False)
        matchers = pair.matchers()
        for token_id in ids:
            allowed, _ = full_mask(pair, matchers, counts)
            if token_id not in allowed:
                raise CoverageBlocked(
                    "new native F15 counterexample no longer follows native mask"
                )
            if [matcher.accept_token(token_id) for matcher in matchers] != [True, True]:
                raise CoverageBlocked("new native F15 counterexample no longer accepts")
        observation = check_semantics(pair, fixture_id, ids, matchers[0], counts)
        if not matchers[0].is_completed() or observation.complete_member:
            raise CoverageBlocked(
                "new native F15 pattern/length defect was not reproduced"
            )
        f15_diagnostic = {
            "original_text": raw.decode(),
            "token_ids": ids,
            "native_completed": True,
            "mixed_completed": True,
            "independent_json_schema_member": False,
            "cause": "native semantic frontend ignores minLength/maxLength together with pattern",
            "service_policy": "reject combination before information is lost; not a positive schema acceptance",
        }
    prefixes, states = prefix_matrix(
        pair,
        fixture_id,
        tokenizer,
        128 if full else 4,
        counts,
        folder / "prefixes.jsonl.gz",
    )
    scans = all_id_scans(pair, states, counts, full)
    traces = operation_traces(
        pair, fixture_id, profile, counts, full, folder / "traces.json"
    )
    return {
        "fixture": fixture_id,
        "profile": profile,
        "COMPAT": "PASS_FULL_CACHE_TRACE_AND_EXECUTED_TOKEN_CHECKS",
        "SEMANTIC": "KNOWN_NATIVE_VIOLATION_NOT_A_POSITIVE_SCHEMA_PASS"
        if f15_diagnostic
        else "PASS_EXECUTED_INDEPENDENT_PREFIX_OR_COMPLETED_VALUE_CHECKS",
        "new_F15_native_defect": f15_diagnostic,
        "json_prefix_oracle": "not_claimed"
        if grammar_fixture(fixture_id)["format"] == "json_schema"
        else "independent_regex_or_unicode",
        "edge_byte_checks": pair.edge_byte_checks,
        "counts": asdict(counts),
        "prefixes": prefixes,
        "all_id_scans": scans,
        "traces": traces,
        "intermediate_artifacts": intermediate_artifacts,
        "elapsed_seconds": round(time.monotonic() - started, 6),
    }


def known_defect(info, fixture_id, profile, artifacts):
    """Expected native disagreement with C is diagnostic, not semantic success."""
    pair = compile_pair(source_grammar(fixture_id), info, test_permutation(profile))
    pair.archive(artifacts / "diagnostic" / fixture_id / profile)
    allowed, metadata = full_mask(pair, pair.matchers())
    token_id, raw, expected_mask, expected_accept = (
        (4494, b"ba", True, False)
        if fixture_id == "F13"
        else (5744, b"\r\r\n", False, True)
    )
    actual_mask = token_id in allowed
    actual_accept = isolated_trial(pair, (), [token_id])[0]
    observation = semantic_oracle(fixture_id, raw)
    if (actual_mask, actual_accept) != (expected_mask, expected_accept):
        raise CoverageBlocked(
            f"native {fixture_id} witness differs from reviewed prediction: mask={actual_mask}, accept={actual_accept}; investigate fixed version/layout/IR before changing expectation"
        )
    sigma = pair.original_plan["sorted_token_ids"]
    index = sigma.index(token_id)
    probes = [
        probe
        for row in pair.native_trace
        for probe in row["lookahead_probes"]
        if probe[0] == index
    ]
    if fixture_id == "F13" and [index, 1, 0] not in probes:
        raise CoverageBlocked(
            "F13 mask reproduced but reviewed local (true,false) lookahead probe did not"
        )
    result = {
        "fixture": fixture_id,
        "profile": profile,
        "token_id": token_id,
        "bytes_hex": raw.hex(),
        "native_mask_allows": actual_mask,
        "native_accept_token": actual_accept,
        "mask": metadata,
        "COMPAT": "PASS_REPRODUCES_FIXED_NATIVE_BEHAVIOR",
        "SEMANTIC": "KNOWN_NATIVE_VIOLATION_DETECTED_NOT_SEMANTIC_PASS",
        "independent_oracle": asdict(observation),
        "lookahead_probes": probes,
    }
    if fixture_id == "F14":
        ids = pair.original_plan["sorted_token_ids"]
        crlf_index, crcrlf_index = ids.index(317), ids.index(5744)
        ranges = pair.original_plan["trie_subtree_nodes_range"]
        result["trie_indices"] = {
            "317": crlf_index,
            "5744": crcrlf_index,
            "range_at_317": ranges[crlf_index],
        }
        # Deliberately rebuilding RAW is the registered bad adaptation, not a
        # candidate alternative silently swapped into the reference route.
        raw_ti = backend().TokenizerInfo(
            [value.encode("latin-1") for value in pair.mixed_ti["decoded_vocab"]],
            vocab_type=backend().VocabType.RAW,
            vocab_size=pair.vocab_size,
            stop_token_ids=pair.mixed_ti["stop_token_ids"],
        )
        # The R3 entry rejects layout/plan mismatch. Record that first detector
        # instead of pretending a wrongly sorted artifact was validly built.
        try:
            backend().GrammarCompiler(
                raw_ti, max_threads=1, cache_enabled=False
            ).compile_optimized_byte_grammar(
                backend().Grammar.deserialize_json(json.dumps(pair.mixed_grammar)),
                json.dumps(pair.mixed_plan),
            )
        except (ValueError, RuntimeError) as error:
            result["raw_resort_mutation"] = {
                "detected": True,
                "first_detector": "compile plan/layout validation",
                "error": str(error),
            }
        else:
            raise AssertionError(
                "RAW re-sort mutation was not rejected by frozen-layout validation"
            )
    return result


def long_loops(info, tokenizer, full, artifacts, *, profiles=None):
    counts, rows = CheckCounts(), []
    profiles = profiles if profiles is not None else (PROFILE_IDS if full else ("P4",))
    repetitions = CYCLE_COUNTS if full else (0, 1, 31)
    for fixture_id in ("F05", "F11", "F12"):
        for profile in profiles:
            pair = compile_pair(
                source_grammar(fixture_id),
                info,
                test_permutation(profile),
                inspect=False,
            )
            byte_ids = byte_token_map(pair)
            for repetition in repetitions:
                raw, expected_member = long_cycle_witness(fixture_id, repetition)
                independent = semantic_oracle(fixture_id, raw)
                if independent.complete_member != expected_member:
                    raise AssertionError(
                        "long-cycle independent witness expectation changed"
                    )
                for mode in ("canonical", "byte_ids"):
                    ids = encode_witness(tokenizer, raw, byte_ids, mode)
                    matchers, history, rejected_at = pair.matchers(), [], None
                    for position, token_id in enumerate(ids):
                        full_mask(pair, matchers, counts)
                        result = [
                            matcher.accept_token(token_id) for matcher in matchers
                        ]
                        counts.accept_trials += 1
                        if result[0] != result[1]:
                            raise AssertionError("long-loop accept differs")
                        if not result[0]:
                            rejected_at = position
                            break
                        history.append(token_id)
                        compare_state(*matchers)
                    if expected_member:
                        if rejected_at is not None or not matchers[0].is_completed():
                            raise AssertionError(
                                f"long-loop member rejected: {fixture_id}/{profile}/{repetition}/{mode}"
                            )
                        full_mask(pair, matchers, counts)
                        check_semantics(pair, fixture_id, history, matchers[0], counts)
                        stop = pair.original_ti["stop_token_ids"][0]
                        if [matcher.accept_token(stop) for matcher in matchers] != [
                            True,
                            True,
                        ]:
                            raise AssertionError("long-loop EOS rejected")
                    elif rejected_at is None and matchers[0].is_completed():
                        raise AssertionError(
                            "negative zero-loop string accepted as complete"
                        )
                    rows.append(
                        {
                            "fixture": fixture_id,
                            "profile": profile,
                            "repetitions": repetition,
                            "encoding": mode,
                            "ids": len(ids),
                            "bytes": len(raw),
                            "expected_member": expected_member,
                            "rejected_at": rejected_at,
                        }
                    )
    dump_json(artifacts / "long_loops.json", rows)
    return {
        "witnesses": len(rows),
        "counts": asdict(counts),
        "manifest": str((artifacts / "long_loops.json").resolve()),
    }


def generated_matrix(info, full, artifacts):
    counts, rows = CheckCounts(), []
    sources = generated_sources()
    dump_json(artifacts / "generated_sources.json", sources)
    for source_index, source in enumerate(
        sources if full else sources[:2] + sources[32:34]
    ):
        for profile in ("P1", "P4", "P6") if full else ("P4",):
            pair = compile_pair(
                backend().Grammar.from_ebnf(source["source"]),
                info,
                test_permutation(profile),
                inspect=False,
            )
            queue, visited = deque([()]), 0
            while queue and visited < (16 if full else 4):
                history = queue.popleft()
                matchers = pair.matchers(history)
                if matchers[0].is_terminated():
                    continue
                allowed, _ = full_mask(pair, matchers, counts)
                visited += 1
                for token_id in allowed:
                    if isolated_trial(pair, history, [token_id], counts) == (True,):
                        queue.append(history + (token_id,))
                    else:
                        raise AssertionError(
                            "generated source native mask/accept conflict"
                        )
            unique_prefixes = visited
            reset_rechecks = 0
            # This quota says checkpoints, unlike the fixed matrix's DISTINCT
            # prefixes. Preserve finite exhaustion and perform real reset/fill
            # checks for the remainder; never count them as additional states.
            while visited < (16 if full else 4):
                matchers = pair.matchers()
                for matcher in matchers:
                    matcher.reset()
                full_mask(pair, matchers, counts)
                reset_rechecks += 1
                visited += 1
            rows.append(
                {
                    "source_index": source_index,
                    "seed_index": source["seed_index"],
                    "family": source["family"],
                    "profile": profile,
                    "checkpoints": visited,
                    "unique_prefixes": unique_prefixes,
                    "reset_rechecks": reset_rechecks,
                    "natural_exhaustion": not queue,
                    "edge_byte_checks": pair.edge_byte_checks,
                }
            )
    dump_json(artifacts / "generated_matrix.json", rows)
    return {
        "source_profile_pairs": len(rows),
        "checkpoint_calls": sum(row["checkpoints"] for row in rows),
        "unique_prefixes": sum(row["unique_prefixes"] for row in rows),
        "reset_rechecks": sum(row["reset_rechecks"] for row in rows),
        "finite_exhaustion_cases": [row for row in rows if row["reset_rechecks"]],
        "GR16_coverage_limit": "finite exhaustion can leave fewer than 16 distinct histories; reset rechecks do not increase state coverage",
        "counts": asdict(counts),
        "manifest": str((artifacts / "generated_matrix.json").resolve()),
        "SEMANTIC": "graph conjugacy checked; no XGrammar-as-independent-oracle claim",
    }


def nfa_matrix(full, artifacts):
    """Independent set-transition checks for all byte labels, including cycles."""
    graphs, groups, transitions = generated_nfas(), 0, 0
    dump_json(artifacts / "generated_byte_nfas.json", graphs)

    def epsilon_closure(graph, states):
        result, pending = set(states), list(states)
        while pending:
            state = pending.pop()
            for source, target, labels in graph["edges"]:
                if source == state and labels is None and target not in result:
                    result.add(target)
                    pending.append(target)
        return result

    def advance(graph, states, byte):
        targets = {
            target
            for source, target, labels in graph["edges"]
            if source in epsilon_closure(graph, states)
            and labels is not None
            and byte in labels
        }
        return epsilon_closure(graph, targets)

    for graph in graphs if full else graphs[:4]:
        for profile in PROFILE_IDS if full else ("P1", "P4", "P6"):
            permutation = test_permutation(profile)
            # Construct a byte-only FSM in the serializer's real adjacency
            # format, then call the production relabeler. The independent NFA
            # below observes that output rather than generating a second image
            # using the same formula as the expected result.
            edges, pointers = [], [0]
            for state in range(graph["states"]):
                for source, target, labels in graph["edges"]:
                    if source != state:
                        continue
                    if labels is None:
                        edges.append([-1, -1, target])
                    else:
                        start = previous = labels[0]
                        for value in labels[1:]:
                            if value != previous + 1:
                                edges.append([start, previous, target])
                                start = value
                            previous = value
                        edges.append([start, previous, target])
                pointers.append(len(edges))
            fsm = {
                "edges": {"data_": edges, "indptr_": pointers},
                "edge_aux_data": [],
                "edge_num": len(edges),
            }
            mixed_fsm = _translate_fsm(fsm, permutation)
            wrapper = lambda value: {"per_rule_fsms": [[[value]]], "complete_fsm": None}
            transitions += graph_conjugacy(
                wrapper(fsm), wrapper(mixed_fsm), permutation
            )
            groups += sum(row[0] >= 0 for row in edges)
            mixed_edges = []
            mixed_pointers = mixed_fsm["edges"]["indptr_"]
            for state in range(graph["states"]):
                for lo, hi, target in mixed_fsm["edges"]["data_"][
                    mixed_pointers[state] : mixed_pointers[state + 1]
                ]:
                    mixed_edges.append(
                        [state, target, None if lo == -1 else list(range(lo, hi + 1))]
                    )
            mixed = {**graph, "edges": mixed_edges}
            for state in range(graph["states"]):
                for byte in range(256):
                    if advance(graph, {state}, byte) != advance(
                        mixed, {state}, permutation.table[byte]
                    ):
                        raise AssertionError("independent NFA transition differs")
    return {
        "graphs": 64 if full else 4,
        "profiles": 11 if full else 3,
        "edge_groups": groups,
        "edge_byte_checks": transitions,
        "SEMANTIC": "independent epsilon-closure / ordered-edge-label conjugacy",
        "native_frontend": "not claimed by low-level generated graph test",
    }


def mutation_edge_detector(info):
    """M02 concrete witness: endpoint-only mapping must not pass set checks."""
    pair = compile_pair(
        source_grammar("F02"), info, test_permutation("P4"), inspect=False
    )
    target = next(
        (lo, hi)
        for entry in pair.original_grammar["per_rule_fsms"]
        for lo, hi, _ in entry[0][0]["edges"]["data_"]
        if lo == 97 and hi == 99
    )
    correct = mapped_ranges(*target, pair.permutation)
    endpoint_only = [
        (pair.permutation.table[target[0]], pair.permutation.table[target[1]])
    ]
    bad_values = {value for lo, hi in endpoint_only for value in range(lo, hi + 1)}
    expected = {pair.permutation.table[value] for value in range(97, 100)}
    difference = sorted(expected ^ bad_values)
    if not difference:
        raise CoverageBlocked("M02 endpoint-only mutation has no concrete difference")
    return {
        "case": "M02",
        "fixture": "F02",
        "profile": "P4",
        "original_range": target,
        "correct_fragments": correct,
        "faulty_endpoint_only": endpoint_only,
        "first_differing_mixed_byte": difference[0],
        "first_detector": "GR03 all-256-byte edge group membership",
    }


_WORKER_TOKENIZER = None
_WORKER_INFO = None


def _initialize_worker(source_dir):
    global _WORKER_TOKENIZER, _WORKER_INFO
    _WORKER_TOKENIZER, _WORKER_INFO = load_target_tokenizer(source_dir)


def _execute_parallel_group(job):
    """One process owns its actual compiler/Matchers; no shared cache is used."""
    name, kind, fixture_id, profile, full, artifacts = job
    started = time.monotonic()
    row = {"name": name, "status": "RUNNING"}
    try:
        if kind == "fixed":
            value = fixed_pair_run(
                _WORKER_INFO, _WORKER_TOKENIZER, fixture_id, profile, full, artifacts
            )
        elif kind == "diagnostic":
            value = known_defect(_WORKER_INFO, fixture_id, profile, artifacts)
        elif kind == "loops":
            value = long_loops(
                _WORKER_INFO,
                _WORKER_TOKENIZER,
                full,
                artifacts / "loops" / profile,
                profiles=(profile,),
            )
            value["profile_partition"] = [profile]
        elif kind == "generated":
            value = generated_matrix(_WORKER_INFO, full, artifacts / "generated")
        elif kind == "nfa":
            value = nfa_matrix(full, artifacts / "nfa")
        elif kind == "mutation":
            value = mutation_edge_detector(_WORKER_INFO)
        else:
            raise ValueError(f"unknown worker group {kind}")
        row.update(status="PASS", result=value)
    except CoverageBlocked as error:
        row.update(status="BLOCKED", error=str(error))
    except Exception as error:  # noqa: BLE001 -- return the actual failing group to the parent report
        row.update(
            status="FAIL",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
    row["elapsed_seconds"] = round(time.monotonic() - started, 6)
    return row


def run_parallel_groups(report, source_dir, artifacts, full, workers):
    """Partition the same named inputs; do not change seeds, quotas or methods."""
    jobs = [
        (f"fixed/{fixture}/{profile}", "fixed", fixture, profile, full, artifacts)
        for fixture in POSITIVE_IDS
        for profile in (PROFILE_IDS if full else ("P4", "P9"))
    ]
    jobs.extend(
        (
            f"diagnostic/{fixture}/{profile}",
            "diagnostic",
            fixture,
            profile,
            full,
            artifacts,
        )
        for fixture, profile in (("F13", "P4"), ("F14", "P9"))
    )
    jobs.extend(
        (
            f"long_cycles_canonical_and_byte_IDs/{profile}",
            "loops",
            None,
            profile,
            full,
            artifacts,
        )
        for profile in (PROFILE_IDS if full else ("P4",))
    )
    jobs.extend(
        (name, kind, None, None, full, artifacts)
        for name, kind in (
            ("generated_native_semantic_frontend_sources", "generated"),
            ("generated_byte_NFA_independent_transitions", "nfa"),
            ("M02_endpoint_only_range_mutation", "mutation"),
        )
    )
    report.data["execution_partition"] = {
        "workers": workers,
        "job_count": len(jobs),
        "case_names": [job[0] for job in jobs],
        "shared_compiler_cache": False,
    }
    report.flush()
    completed = set()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_initialize_worker, initargs=(source_dir,)
    ) as executor:
        futures = [executor.submit(_execute_parallel_group, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            if row["name"] in completed:
                raise RuntimeError("a parallel case was returned twice")
            completed.add(row["name"])
            report.data["groups"].append(row)
            print(f"[T03] {row['name']}: {row['status']}", flush=True)
            report.flush()
    if completed != {job[0] for job in jobs}:
        raise CoverageBlocked("parallel schedule did not return every named case")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="full original 27B tokenizer assets; model weights are unused",
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--suite", choices=("quick", "full"), default="quick")
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 5),
        default=1,
        help="1-4 independent processes; inputs/seeds/quotas stay unchanged",
    )
    parser.add_argument(
        "--artifacts", type=Path, help="real Grammar/plan/trace and coverage manifests"
    )
    args = parser.parse_args(argv)
    artifacts = args.artifacts or args.report.parent / (args.report.stem + "-artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    report = Report(args.report, args.suite, artifacts)
    full = args.suite == "full"
    report.run("synthetic_four_hook_tests_P0-P10", synthetic_suite)
    loaded = report.run(
        "load_frozen_target_tokenizer",
        lambda: load_target_tokenizer(args.source_dir),
        summarize=lambda value: {
            "source_dir": str(args.source_dir.resolve()),
            "vocab_size": VOCAB_SIZE,
            "mask_words": MASK_WORDS,
            "stop_token_ids": value[1].stop_token_ids,
            "tokenizer_info_sha256": hashlib.sha256(
                value[1].serialize_json().encode()
            ).hexdigest(),
        },
    )
    if loaded is None:
        return report.finish()
    tokenizer, info = loaded
    if args.workers > 1:
        run_parallel_groups(report, args.source_dir, artifacts, full, args.workers)
    else:
        fixtures = POSITIVE_IDS
        profiles = PROFILE_IDS if full else ("P4", "P9")
        for fixture_id in fixtures:
            for profile in profiles:
                report.run(
                    f"fixed/{fixture_id}/{profile}",
                    lambda f=fixture_id, p=profile: fixed_pair_run(
                        info, tokenizer, f, p, full, artifacts
                    ),
                )
        for fixture_id, profile in (("F13", "P4"), ("F14", "P9")):
            report.run(
                f"diagnostic/{fixture_id}/{profile}",
                lambda f=fixture_id, p=profile: known_defect(info, f, p, artifacts),
            )
        report.run(
            "long_cycles_canonical_and_byte_IDs",
            lambda: long_loops(info, tokenizer, full, artifacts),
        )
        report.run(
            "generated_native_semantic_frontend_sources",
            lambda: generated_matrix(info, full, artifacts),
        )
        report.run(
            "generated_byte_NFA_independent_transitions",
            lambda: nfa_matrix(full, artifacts),
        )
        report.run(
            "M02_endpoint_only_range_mutation", lambda: mutation_edge_detector(info)
        )
    if full:
        results = [
            row["result"]
            for row in report.data["groups"]
            if row["name"].startswith("fixed/") and row["status"] == "PASS"
        ]
        actual = {
            "passed_fixed_pairs": len(results),
            "operation_traces": sum(row["traces"]["traces"] for row in results),
            "operation_trace_masks": sum(
                row["traces"]["full_masks"] for row in results
            ),
        }
        report.data["full_quota_actual"] = actual
        if (
            actual["passed_fixed_pairs"] < 143
            or actual["operation_traces"] < 14300
            or actual["operation_trace_masks"] < 114400
        ):
            report.data["groups"].append(
                {
                    "name": "full_execution_quota",
                    "status": "BLOCKED",
                    "actual": actual,
                    "reason": "complete approved fixed-matrix quota was not reached",
                }
            )
    return report.finish()


if __name__ == "__main__":
    raise SystemExit(main())
