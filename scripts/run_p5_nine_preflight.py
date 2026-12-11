"""Offline nine-profile P5 F2/F3 native/mixed grammar preflight."""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import xgrammar as xgr
from llguidance import LLMatcher
from transformers import AutoTokenizer
from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer
from vllm.v1.structured_output.backend_guidance import GuidanceBackend
from mixed_tokenizer.codec import digest_json
from mixed_tokenizer.grammar_build import COMPILE_OPTIONS, build_grammar, reference_tokenizer_info, source_grammar
from mixed_tokenizer.grammar_options import normalize_frontend_options
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
from mixed_tokenizer.p5_inputs import build_profile_parser_bindings
from mixed_tokenizer.p5_text import P5_BACKENDS, load_p5_text_manifest, sha256_file
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.trusted_constraints import response_format_spec, tools_spec
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from run_features_e2e import _native_tool_validation, structured_cases
from run_p5_text_matrix import source_hashes

KNOWN_RESOURCE_LIMITATION_ID = "LIM-QWEN38-NATIVE-SPECIAL-DIRECT-ID-RESOURCE-ABORT-V1"


def known_resource_limitations():
    return [{
        "id": KNOWN_RESOURCE_LIMITATION_ID,
        "classification": "RESOURCE_ABORT_KNOWN_LIMITATION",
        "profile": "qwen38",
        "fixture_scope": {
            "source_dir": "artifacts/t03/source-qwen38-27b",
            "runtime_artifact": "artifacts/t03/e2e/P4/trusted-bundle/runtime/mixed_tokenizer.json",
            "grammar_kind": "structural_tag",
            "trigger": "<|im_start|>",
            "direct_token_id": 248045,
            "vocab_size": 248320,
            "frontend_options": {"trigger_mode": "native-special"},
            "native_serialized_sha256": "9074b7cea0b0be4d94c0f4d5442ef8a74c457b138dd954302c8547877dead25c",
            "phase": "prepare_scheme3_grammar build-only, before matcher creation",
            "original_test_nodes": [
                "tests/test_guidance_frontend_options.py::RealGuidanceFrontendTests::test_direct_id_trigger_mask_consume_text_and_digest",
                "tests/test_guidance_frontend_options.py::RealGuidanceFrontendTests::test_direct_trigger_initial_full_mask_parity",
            ],
        },
        "resource_conditions": {
            "mem_total_kib": 24608608,
            "swap_total_kib": 16777216,
            "swap_file": "D:\\Constrained-Decoding\\wsl-swap.vhdx",
            "monitor_interval_seconds": 2,
            "abort_condition": "MemAvailable<2GiB AND SwapFree<2GiB",
        },
        "observed": {
            "status": "RESOURCE_ABORT",
            "maximum_rss_kib": None,
            "maximum_rss_unavailable_reason": "owned process group terminated with TERM; GNU time emitted no final maximum",
            "max_group_rss_kib": 23923728,
            "min_mem_available_kib": 14708,
            "min_swap_free_kib": 1962012,
            "max_swap_used_kib": 14815204,
            "returncode": -15,
            "build_result_generated": False,
        },
        "evidence": {
            "root": "scheme3-outputs/p5/rust-d8c453-shared-diagnostic-v1/expanded-resource-v2",
            "guard_summary": "d8c-build-only/summary.json",
            "guard_summary_sha256": "abfa2fbeec01213ff22019880897d69913e04fc63c54e482c33c4ecda37ac7e9",
            "monitor": "d8c-build-only/monitor.jsonl",
            "monitor_sha256": "715ae49ecfbc6da43ea1161a01da0ec1daa9e7057f21b0dcfeb1e3badfa6e624",
            "time_log": "d8c-build-only/time.log",
            "time_log_sha256": "be1d289091ff18962845c6116384821387dd44a79eda41a9d23229300f81c4f5",
            "recovery": "post-recovery.json",
            "recovery_sha256": "1e945fa2b115b35b065e9524e28ddd676e4e9ee1f1513786f7e1d2977c8dea86",
        },
        "additional_observed_scopes": [{
            "scope": "open_structural_source() native-special original full pytest node",
            "test_node": "tests/test_guidance_frontend_options.py::RealGuidanceFrontendTests::test_native_special_structural_stock_open_whitespace_and_digest",
            "phase": "full original node; RESOURCE_ABORT before pytest completion; aborting suboperation was not separately isolated",
            "native_serialized_sha256": None,
            "serialization_identity_with_build_only_fixture_claimed": False,
            "observed": {
                "status": "RESOURCE_ABORT", "max_group_rss_kib": 23955000,
                "min_mem_available_kib": 7536, "min_swap_free_kib": 1967716,
                "max_swap_used_kib": 14809500, "returncode": -15,
                "maximum_rss_kib": None, "pytest_passed": False,
            },
            "evidence": {
                "root": "scheme3-outputs/p5/implementation-v10-source62-final-v1/focused-partial-v2",
                "guard_summary": "node12/summary.json",
                "guard_summary_sha256": "cf98f3daf594342a4e991d36a3f6ab281c79dae59654b1069cf52d66a127723b",
                "monitor": "node12/monitor.jsonl",
                "monitor_sha256": "7f524ab05c9cbe50a6c0da5fa47f0a2a3f8f2ea1e83e219cc9a7f950dce3be79",
                "time_log": "node12/time.log",
                "time_log_sha256": "d012fa183f0e9ac3487132b02fac7b6cd3e047f2623af73f7fd3fe98f9670955",
                "recovery": "node12-post-recovery.json",
                "recovery_sha256": "9e708ae47f3e6aa6c37296774c7ec5d2d5b541c29ae7995347452a4600844869",
            },
        }],
        "retry_policy": "no further build or original-node retries and no additional memory/swap increases",
        "original_nodes_expanded_status": {
            "test_direct_id_trigger_mask_consume_text_and_digest": "NOT_RUN_SAME_KNOWN_BUILD",
            "test_direct_trigger_initial_full_mask_parity": "NOT_RUN_SAME_KNOWN_BUILD",
            "test_native_special_structural_stock_open_whitespace_and_digest": "RESOURCE_ABORT",
        },
        "not_pass": True,
        "not_expected_failure": True,
        "user_authorized_partial_delivery": True,
        "full_support_claimed": False,
    }]


def native_tokenizer(profile):
    if profile.model_profile.tokenizer_kind == "tiktoken":
        return KimiTikTokenTokenizer.from_pretrained(profile.source_dir, local_files_only=True, trust_remote_code=False)
    return AutoTokenizer.from_pretrained(profile.source_dir, local_files_only=True)


def contains_qwen(node):
    if isinstance(node, dict):
        return node.get("style") == "qwen_xml" or any(contains_qwen(v) for v in node.values())
    return isinstance(node, list) and any(contains_qwen(v) for v in node)


def k3_call(index, value="Paris"):
    op, cl, sep = "<|" + "open|>", "<|" + "close|>", "<|" + "sep|>"
    return (op + f'call tool="get_weather" index="{index}"' + sep
            + op + 'argument key="city" type="string"' + sep + value
            + cl + "argument" + sep + cl + "call" + sep)


def tool_witnesses(profile):
    family = profile.native_parser
    if family == "qwen3":
        valid = "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>"
        plain = "ordinary response"
        multi = valid + valid
    elif family == "glm47_moe":
        valid = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
        plain = "ordinary response"
        multi = valid + valid
    elif family in ("deepseek_v4", "deepseek_v41"):
        space = " " if family == "deepseek_v41" else ""
        wrapper = " calls" if space else "tool_calls"
        invoke = " invoke" if space else "invoke"
        parameter = " parameter" if space else "parameter"
        head = "\n\n<｜DSML｜" + wrapper + ">\n"
        call = (f'<｜DSML｜{invoke} name="get_weather">\n'
                + f'<｜DSML｜{parameter} name="city" string="true">Paris'
                + f'</｜DSML｜{parameter}>\n</｜DSML｜{invoke}>\n')
        tail = "</｜DSML｜" + wrapper + ">"
        valid = head + call + tail
        plain = "ordinary response"
        multi = head + call + call + tail
    elif family == "kimi_k2":
        sb = "<|" + "tool_calls_section_begin|>"; se = "<|" + "tool_calls_section_end|>"
        cb = "<|" + "tool_call_begin|>"; ce = "<|" + "tool_call_end|>"; ab = "<|" + "tool_call_argument_begin|>"
        call = cb + "functions.get_weather:0" + ab + '{"city":"Paris"}' + ce
        valid = sb + call + se
        plain = "ordinary response"
        multi = sb + call + call + se
    elif family == "kimi_k3":
        op, cl, sep = "<|" + "open|>", "<|" + "close|>", "<|" + "sep|>"
        plain = "ordinary response" + cl + "response" + sep
        valid = plain + op + "tools" + sep + k3_call(0) + cl + "tools" + sep
        multi = plain + op + "tools" + sep + k3_call(0) + k3_call(1) + cl + "tools" + sep
    elif family == "minimax_m3":
        from vllm.parser.minimax_m3 import NAMESPACE, TOOL_CALL_END, TOOL_CALL_START
        valid = (TOOL_CALL_START + "\n" + NAMESPACE + '<invoke name="get_weather">\n'
                 + NAMESPACE + "<city>Paris" + NAMESPACE + "</city>"
                 + NAMESPACE + "</invoke>\n" + TOOL_CALL_END)
        plain = "ordinary response"
        multi = valid + valid
    else:
        raise ValueError(f"no native tool witness for {family}")
    return {"valid": valid, "plain": plain, "wrong_city": valid.replace("Paris", "London"),
            "padded_city": valid.replace("Paris", " Paris "), "multi": multi}


def f2_witnesses(name):
    if name == "json_object":
        return [("valid", '{"city":"Paris"}', True, True),
                ("whitespace_compact_rejected", '{ "city" : "Paris" }', False, True),
                ("incomplete", '{"city":', False, False), ("not_object", "[]", False, False)]
    if name == "json_schema":
        return [("valid", '{"city":"Paris"}', True, True),
                ("whitespace_compact_rejected", '{\n "city" : "Paris"\n}', False, True),
                ("wrong_city", '{"city":"London"}', False, False),
                ("missing", "{}", False, False), ("padded_city", '{"city":" Paris "}', False, False)]
    return [("valid", '<result>{"value":3}</result>', True, True),
            ("whitespace_valid", '<result>{ "value" :  3 }</result>', True, True),
            ("wrong_value", '<result>{"value":10}</result>', False, False),
            ("missing", '<result>{}</result>', False, False),
            ("excess_whitespace", '<result>{"value":   3}</result>', False, None),
            ("incomplete", '<result>{"value":3}', False, False)]

class ProfilePreflight:
    def __init__(self, profile, handles):
        self.profile = profile
        self.handles = handles
        self.deployment = ROOT / "artifacts/p5-text-inputs-v4" / profile.alias / "base-service"
        self.reference = load_reference(profile.source_dir, profile.model_profile)
        self.native_tokenizer = native_tokenizer(profile)
        self.native_info = reference_tokenizer_info(self.reference, xgr)
        self.adapter = MixedVllmTokenizer(self.deployment / "tokenizer")
        size = profile.model_profile.model_vocab_size
        self.native_xgr = xgr.GrammarCompiler(self.native_info, **COMPILE_OPTIONS)
        self.mixed_xgr = MixedGrammarCompiler(self.adapter, size)
        self.ll_tokenizer = GuidanceBackend._build_ll_tokenizer(self.native_tokenizer, size)
        self.mixed_ll = MixedLLGuidanceCompiler(self.adapter, size)
        self.bound = build_profile_parser_bindings(profile)
        self.native_contexts = {}
        self.native_grammars = {}
        self.mixed_results = {}
        self.mixed_contexts = {}

    def semantic(self, feature, case, text):
        try:
            result = (_native_tool_validation(self.profile, self.bound, case, text)
                      if feature == "F3" else case["validator"](text))
            passed = result.get("valid", True) if isinstance(result, dict) else True
            return passed, result
        except Exception as error:
            return False, {"error": f"{type(error).__name__}: {error}"}

    def prepare_native(self, backend, spec):
        key = digest_json([spec.kind, spec.source])
        if backend == "xgrammar":
            if key not in self.native_contexts:
                grammar = source_grammar(spec.kind, spec.source, tokenizer_info=self.native_info)
                self.native_contexts[key] = self.native_xgr.compile_grammar(grammar)
            return
        if key not in self.native_grammars:
            ids = None
            if contains_qwen(spec.source):
                ids = tuple(self.native_tokenizer.convert_tokens_to_ids(x) for x in ("<tool_call>", "</tool_call>"))
            self.native_grammars[key] = serialize_llguidance_grammar(spec.kind, spec.source, normalize_frontend_options(spec.kind, spec.frontend_options), qwen_tool_token_ids=ids, native_decoded_vocab=self.native_info.decoded_vocab)

    def prepare_mixed(self, backend, spec):
        key = (backend, digest_json([spec.kind, spec.source]))
        if key in self.mixed_results:
            return self.mixed_results[key]
        result = build_grammar(
            self.profile.source_dir, self.deployment / "tokenizer/mixed_tokenizer.json",
            self.profile.trusted_map, self.deployment / "tokenizer/grammar_profile.json",
            spec.kind, spec.source, self.handles,
            backend=backend, model_profile=self.profile.model_profile,
        )
        if backend == "xgrammar":
            self.mixed_contexts[result["handle"]] = self.mixed_xgr.compile_handle(result["handle"])
        self.mixed_results[key] = result
        return result

    def fresh_native(self, backend, spec):
        key = digest_json([spec.kind, spec.source])
        if backend == "xgrammar":
            return xgr.GrammarMatcher(self.native_contexts[key])
        matcher = LLMatcher(self.ll_tokenizer, self.native_grammars[key])
        if matcher.is_error():
            raise ValueError(matcher.get_error())
        return matcher

    def fresh_mixed(self, backend, result):
        if backend == "xgrammar":
            return xgr.GrammarMatcher(self.mixed_contexts[result["handle"]])
        return self.mixed_ll.create_matcher(result["handle"])

    def replay(self, backend, matcher, ids):
        for index, token in enumerate(ids):
            if backend == "xgrammar":
                if not matcher.accept_token(token):
                    return {"accepted": False, "failed_index": index, "completed": False}
            else:
                if matcher.validate_tokens([token]) != 1 or not matcher.consume_tokens([token]):
                    return {"accepted": False, "failed_index": index, "completed": False}
        complete = matcher.is_completed() if backend == "xgrammar" else matcher.is_accepting()
        return {"accepted": bool(complete), "failed_index": None, "completed": bool(complete)}

    def diagnostic_mask(self, backend, matcher):
        if backend == "xgrammar":
            mask = xgr.allocate_token_bitmask(1, self.profile.model_profile.model_vocab_size)
            matcher.fill_next_token_bitmask(mask)
            return mask.numpy().tobytes()
        mask = matcher.compute_bitmask()
        if mask is None:
            raise ValueError("diagnostic matcher returned no bitmask")
        return bytes(mask)

    @staticmethod
    def diagnostic_allow(mask, token):
        return bool(int.from_bytes(mask, "little") & (1 << token))

    def replay_qwen_padded_diagnostic(self, backend, spec, result, ids):
        """Diagnostic raw-language acceptance with mandatory full native/mixed parity."""
        native = self.fresh_native(backend, spec)
        mixed = self.fresh_mixed(backend, result)
        steps = []
        failed_index = None
        consumed = 0
        for index, token in enumerate(ids):
            native_mask = self.diagnostic_mask(backend, native)
            mixed_mask = self.diagnostic_mask(backend, mixed)
            masks_equal = native_mask == mixed_mask
            native_allow = self.diagnostic_allow(native_mask, token)
            mixed_allow = self.diagnostic_allow(mixed_mask, token)
            if backend == "xgrammar":
                native_validate = native_allow
                mixed_validate = mixed_allow
            else:
                native_validate = native.validate_tokens([token]) == 1
                mixed_validate = mixed.validate_tokens([token]) == 1
            step = {
                "index": index, "token": token,
                "native_mask_sha256": hashlib.sha256(native_mask).hexdigest(),
                "mixed_mask_sha256": hashlib.sha256(mixed_mask).hexdigest(),
                "masks_equal": masks_equal,
                "native_allow": native_allow, "mixed_allow": mixed_allow,
                "native_validate": native_validate, "mixed_validate": mixed_validate,
            }
            steps.append(step)
            if not (masks_equal and native_allow is mixed_allow
                    and native_validate is mixed_validate and native_allow and native_validate):
                failed_index = index
                break
            native_consume = (native.accept_token(token) if backend == "xgrammar"
                              else bool(native.consume_tokens([token])))
            mixed_consume = (mixed.accept_token(token) if backend == "xgrammar"
                             else bool(mixed.consume_tokens([token])))
            step["native_consume"] = native_consume
            step["mixed_consume"] = mixed_consume
            step["consume_equal"] = native_consume is mixed_consume
            if not (native_consume and mixed_consume and native_consume is mixed_consume):
                failed_index = index
                break
            consumed += 1
        native_complete = native.is_completed() if backend == "xgrammar" else native.is_accepting()
        mixed_complete = mixed.is_completed() if backend == "xgrammar" else mixed.is_accepting()
        full = failed_index is None and consumed == len(ids)
        native_accepted = bool(full and native_complete)
        mixed_accepted = bool(full and mixed_complete)
        step_parity = all(
            step["masks_equal"]
            and step["native_allow"] is step["mixed_allow"]
            and step["native_validate"] is step["mixed_validate"]
            and step.get("consume_equal", False)
            for step in steps
        )
        return {
            "native": {"accepted": native_accepted, "completed": native_accepted,
                       "failed_index": failed_index},
            "mixed": {"accepted": mixed_accepted, "completed": mixed_accepted,
                      "failed_index": failed_index},
            "steps": steps, "consumed_tokens": consumed,
            "full_token_replay": full, "step_parity": step_parity,
            "final_state_equal": native_accepted is mixed_accepted,
            "parity_pass": bool(full and step_parity and native_accepted is mixed_accepted),
        }

    def run_case(self, feature, backend, case):
        start = time.perf_counter()
        record = {"profile": self.profile.alias, "backend": backend, "feature": feature,
                  "case": case["name"], "real_model_execution": False, "offline": True}
        spec = None
        try:
            spec = (response_format_spec(case["response_format"]) if feature == "F2" else
                    tools_spec(case["tools"], case["tool_choice"], model=self.profile.structural_tag_model,
                               parallel_tool_calls=case["parallel_tool_calls"]))
            record["kind"] = None if spec is None else spec.kind
            record["source"] = None if spec is None else spec.source
        except Exception as error:
            record["spec_error"] = f"{type(error).__name__}: {error}"
        if spec is None:
            passed, semantic = self.semantic(feature, case, "ordinary response")
            record.update(handle=None, grammar_applicable=False, native_semantic_pass=passed,
                          native_semantic=semantic, native_replay="not_applicable", mixed_replay="not_applicable")
            record["status"] = "PASS" if passed and "spec_error" not in record else "FAILED"
            record["seconds"] = time.perf_counter() - start
            return record
        native_error = mixed_error = None
        result = None
        try:
            self.prepare_native(backend, spec)
        except Exception as error:
            native_error = f"{type(error).__name__}: {error}"
        try:
            result = self.prepare_mixed(backend, spec)
            record["handle"] = result["handle"]
            record["handle_path"] = result["path"]
        except Exception as error:
            mixed_error = f"{type(error).__name__}: {error}"
        record["native_compile_error"] = native_error
        record["mixed_compile_error"] = mixed_error
        if feature == "F2":
            witnesses = f2_witnesses(case["name"])
        else:
            tool = tool_witnesses(self.profile)
            qwen_padded_diagnostic = self.profile.alias in {"qwen36", "qwen38"}
            witnesses = [("valid", tool["valid"], True, True),
                         ("plain", tool["plain"], case["name"] == "auto", case["name"] == "auto"),
                         ("wrong_city", tool["wrong_city"], False, False),
                         ("padded_city", tool["padded_city"],
                          None if qwen_padded_diagnostic else False,
                          None if qwen_padded_diagnostic else False),
                         ("multi", tool["multi"], False, False)]
        rows = []
        for name, text, grammar_expected, semantic_expected in witnesses:
            row = {"name": name, "text": text, "grammar_expected": grammar_expected,
                   "semantic_expected": semantic_expected}
            try:
                ids = list(self.native_tokenizer.encode(text, add_special_tokens=False))
                row["native_token_ids"] = ids
                row["native_roundtrip"] = self.native_tokenizer.decode(ids, skip_special_tokens=False) == text
            except Exception as error:
                row["tokenization_error"] = f"{type(error).__name__}: {error}"
                ids = None
            semantic_pass, semantic = self.semantic(feature, case, text)
            row["native_semantic_pass"] = semantic_pass
            row["native_semantic"] = semantic
            qwen_padded_diagnostic = (
                feature == "F3" and name == "padded_city"
                and self.profile.alias in {"qwen36", "qwen38"}
            )
            if qwen_padded_diagnostic:
                row["semantic_diagnostic_only"] = True
                row["expected_accepting"] = None
                row["raw_ast_language_equivalence_claim"] = False
                try:
                    if native_error or mixed_error:
                        raise ValueError("diagnostic replay requires both compilers to succeed")
                    paired = self.replay_qwen_padded_diagnostic(backend, spec, result, ids)
                    row["native"], row["mixed"] = paired["native"], paired["mixed"]
                    row["native_mixed_step_replay"] = paired
                    row["pass"] = bool(
                        ids and row.get("native_roundtrip") is True
                        and paired["parity_pass"] and paired["full_token_replay"]
                        and row["native"]["accepted"] is True
                        and row["mixed"]["accepted"] is True
                        and row["native"]["completed"] is True
                        and row["mixed"]["completed"] is True
                    )
                except Exception as error:
                    row["diagnostic_replay_error"] = f"{type(error).__name__}: {error}"
                    row["pass"] = False
                rows.append(row)
                continue
            for side in ("native", "mixed"):
                if ids is None or (side == "native" and native_error) or (side == "mixed" and mixed_error):
                    row[side] = {"accepted": None, "skipped_due_to_compile_or_tokenization": True}
                    continue
                try:
                    matcher = self.fresh_native(backend, spec) if side == "native" else self.fresh_mixed(backend, result)
                    row[side] = self.replay(backend, matcher, ids)
                except Exception as error:
                    row[side] = {"accepted": None, "error": f"{type(error).__name__}: {error}"}
            row["pass"] = (bool(ids) and row.get("native_roundtrip") is True
                           and row["native"].get("accepted") is grammar_expected
                           and row["mixed"].get("accepted") is grammar_expected
                           and (semantic_expected is None or semantic_pass is semantic_expected))
            rows.append(row)
        record["witnesses"] = rows
        record["status"] = "PASS" if not native_error and not mixed_error and all(x["pass"] for x in rows) else "FAILED"
        record["seconds"] = time.perf_counter() - start
        return record

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--handles", type=Path, required=True)
    parser.add_argument("--profile", action="append")
    parser.add_argument("--backend", action="append")
    args = parser.parse_args()
    if args.output.exists() or args.handles.exists():
        raise FileExistsError("preflight evidence and handle roots are immutable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.handles.mkdir(parents=True)
    os.environ.update(MIXED_GRAMMAR_DIRECTORY=str(args.handles), MIXED_GRAMMAR_MAX_THREADS="1",
                      MIXED_GRAMMAR_RULE_CACHE="0", MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                      MIXED_GRAMMAR_WORKER_MAX_PROCESSES="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    manifest = load_p5_text_manifest(ROOT / "verification/manifests/nine-model-p5-text-v1.json")
    aliases = args.profile or list(manifest.profiles)
    backends = args.backend or list(P5_BACKENDS)
    before = source_hashes()
    records = []
    for alias in aliases:
        try:
            engine = ProfilePreflight(manifest.by_alias(alias), args.handles)
        except Exception as error:
            for backend in backends:
                for feature, kind in (("F2", "response_format"), ("F3", "tools")):
                    for case in structured_cases(kind, "offline"):
                        if feature == "F2" and case.get("unconstrained"):
                            continue
                        records.append({"profile": alias, "backend": backend, "feature": feature,
                                        "case": case["name"], "status": "FAILED",
                                        "setup_error": f"{type(error).__name__}: {error}"})
            continue
        for backend in backends:
            for feature, kind in (("F2", "response_format"), ("F3", "tools")):
                for case in structured_cases(kind, "offline"):
                    if feature == "F2" and case.get("unconstrained"):
                        continue
                    record = engine.run_case(feature, backend, case)
                    records.append(record)
                    print(alias, backend, feature, case["name"], record["status"], flush=True)
    complete = (len(aliases) == len(manifest.profiles) and set(aliases) == set(manifest.profiles)
                and len(backends) == len(P5_BACKENDS) and set(backends) == set(P5_BACKENDS))
    after = source_hashes()
    failed = [[r["profile"], r["backend"], r["feature"], r["case"]] for r in records if r["status"] != "PASS"]
    report = {"schema": "scheme3-nine-profile-p5-v10-offline-preflight-v1",
              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "offline": True, "real_model_execution": False, "real_cell_substitute": False,
              "new_144_started": False, "profiles": aliases, "backends": backends,
              "complete_nine_profile_selection": complete, "source_file_count": len(before),
              "source_sha256": before,
              "source_unchanged": before == after, "observed_case_backends": len(records),
              "failed_case_backends": failed, "records": records}
    report["selected_pass"] = before == after and not failed
    report["known_limitations"] = known_resource_limitations()
    report["known_limitation_ids"] = [KNOWN_RESOURCE_LIMITATION_ID]
    report["preflight_all_pass"] = False
    report["user_authorized_partial_delivery"] = True
    report["full_support_claimed"] = False
    report["status"] = ("PARTIAL" if report["known_limitations"] else "PASS") if complete and report["selected_pass"] else "INCOMPLETE" if report["selected_pass"] else "FAILED"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": sha256_file(args.output),
                      "status": report["status"], "observed": len(records), "failed": failed}, ensure_ascii=False))
    return 0 if report["selected_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


