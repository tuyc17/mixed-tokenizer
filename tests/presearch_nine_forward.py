"""Nine-profile real-forward functional matrix for Scheme 3.

This is a deliberately small functional test, not a model-quality or serving
benchmark. Every step runs the same one-layer Qwen3_5ForCausalLM full-attention
backbone over the complete prompt and generated IDs. Native matchers are test
oracles; mixed masks drive selection. No speculative decoding, fast-forwarding,
or trained/source-model weights are used.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
import traceback
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.bytelevel import decode_vocab_spelling
from mixed_tokenizer.grammar_build import (
    reference_tokenizer_info,
    source_grammar,
)
from mixed_tokenizer.grammar_ir import COMPILE_OPTIONS
from mixed_tokenizer.grammar_options import normalize_frontend_options
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.tiny_model import build_tiny_model, verify_tiny_model

BASE = ROOT / "artifacts/presearch-nine-v2"
MATERIALS = ROOT.parent / "model-materials"
BRIDGE = ROOT.parent / "llguidance/target/debug/examples/tiny_model_bridge"
PROMPT = "Return exactly one result conforming to the supplied constraint."
WEIGHT_SEED = 20261125
SAMPLING_SEED = 20261126
MAX_TOKENS = 64

JSON_ANSWER = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["answer"],
    "additionalProperties": False,
}
MULTIPLE_OF = {"type": "number", "multipleOf": 0.3, "minimum": 0.3}
STRUCT_TAG = {
    "required_structure": True,
    "text_regex": "(?:)",
    "triggers": ["<result>"],
    "structures": [
        {
            "begin": "<result>",
            "schema": {
                "x-guidance": {
                    "whitespace_flexible": False,
                    "item_separator": ",",
                    "key_separator": ":",
                },
                "type": "object",
                "properties": {
                    "value": {"type": "integer", "minimum": 0, "maximum": 9}
                },
                "required": ["value"],
                "additionalProperties": False,
            },
            "end": "</result>",
        }
    ],
}
CASES = (
    {
        "name": "xgrammar-json-answer",
        "backend": "xgrammar",
        "kind": "json_schema",
        "source": JSON_ANSWER,
    },
    {
        "name": "llguidance-multipleof",
        "backend": "llguidance",
        "kind": "json_schema",
        "source": MULTIPLE_OF,
        "grammar": "multipleof",
        "replay": True,
    },
    {
        "name": "llguidance-structtag",
        "backend": "llguidance",
        "kind": "structural_tag",
        "source": STRUCT_TAG,
        "grammar": "structtag-compact",
    },
)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown-editable"


def words_to_allowed(words: np.ndarray, vocab_size: int) -> np.ndarray:
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    if bits.size < vocab_size:
        raise AssertionError("bitmask is shorter than the model vocabulary")
    return bits[:vocab_size].astype(bool)


def native_bytes(reference, token_id: int) -> bytes:
    if token_id in reference.vocab:
        return reference.vocab[token_id]
    for entry in reference.tokenizer["added_tokens"]:
        if entry["id"] == token_id:
            return entry["content"].encode("utf-8")
    raise AssertionError(f"selected padding/unknown token ID {token_id}")


def validate_output(case: dict, raw: bytes) -> str:
    text = raw.decode("utf-8", errors="strict")
    if case["name"] == "xgrammar-json-answer":
        value = json.loads(text)
        assert set(value) == {"answer"} and value["answer"] in {"yes", "no"}
    elif case["name"] == "llguidance-multipleof":
        value = Decimal(text)
        quantum = Decimal("0.3")
        assert value >= quantum
        assert value / quantum == (value / quantum).to_integral_value()
    else:
        matched = re.fullmatch(r"<result>(.*)</result>", text, flags=re.DOTALL)
        assert matched is not None
        value = json.loads(matched.group(1))
        assert set(value) == {"value"}
        assert type(value["value"]) is int and 0 <= value["value"] <= 9
    return text


def prepare_grammar_files() -> None:
    target = BASE / "grammars"
    target.mkdir(parents=True, exist_ok=True)
    for case in CASES[1:]:
        options = normalize_frontend_options(case["kind"], None)
        serialized = serialize_llguidance_grammar(case["kind"], case["source"], options)
        (target / f"{case['grammar']}.json").write_text(serialized, encoding="utf-8")


def hf_prompt_ids(reference, mixed, permutation) -> tuple[list[int], list[int]]:
    from tokenizers import Tokenizer

    native = Tokenizer.from_str(reference.effective_tokenizer_json.decode("utf-8"))
    native_ids = native.encode(PROMPT, add_special_tokens=False).ids
    added = {
        entry["content"]: entry["id"] for entry in reference.tokenizer["added_tokens"]
    }
    pattern = None
    if added:
        pattern = re.compile(
            "("
            + "|".join(re.escape(item) for item in sorted(added, key=len, reverse=True))
            + ")"
        )

    def normalize(text: str) -> str:
        if native.normalizer is None:
            return text
        return native.normalizer.normalize_str(text)

    mixed_ids: list[int] = []
    for piece in pattern.split(PROMPT) if pattern else [PROMPT]:
        if not piece:
            continue
        if piece in added:
            mixed_ids.append(mixed.accept_added_id(added[piece]))
            continue
        for spelling, _ in native.pre_tokenizer.pre_tokenize_str(normalize(piece)):
            raw = decode_vocab_spelling(spelling)
            mixed_ids.extend(mixed.encode_segment(permutation.apply(raw)))
    assert mixed_ids == native_ids
    return native_ids, mixed_ids


def ensure_tiny_pair(reference, root: Path) -> tuple[dict, dict]:
    manifests = []
    for label in ("native", "mixed"):
        directory = root / f"tiny-{label}"
        if not directory.exists():
            build_tiny_model(reference, directory, seed=WEIGHT_SEED)
        manifest = verify_tiny_model(directory)
        assert manifest["format"] == "qwen-native-vocab-random-attention-v1"
        assert manifest["profile_name"] == reference.profile_name
        assert manifest["source_revision"] == reference.source["revision"]
        assert manifest["model_vocab_size"] == reference.vocab_size
        assert manifest["stop_token_ids"] == list(reference.stop_token_ids)
        manifests.append(manifest)
    assert manifests[0]["weights_sha256"] == manifests[1]["weights_sha256"]
    for filename in ("config.json", "generation_config.json", "model.safetensors"):
        assert (root / "tiny-native" / filename).read_bytes() == (
            root / "tiny-mixed" / filename
        ).read_bytes()
    return manifests[0], manifests[1]


class TinyModel:
    def __init__(self, directory: Path):
        from transformers import AutoModelForCausalLM

        self.directory = directory
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, attn_implementation="eager"
        )
        assert type(self.model).__name__ == "Qwen3_5ForCausalLM"
        assert self.model.config.num_hidden_layers == 1
        assert self.model.config.layer_types == ["full_attention"]
        assert self.model.dtype == torch.float32
        self.vocab_size = self.model.config.vocab_size
        self.model.eval()
        self.captured = None
        self.forward_calls = 0

        def capture(_module, _inputs, output):
            self.captured = output

        self.hook = self.model.lm_head.register_forward_hook(capture)

    def forward(self, ids: list[int]) -> np.ndarray:
        self.captured = None
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.inference_mode():
            self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
        assert self.captured is not None
        assert self.captured.shape == (1, len(ids), self.vocab_size)
        logits = self.captured[0, -1, :].detach().cpu().numpy().copy()
        assert logits.shape == (self.vocab_size,) and np.isfinite(logits).all()
        self.forward_calls += 1
        return logits

    def close(self):
        self.hook.remove()


class RegistryTokenizer:
    """Test-only profile registry; no serving BOS/pad metadata is invented."""

    def __init__(self, mixed: MixedTokenizer, directory: Path):
        self.mixed = mixed
        self.deployment_directory = directory


class XGrammarBackend:
    def __init__(self, context, case: dict, compiled):
        import xgrammar as xgr

        self.native = xgr.GrammarMatcher(compiled[0])
        self.mixed = xgr.GrammarMatcher(compiled[1])
        self.vocab_size = context.reference.vocab_size

    def mask(self):
        masks = []
        for matcher in (self.native, self.mixed):
            import xgrammar as xgr

            mask = xgr.allocate_token_bitmask(1, self.vocab_size)
            matcher.fill_next_token_bitmask(mask, 0)
            masks.append(mask[0].numpy().view(np.uint32).copy())
        return masks[0], masks[1], {"prepared_artifact": True}

    def consume(self, token_id: int):
        assert self.native.accept_token(token_id)
        assert self.mixed.accept_token(token_id)

    def accepting(self):
        return self.native.is_completed(), self.mixed.is_completed()

    def close(self):
        pass


class LLGuidanceBackend:
    def __init__(self, context, case: dict):
        self.context = context
        root = context.root
        build = json.loads((root / f"{case['grammar']}-build.json").read_text())
        command = [
            str(BRIDGE),
            "--artifact",
            str(root / "bundle/runtime/mixed_tokenizer.json"),
            "--mapping",
            str(root / "bundle/trusted/byte_permutation.json"),
            "--source",
            str(context.native_source_path),
            "--grammar-file",
            str(BASE / "grammars" / f"{case['grammar']}.json"),
            "--prepared",
            build["path"],
        ]
        if context.reference.native_tiktoken_model is not None:
            command.extend(
                ["--tiktoken-model", str(context.source_dir / "tiktoken.model")]
            )
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        ready = self._read()
        assert ready["ready"] and ready["prepared"]
        assert ready["vocab_size"] == context.reference.vocab_size
        self.ready = ready

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            self.process.wait(timeout=30)
            raise AssertionError(
                f"bridge exited {self.process.returncode}: {self.process.stderr.read()}"
            )
        response = json.loads(line)
        if not response.get("ok"):
            raise AssertionError(response)
        return response

    def request(self, value: dict):
        self.process.stdin.write(json.dumps(value) + "\n")
        self.process.stdin.flush()
        return self._read()

    def mask(self):
        response = self.request({"op": "mask"})
        native = np.frombuffer(
            base64.b64decode(response["native_mask_base64"]), dtype="<u4"
        ).copy()
        mixed = np.frombuffer(
            base64.b64decode(response["mask_base64"]), dtype="<u4"
        ).copy()
        assert response["masks_equal"] and np.array_equal(native, mixed)
        return (
            native,
            mixed,
            {
                "prepared_artifact": True,
                "bridge_vocab_size": self.ready["vocab_size"],
            },
        )

    def consume(self, token_id: int):
        response = self.request({"op": "consume", "id": token_id})
        assert response["native_consumed"] and response["mixed_consumed"]
        for name in ("native", "mixed"):
            assert response[name]["error"] is None, (token_id, response)
        assert response["native"]["stopped"] == response["mixed"]["stopped"], (
            token_id,
            response,
        )

    def accepting(self):
        response = self.request({"op": "accepting"})
        return response["native_accepting"], response["accepting"]

    def close(self):
        if self.process.poll() is not None:
            return
        try:
            self.request({"op": "stop"})
            self.process.stdin.close()
            self.process.wait(timeout=30)
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=30)
        assert self.process.returncode == 0, self.process.stderr.read()


class ProfileContext:
    def __init__(self, name: str):
        self.name = name
        self.profile = PROFILES[name]
        self.root = BASE / name
        self.source_dir = MATERIALS / self.profile.material_dir
        self.reference = load_reference(self.source_dir, self.profile)
        self.mixed = MixedTokenizer.from_file(
            self.root / "bundle/runtime/mixed_tokenizer.json"
        )
        self.permutation = load_trusted_mapping(
            self.root / "bundle/trusted/byte_permutation.json",
            profile_id=self.mixed.profile_id,
            artifact_digest=self.mixed.artifact_digest,
            permutation_commitment=self.mixed.permutation_commitment,
        )
        self.native_source_path = self.root / (
            "native-effective-tiktoken.json"
            if self.reference.native_tiktoken_model is not None
            else "native-effective-tokenizer.json"
        )
        if self.reference.native_tiktoken_model is not None:
            self.native_prompt_ids = None
            self.mixed_prompt_ids = None
        else:
            self.native_prompt_ids, self.mixed_prompt_ids = hf_prompt_ids(
                self.reference, self.mixed, self.permutation
            )
        self.xgrammar_compiled = None

    def prepare_kimi_prompt(self):
        backend = LLGuidanceBackend(self, CASES[1])
        try:
            from mixed_tokenizer.tiktoken_native import native_tiktoken_encoding

            oracle = native_tiktoken_encoding(self.reference)
            expected = oracle.encode_ordinary(PROMPT)
            response = backend.request({"op": "tokenize", "text": PROMPT})
            assert response["native_ids"] == expected
            assert response["mixed_ids"] == expected and response["ids_equal"]
            assert response["restored_equal"]
            self.native_prompt_ids = response["native_ids"]
            self.mixed_prompt_ids = response["mixed_ids"]
        finally:
            backend.close()

    def prepare_xgrammar(self):
        import xgrammar as xgr

        info = reference_tokenizer_info(self.reference, xgr)
        grammar = source_grammar("json_schema", JSON_ANSWER, tokenizer_info=info)
        native = xgr.GrammarCompiler(info, **COMPILE_OPTIONS).compile_grammar(grammar)
        registry = self.root / "xgrammar-final-v2/registry"
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(
            self.root / "xgrammar-final-v2/json-answer"
        )
        adapter = RegistryTokenizer(self.mixed, registry)
        compiler = MixedGrammarCompiler(adapter, self.reference.vocab_size)
        handle = json.loads((self.root / "xgrammar-final-v2-build.json").read_text())[
            "handle"
        ]
        mixed = compiler.compile_handle(handle)
        self.xgrammar_compiled = (native, mixed)

    def backend(self, case: dict):
        if case["backend"] == "xgrammar":
            return XGrammarBackend(self, case, self.xgrammar_compiled)
        return LLGuidanceBackend(self, case)


def sample_seed(profile_index: int, case_index: int) -> int:
    return SAMPLING_SEED + profile_index * 100 + case_index


def run_generation(
    context: ProfileContext,
    native_model: TinyModel,
    mixed_model: TinyModel,
    case: dict,
    mode: str,
    seed: int,
) -> dict:
    backend = context.backend(case)
    generated: list[int] = []
    steps = []
    rng = np.random.default_rng(seed) if mode != "greedy" else None
    selectable = np.zeros(context.reference.vocab_size, dtype=bool)
    for token_id in context.reference.vocab:
        if token_id not in context.reference.stop_token_ids:
            selectable[token_id] = True
    native_start = native_model.forward_calls
    mixed_start = mixed_model.forward_calls
    started = time.perf_counter()
    try:
        for step_index in range(MAX_TOKENS + 1):
            native_accepting, mixed_accepting = backend.accepting()
            assert native_accepting == mixed_accepting
            if native_accepting:
                break
            if step_index >= MAX_TOKENS:
                partial = b"".join(
                    native_bytes(context.reference, item) for item in generated
                )
                raise AssertionError(
                    f"generation did not become accepting; ids={generated}; bytes={partial!r}"
                )
            native_logits = native_model.forward(context.native_prompt_ids + generated)
            mixed_logits = mixed_model.forward(context.mixed_prompt_ids + generated)
            assert np.array_equal(native_logits, mixed_logits)
            native_mask, mixed_mask, metadata = backend.mask()
            assert native_mask.shape == mixed_mask.shape
            assert native_mask.nbytes * 8 >= context.reference.vocab_size
            assert np.array_equal(native_mask, mixed_mask)
            allowed = words_to_allowed(mixed_mask, context.reference.vocab_size)
            choices = allowed & selectable
            assert choices.any(), "mask has no ordinary non-stop token"
            if mode == "greedy":
                token_id = int(np.argmax(np.where(choices, native_logits, -np.inf)))
            else:
                peak = native_logits[choices].max()
                weights = np.where(choices, np.exp(native_logits - peak), 0.0)
                weights /= weights.sum()
                token_id = int(rng.choice(context.reference.vocab_size, p=weights))
            assert choices[token_id]
            original = native_bytes(context.reference, token_id)
            observed = context.mixed.token_bytes(token_id)
            assert context.permutation.restore(observed) == original
            backend.consume(token_id)
            generated.append(token_id)
            steps.append(
                {
                    "step": step_index,
                    "token_id": token_id,
                    "native_mask_sha256": sha256_bytes(native_mask.tobytes()),
                    "mixed_mask_sha256": sha256_bytes(mixed_mask.tobytes()),
                    "native_logits_sha256": sha256_bytes(native_logits.tobytes()),
                    "mixed_logits_sha256": sha256_bytes(mixed_logits.tobytes()),
                    "mask_words": int(mixed_mask.size),
                    "complete_vocab_bits_compared": context.reference.vocab_size,
                    "masks_equal": True,
                    "logits_equal": True,
                    "allowed_count": int(allowed.sum()),
                    "selectable_count": int(choices.sum()),
                    "restored_token_base64": base64.b64encode(original).decode(),
                    **metadata,
                }
            )
        else:
            raise AssertionError("acceptance loop exhausted")
        native_accepting, mixed_accepting = backend.accepting()
        assert native_accepting and mixed_accepting
        restored = b"".join(native_bytes(context.reference, item) for item in generated)
        mixed_restored = context.permutation.restore(
            b"".join(context.mixed.token_bytes(item) for item in generated)
        )
        assert restored == mixed_restored
        text = validate_output(case, restored)
        terminal_probe = None
        if isinstance(backend, LLGuidanceBackend):
            native_mask, mixed_mask, _ = backend.mask()
            terminal_eos = context.reference.control_ids["tokenizer_eos"][0]
            state = backend.request({"op": "state"})
            assert state["native"]["stopped"] == state["mixed"]["stopped"]
            assert state["native"]["error"] is None
            assert state["mixed"]["error"] is None
            if state["native"]["stopped"]:
                # Stock Matcher.consume_token rejects every ID in this state.
                # The request wrapper accepts EOS without advancing the matcher;
                # its terminated/rollback contract is covered by the vLLM tests.
                terminal = state | {"direct_consume": False}
            else:
                consumed = backend.request({"op": "consume", "id": terminal_eos})
                assert consumed["native_consumed"] and consumed["mixed_consumed"]
                assert consumed["native"]["stopped"] and consumed["mixed"]["stopped"]
                assert consumed["native"]["error"] is None
                assert consumed["mixed"]["error"] is None
                terminal = consumed | {"direct_consume": True}
            terminal_probe = {
                "token_id": terminal_eos,
                "native_mask_sha256": sha256_bytes(native_mask.tobytes()),
                "mixed_mask_sha256": sha256_bytes(mixed_mask.tobytes()),
                "complete_vocab_bits_compared": context.reference.vocab_size,
                "masks_equal": True,
                "native": terminal["native"],
                "mixed": terminal["mixed"],
                "direct_consume": terminal["direct_consume"],
            }
        return {
            "status": "PASS",
            "case": case["name"],
            "backend": case["backend"],
            "mode": mode,
            "sampling_seed": seed if mode != "greedy" else None,
            "prompt": PROMPT,
            "native_prompt_token_ids": context.native_prompt_ids,
            "mixed_prompt_token_ids": context.mixed_prompt_ids,
            "prompt_ids_equal": context.native_prompt_ids == context.mixed_prompt_ids,
            "token_ids": generated,
            "restored_text": text,
            "restored_sha256": sha256_bytes(restored),
            "native_matcher_accepting": native_accepting,
            "mixed_matcher_accepting": mixed_accepting,
            "restored_text_equal": True,
            "terminal_eos_probe": terminal_probe,
            "model_forward_calls": {
                "native": native_model.forward_calls - native_start,
                "mixed": mixed_model.forward_calls - mixed_start,
            },
            "complete_prompt_forward_every_step": True,
            "speculative_decoding": False,
            "token_fast_forward": False,
            "seconds": time.perf_counter() - started,
            "steps": steps,
        }
    finally:
        backend.close()


def run_profile(name: str, profile_index: int) -> dict:
    context = ProfileContext(name)
    native_manifest, mixed_manifest = ensure_tiny_pair(context.reference, context.root)
    if context.native_prompt_ids is None:
        context.prepare_kimi_prompt()
    context.prepare_xgrammar()
    native_model = TinyModel(context.root / "tiny-native")
    mixed_model = TinyModel(context.root / "tiny-mixed")
    try:
        runs = []
        for case_index, case in enumerate(CASES):
            seed = sample_seed(profile_index, case_index)
            for mode in ("greedy", "sample"):
                result = run_generation(
                    context, native_model, mixed_model, case, mode, seed
                )
                runs.append(result)
                print(
                    json.dumps(
                        {
                            "profile": name,
                            "case": case["name"],
                            "mode": mode,
                            "tokens": len(result["token_ids"]),
                            "text": result["restored_text"],
                            "status": "PASS",
                        }
                    ),
                    flush=True,
                )
            if case.get("replay"):
                replay = run_generation(
                    context, native_model, mixed_model, case, "sample-replay", seed
                )
                sampled = runs[-1]
                assert replay["token_ids"] == sampled["token_ids"]
                assert [row["mixed_mask_sha256"] for row in replay["steps"]] == [
                    row["mixed_mask_sha256"] for row in sampled["steps"]
                ]
                replay["replay_of"] = "sample"
                replay["replay_token_ids_equal"] = True
                replay["replay_masks_equal"] = True
                runs.append(replay)
        return {
            "status": "PASS",
            "profile": name,
            "source": context.reference.source,
            "vocab_size": context.reference.vocab_size,
            "ordinary_token_count": len(context.reference.vocab),
            "stop_token_ids": list(context.reference.stop_token_ids),
            "control_ids": context.reference.control_ids,
            "artifact_sha256": context.mixed.artifact_digest,
            "model": {
                "class": "Qwen3_5ForCausalLM",
                "layers": 1,
                "layer_types": ["full_attention"],
                "hidden_size": 32,
                "weight_seed": WEIGHT_SEED,
                "native_weights_sha256": native_manifest["weights_sha256"],
                "mixed_weights_sha256": mixed_manifest["weights_sha256"],
                "identical_weight_bytes": True,
                "parameter_count": native_manifest["parameter_count"],
            },
            "runs": runs,
            "totals": {
                "runs": len(runs),
                "generation_steps": sum(len(run["steps"]) for run in runs),
                "forward_calls": sum(
                    sum(run["model_forward_calls"].values()) for run in runs
                ),
                "complete_mask_comparisons": sum(
                    len(run["steps"]) + (run["terminal_eos_probe"] is not None)
                    for run in runs
                ),
            },
        }
    finally:
        native_model.close()
        mixed_model.close()
        del native_model, mixed_model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", help="comma-separated profile allowlist")
    parser.add_argument("--report-name", default="forward-results.json")
    args = parser.parse_args()
    selected = list(PROFILES)
    if args.profiles:
        selected = args.profiles.split(",")
        assert set(selected) <= set(PROFILES)
    prepare_grammar_files()
    reports = []
    for name in selected:
        index = list(PROFILES).index(name)
        try:
            report = run_profile(name, index)
        except Exception as error:  # noqa: BLE001 - isolate each profile's FAIL report.
            report = {
                "status": "FAIL",
                "profile": name,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
            print(json.dumps(report), flush=True)
        (BASE / name / args.report_name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        reports.append(report)
    summary = {
        "status": "PASS" if all(row["status"] == "PASS" for row in reports) else "FAIL",
        "scope": "one-layer random-weight full-attention functional equivalence only",
        "not_validated": [
            "source model architectures",
            "trained model quality",
            "distributed serving",
            "AVX2 or production kernels",
            "speculative decoding",
            "production rollout",
        ],
        "versions": {
            name: package_version(name)
            for name in ("torch", "transformers", "xgrammar", "llguidance", "tiktoken")
        },
        "profiles": [
            {
                "profile": row["profile"],
                "status": row["status"],
                "totals": row.get("totals"),
                "error": row.get("error"),
            }
            for row in reports
        ],
    }
    summary_path = BASE / args.report_name.replace(".json", "-summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
