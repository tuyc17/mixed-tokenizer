"""Real tiny-weight generation through native and Scheme-3 mixed constraints.

This is deliberately a smoke test, not another grammar feature matrix.  One
case is sampled from each of six supported pools.  Every generated token comes
from an actual local HuggingFace forward pass followed by backend masks and
seeded multinomial sampling.  Native matchers are test oracles only; mixed
matchers provide the mask used for sampling.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LLG_ROOT = ROOT.parent / "llguidance"
sys.path.insert(0, str(ROOT / "src"))

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import TrustedOutputDecoder
from mixed_tokenizer.grammar_build import build_grammar, source_grammar
from mixed_tokenizer.grammar_ir import COMPILE_OPTIONS
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.tiny_model import verify_tiny_model
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

SELECTION_SEED = 20261123
SAMPLING_SEED = 20261124
VOCAB_SIZE = 248320
MAX_TOKENS = 64
PROMPT = "Return a result conforming to the supplied constraint."
CATEGORIES = ("regex", "json_schema", "choice_enum", "lark", "ebnf", "structural_tag")
SOURCE_DIR = ROOT / "artifacts/t03/source-qwen38-27b"
MODEL_DIR = ROOT / "artifacts/t03/tiny-model"
P6_DIR = ROOT / "artifacts/t03/e2e/P6"
ARTIFACT_PATH = P6_DIR / "service/tokenizer/mixed_tokenizer.json"
MAPPING_PATH = P6_DIR / "trusted-bundle/trusted/byte_permutation.json"
PROFILE_PATH = P6_DIR / "service/tokenizer/grammar_profile.json"
CATALOG_PATH = LLG_ROOT / "scheme3/tests/structured_cases.json"
REPORT_PATH = Path(os.environ.get(
    "MIXED_TINY_E2E_REPORT", ROOT / "artifacts/t03/tiny-constrained-e2e/results.json"
))
MULTIPLEOF_REPORT_PATH = Path(os.environ.get(
    "MIXED_MULTIPLEOF_E2E_REPORT",
    ROOT / "artifacts/t03/multipleof-real-forward-e2e/results.json",
))
BRIDGE_PATH = Path(os.environ.get(
    "SCHEME3_TINY_BRIDGE",
    LLG_ROOT.parent / ".offline-llguidance/target/debug/examples/tiny_model_bridge",
))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return getattr(__import__(name), "__version__", "unknown-editable")


def select_cases() -> tuple[dict[str, dict], dict[str, int]]:
    document = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assert sha256(CATALOG_PATH) == "178691af8a0fb4d614c01f8951166ee48c1e9b5b571fcfa57e1648d4955993b7"
    by_category: dict[str, list[dict]] = {}
    for case in document["cases"]:
        by_category.setdefault(case["category"], []).append(case)
    features = {
        "regex": {"literals", "alternation", "classes", "grouping", "repetitions"},
        "json_schema": {"const", "enum", "type", "properties", "required", "additionalProperties", "nesting", "minimum", "maximum"},
        "choice_enum": {"choices"},
        "lark": {"literals", "alternation", "grouping", "nested_rules"},
        "ebnf": {"literal_sequence", "alternation", "grouping", "nested_rules", "start_autodetect"},
        "structural_tag": {"lazy_json"},
    }
    pools = {
        "regex": by_category["regex"],
        "json_schema": by_category["json_schema"] + by_category["json_object"],
        "choice_enum": by_category["choice_enum"],
        "lark": by_category["lark"],
        "ebnf": by_category["ebnf"],
        "structural_tag": by_category["structural_tag"],
    }
    pools = {
        category: [case for case in cases if case["feature"] in features[category]]
        for category, cases in pools.items()
    }
    # Structural smoke cases must have a bounded-practical body after the
    # seeded trigger. Unbounded JSON strings can legitimately dominate every
    # finite random-weight sampling budget without ever reaching a closing quote.
    pools["structural_tag"] = [
        case for case in pools["structural_tag"]
        if all('"string"' not in json.dumps(tag["grammar"])
               for tag in case["source_spec"]["tags"])
    ]
    rng = random.Random(SELECTION_SEED)
    return ({category: rng.choice(pools[category]) for category in CATEGORIES},
            {category: len(pools[category]) for category in CATEGORIES})


def choice_values(case: dict) -> list:
    values = [alternative["const"] for alternative in case["grammar"]["anyOf"]]
    assert len(values) >= 2
    return values


def xgrammar_source(category: str, case: dict):
    if category in {"regex", "lark"}:
        return category, case["grammar"]
    if category == "ebnf":
        return "ebnf", case["source_grammar"]
    if category == "choice_enum":
        if all(isinstance(value, str) for value in choice_values(case)):
            return "choice", choice_values(case)
        # The catalog represents non-string choices as JSON Schema anyOf/const.
        # vLLM's choice frontend accepts strings only; preserve this randomly
        # selected null/"none" case through its native JSON Schema definition.
        return "json_schema", case["grammar"]
    if category == "structural_tag":
        tags = case["source_spec"]["tags"]
        assert all(isinstance(tag["grammar"], dict) for tag in tags)
        return "structural_tag", {
            "triggers": [tag["trigger"] for tag in tags],
            "structures": [
                {"begin": tag["begin"], "schema": tag["grammar"], "end": tag["end"]}
                for tag in tags
            ],
        }
    return "json_schema", case["grammar"]


def _llguidance_grammar_unnormalized(category: str, case: dict) -> str:
    from llguidance import grammar_from

    if category in {"regex", "lark"}:
        return grammar_from(category, case["grammar"])
    if category == "ebnf":
        return grammar_from("ebnf", case["source_grammar"])
    if category == "choice_enum" and all(isinstance(value, str) for value in choice_values(case)):
        return grammar_from("choice", choice_values(case))
    if category == "structural_tag":
        if case["grammar_format"] == "top_level_json":
            return json.dumps(case["grammar"], ensure_ascii=False)
        return grammar_from("lark", case["grammar"])
    return grammar_from("json_schema", json.dumps(case["grammar"], ensure_ascii=False))


def llguidance_grammar(category: str, case: dict) -> str:
    text = _llguidance_grammar_unnormalized(category, case)
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = None
    if isinstance(document, dict) and "grammars" in document:
        return text
    # grammar_from_lark intentionally returns bare Lark. The Rust bridge takes
    # the equivalent explicit serialized TopLevelGrammar at its protocol edge.
    return json.dumps({"grammars": [{"lark_grammar": text}]}, ensure_ascii=False)


def words_to_allowed(words: np.ndarray) -> np.ndarray:
    ids = np.arange(VOCAB_SIZE, dtype=np.uint32)
    return ((words[ids >> 5] >> (ids & 31)) & 1).astype(bool)


def semantic_validation(category: str, case: dict, text: str) -> None:
    if category == "regex":
        import regex
        assert regex.fullmatch(case["grammar"], text), (case["name"], text)
        return
    if category == "structural_tag":
        tag = case["source_spec"]["tags"][0]
        assert tag["begin"] in text and tag["end"] in text, text
        body = text.split(tag["begin"], 1)[1].rsplit(tag["end"], 1)[0]
        import jsonschema
        jsonschema.validate(json.loads(body), tag["grammar"])
        return
    if category in {"json_schema", "choice_enum"}:
        import jsonschema
        jsonschema.validate(json.loads(text), case["grammar"])
        return
    # The independent native matcher consumed every generated ID and accepted
    # the decoded document.  These two simple smoke cases also have exact sets.
    if category == "lark" and case["name"] == "lark/alternation/animal_rule":
        assert text in {"cat", "dog"}
    elif category == "ebnf" and case["name"] == "alternation_0":
        assert text in {"red", "green", "blue"}


class TinyModel:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.manifest = verify_tiny_model(MODEL_DIR)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model, self.loading_info = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.float32, local_files_only=True,
            attn_implementation="eager", output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
            assert not self.loading_info[key], (key, self.loading_info[key])
        self.model.eval()
        self.prompt_ids = self.tokenizer(PROMPT, add_special_tokens=False)["input_ids"]
        assert self.model.config.vocab_size == VOCAB_SIZE
        assert len(self.prompt_ids) + MAX_TOKENS <= self.model.config.max_position_embeddings
        assert self.manifest["seed"] == 20261110
        assert self.manifest["weights_sha256"] == "691254222b131c35f11b36a50d809230a1e2b3ec53a31ad61b4a959deac891f5"
        self.forward_calls = 0
        self.hook_calls = 0
        self.model.register_forward_hook(self._forward_hook)

    def _forward_hook(self, *args):
        self.hook_calls += 1

    def logits(self, generated: list[int]) -> tuple[torch.Tensor, str]:
        ids = torch.tensor([self.prompt_ids + generated], dtype=torch.long)
        previous_hooks = self.hook_calls
        with torch.inference_mode():
            output = self.model(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()
        self.forward_calls += 1
        assert self.hook_calls == previous_hooks + 1
        assert output.shape == (VOCAB_SIZE,) and torch.isfinite(output).all()
        digest = hashlib.sha256(output.numpy().tobytes()).hexdigest()
        return output, digest


class XGrammarCase:
    def __init__(self, category: str, case: dict, temporary: Path):
        import xgrammar as xgr
        from transformers import AutoTokenizer

        self.category, self.case = category, case
        self.mixed = MixedTokenizer.from_file(ARTIFACT_PATH)
        self.permutation = load_trusted_mapping(
            MAPPING_PATH, profile_id=self.mixed.profile_id,
            artifact_digest=self.mixed.artifact_digest,
            permutation_commitment=self.mixed.permutation_commitment,
        )
        tokenizer = AutoTokenizer.from_pretrained(SOURCE_DIR, local_files_only=True)
        self.native_tokenizer = tokenizer
        info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=VOCAB_SIZE)
        kind, source = xgrammar_source(category, case)
        self.kind = kind
        grammar = source_grammar(kind, source, tokenizer_info=info)
        self.native_compiled = xgr.GrammarCompiler(info, **COMPILE_OPTIONS).compile_grammar(grammar)
        self.mixed_compiled = None
        self.handle = None
        self.mixed_error = None
        try:
            built = build_grammar(
                SOURCE_DIR, ARTIFACT_PATH, MAPPING_PATH, PROFILE_PATH,
                kind, source, temporary / category,
            )
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(temporary / category)
            adapter = MixedVllmTokenizer(P6_DIR / "service/tokenizer")
            compiler = MixedGrammarCompiler(adapter, VOCAB_SIZE)
            self.mixed_compiled = compiler.compile_handle(built["handle"])
            self.handle = built["handle"]
        except RuntimeError:
            # Dynamic structural tags are now part of strict XGrammar parity;
            # an unexpected native/build failure must not become native-only PASS.
            raise
        self.mode = "native_mixed" if self.mixed_compiled is not None else "native_only"
        self.xgr = xgr

    def backend(self):
        return XGrammarBackend(self)


class XGrammarBackend:
    def __init__(self, prepared: XGrammarCase):
        self.prepared = prepared
        self.native = prepared.xgr.GrammarMatcher(prepared.native_compiled)
        self.mixed = (
            prepared.xgr.GrammarMatcher(prepared.mixed_compiled)
            if prepared.mixed_compiled is not None else None
        )
        self.last_allowed = None

    def mask(self):
        matchers = (self.native, self.mixed) if self.mixed is not None else (self.native,)
        masks = []
        for matcher in matchers:
            mask = self.prepared.xgr.allocate_token_bitmask(1, VOCAB_SIZE)
            matcher.fill_next_token_bitmask(mask, 0)
            masks.append(mask[0].numpy().view(np.uint32).copy())
        masks_equal = None
        if self.mixed is not None:
            assert np.array_equal(masks[0], masks[1])
            masks_equal = True
        selected = masks[-1]
        allowed = words_to_allowed(selected)
        self.last_allowed = allowed
        return allowed, {"masks_equal": masks_equal, "mask_mode": self.prepared.mode,
                         "allowed_count": int(allowed.sum()),
                         "mask_sha256": hashlib.sha256(selected.tobytes()).hexdigest()}

    def accepting(self) -> bool:
        native = self.native.is_completed()
        if self.mixed is None:
            return native
        mixed = self.mixed.is_completed()
        assert native == mixed
        return mixed

    def consume(self, token_id: int) -> None:
        assert self.native.accept_token(token_id)
        if self.mixed is not None:
            assert self.mixed.accept_token(token_id)

    def decode(self, ids: list[int]) -> str:
        if self.mixed is None:
            return self.prepared.native_tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        mixed_bytes = b"".join(self.prepared.mixed.token_bytes(token_id) for token_id in ids)
        restored = self.prepared.permutation.restore(mixed_bytes)
        decoder = TrustedOutputDecoder(self.prepared.permutation, errors="strict")
        text = decoder.feed_bytes(mixed_bytes, final=True)
        assert text == restored.decode("utf-8")
        return text

    def close(self) -> None:
        pass


class LLGuidanceBackend:
    def __init__(self, grammar_path: Path):
        assert BRIDGE_PATH.is_file(), f"build the Scheme-3 example bridge first: {BRIDGE_PATH}"
        self.process = subprocess.Popen(
            [str(BRIDGE_PATH), "--artifact", str(ARTIFACT_PATH),
             "--mapping", str(MAPPING_PATH), "--source", str(SOURCE_DIR / "tokenizer.json"),
             "--grammar-file", str(grammar_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        ready = self.request({"op": "ready"})
        # Older bridges print readiness unsolicited; accept that protocol too.
        if not ready.get("ready", False):
            raise AssertionError(ready)

    def request(self, value: dict) -> dict:
        assert self.process.stdin and self.process.stdout
        if value["op"] == "ready":
            line = self.process.stdout.readline()
        else:
            self.process.stdin.write(json.dumps(value) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        if not line:
            stderr = self.process.stderr.read() if self.process.stderr else ""
            raise RuntimeError(f"bridge exited {self.process.poll()}: {stderr}")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(response.get("error", response))
        return response

    def mask(self):
        response = self.request({"op": "mask"})
        raw = base64.b64decode(response["mask_base64"])
        words = np.frombuffer(raw, dtype="<u4")
        # TokTrie allocates vocab_size+1 bits: the final internal sentinel is
        # not a model logit. Validate the complete storage mask, then expose
        # exactly the 248320 model positions to the sampler.
        assert len(words) == (VOCAB_SIZE + 1 + 31) // 32
        full_num_set = sum(int(word).bit_count() for word in words)
        assert response["num_set"] == full_num_set
        allowed = words_to_allowed(words[: VOCAB_SIZE // 32])
        assert response["masks_equal"]
        return allowed, {"masks_equal": True, "mask_mode": "native_mixed",
                         "allowed_count": int(allowed.sum()),
                         "storage_words": len(words), "storage_num_set": full_num_set,
                         "mask_sha256": hashlib.sha256(raw).hexdigest()}

    def accepting(self) -> bool:
        response = self.request({"op": "accepting"})
        assert response["accepting"] == response["native_accepting"]
        return response["accepting"]

    def consume(self, token_id: int) -> None:
        self.request({"op": "consume", "id": token_id})

    def decode(self, ids: list[int]) -> str:
        response = self.request({"op": "decode", "ids": ids})
        assert response["trusted_equals_native"]
        restored = base64.b64decode(response["trusted_base64"])
        native = base64.b64decode(response["native_base64"])
        assert restored == native
        return restored.decode("utf-8")

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self.request({"op": "stop"})
            except Exception:
                self.process.kill()
        self.process.wait(timeout=10)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream:
                stream.close()


class GenerationTimeout(Exception):
    pass


def generate(model: TinyModel, backend, category: str, case: dict, seed: int,
             prime_text: str | None = None) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    prime_ids = model.tokenizer(prime_text, add_special_tokens=False)["input_ids"] if prime_text else []
    for token_id in prime_ids:
        backend.consume(token_id)
    ids: list[int] = list(prime_ids)
    sampled_ids: list[int] = []
    steps = []
    initial_forwards = model.forward_calls
    for _ in range(MAX_TOKENS):
        if sampled_ids and backend.accepting():
            text = backend.decode(ids)
            if category != "structural_tag" or (
                case["source_spec"]["tags"][0]["begin"] in text
                and case["source_spec"]["tags"][0]["end"] in text
            ):
                semantic_validation(category, case, text)
                return {
                    "passed": True, "text": text, "generated_token_ids": sampled_ids,
                    "seeded_prefix_text": prime_text,
                    "seeded_prefix_token_ids": prime_ids,
                    "forward_calls": model.forward_calls - initial_forwards,
                    "constraint_interventions": sum(
                        not step["raw_argmax_allowed"] or not step["unconstrained_sample_allowed"]
                        for step in steps
                    ),
                    "steps": steps, "seed": seed,
                }
        allowed, mask_info = backend.mask()
        # Stop is an explicit acceptance policy in this smoke test.  Do not let
        # EOS create an empty document or add control IDs to ordinary text.
        mask_info["allowed_count_with_eos"] = mask_info["allowed_count"]
        allowed[[248046, 248044]] = False
        allowed_count = int(allowed.sum())
        if allowed_count == 0 and category == "structural_tag":
            raise GenerationTimeout(f"only EOS remains before a structural tag: {ids}")
        assert allowed_count > 0, {"case": case["name"], "ids": ids}
        logits, logits_sha256 = model.logits(ids)
        masked = logits.clone()
        mask_tensor = torch.from_numpy(allowed)
        masked[~mask_tensor] = float("-inf")
        assert torch.isfinite(masked[mask_tensor]).all()
        raw_argmax = int(logits.argmax())
        baseline_generator = torch.Generator(device="cpu")
        baseline_generator.set_state(generator.get_state())
        baseline_id = int(torch.multinomial(
            torch.softmax(logits, dim=-1), 1, generator=baseline_generator
        ))
        token_id = int(torch.multinomial(torch.softmax(masked, dim=-1), 1, generator=generator))
        assert allowed[token_id]
        backend.consume(token_id)
        ids.append(token_id)
        sampled_ids.append(token_id)
        steps.append({
            **mask_info, "token_id": token_id, "allowed_count": allowed_count,
            "logits_sha256": logits_sha256,
            "prefix_ids_sha256": hashlib.sha256(json.dumps(ids[:-1]).encode()).hexdigest(),
            "raw_argmax": raw_argmax, "raw_argmax_allowed": bool(allowed[raw_argmax]),
            "unconstrained_sample_id": baseline_id,
            "unconstrained_sample_allowed": bool(allowed[baseline_id]),
        })
    text = backend.decode(ids)
    raise GenerationTimeout(f"no accepted output within {MAX_TOKENS} tokens: {case['name']} {text!r}")


class TinyConstrainedGenerationTest(unittest.TestCase):
    def test_multiple_of_real_forward_native_mixed(self):
        """Explicit decimal multipleOf coverage with full per-step mask checks."""
        torch.set_num_threads(1)
        case = {
            "name": "json_schema/multiple_of/0.3-min-0.3-real-forward",
            "category": "json_schema",
            "grammar": {"type": "number", "multipleOf": 0.3, "minimum": 0.3},
        }
        seed = 20261200
        model = TinyModel()
        serialized = llguidance_grammar("json_schema", case)
        with tempfile.TemporaryDirectory(prefix="multipleof-real-forward-") as temporary:
            grammar_path = Path(temporary) / "grammar.json"
            grammar_path.write_text(serialized, encoding="utf-8")
            backend = LLGuidanceBackend(grammar_path)
            try:
                result = generate(model, backend, "json_schema", case, seed)
            finally:
                backend.close()

        assert result["passed"] is True
        assert result["text"] == "80.1"
        assert result["generated_token_ids"] == [23, 15, 13, 16]
        assert result["forward_calls"] == len(result["steps"]) == 4
        assert result["constraint_interventions"] == 4
        assert all(step["masks_equal"] is True for step in result["steps"])
        assert all(
            step["storage_words"] == (VOCAB_SIZE + 1 + 31) // 32
            for step in result["steps"]
        )
        assert model.forward_calls == model.hook_calls == 4
        verify_tiny_model(MODEL_DIR, expected_weights_sha256=model.manifest["weights_sha256"])
        report = {
            "format": "scheme3-presearch-multipleof-real-forward-v1",
            "scope": "random-weight functional equivalence only; not model-quality evidence",
            "case": case,
            "schema_sha256": hashlib.sha256(canonical_json(case["grammar"])).hexdigest(),
            "serialized_grammar_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            "model": {
                "class": type(model.model).__name__,
                "source_tokenizer_model": model.manifest["source_model"],
                "source_tokenizer_revision": model.manifest["source_revision"],
                "weights_sha256": model.manifest["weights_sha256"],
                "parameter_count": sum(p.numel() for p in model.model.parameters()),
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "vocab_size": VOCAB_SIZE,
            },
            "prompt": PROMPT,
            "prompt_token_ids": model.prompt_ids,
            "execution": {
                "backend": "llguidance",
                "mode": "native_mixed",
                "sampling": "seeded-multinomial",
                "seed": seed,
                "speculative_enabled": False,
                "fast_forward_tokens": False,
                "native_no_forcing": True,
                "full_storage_mask_compared": True,
                "native_mixed_accepting_compared": True,
                "trusted_native_decode_compared": True,
            },
            "driver_sha256": sha256(Path(__file__).resolve()),
            "bridge_sha256": sha256(BRIDGE_PATH),
            "bridge_source_sha256": sha256(LLG_ROOT / "scheme3/examples/tiny_model_bridge.rs"),
            "mixed_artifact_sha256": sha256(ARTIFACT_PATH),
            "run": result,
            "summary": {
                "passed": True,
                "forward_calls": result["forward_calls"],
                "full_mask_comparisons": len(result["steps"]),
                "all_masks_equal": True,
                "constraint_interventions": result["constraint_interventions"],
                "native_mixed_accepting_equal": True,
                "trusted_equals_native": True,
                "schema_valid": True,
                "model_quality_evidence": False,
            },
        }
        MULTIPLEOF_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        MULTIPLEOF_REPORT_PATH.write_bytes(canonical_json(report))
        print(f"REPORT {MULTIPLEOF_REPORT_PATH}", flush=True)

    def test_six_categories_two_backends(self):
        torch.manual_seed(SAMPLING_SEED)
        torch.set_num_threads(1)
        selected, pool_sizes = select_cases()
        active_categories = tuple(filter(None, os.environ.get(
            "MIXED_TINY_E2E_CATEGORIES", ",".join(CATEGORIES)
        ).split(",")))
        assert active_categories and set(active_categories) <= set(CATEGORIES)
        expected_runs = 2 * len(active_categories)
        model = TinyModel()
        report = {
            "format": "tiny-real-forward-constrained-e2e-v1",
            "selection_seed": SELECTION_SEED, "sampling_seed": SAMPLING_SEED,
            "pool_sizes": pool_sizes, "prompt": PROMPT,
            "prompt_token_ids": model.prompt_ids,
            "weights_sha256": model.manifest["weights_sha256"],
            "model_class": type(model.model).__name__,
            "model_loading_info": {
                key: sorted(str(item) for item in model.loading_info[key])
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
            },
            "weight_generation_seed": model.manifest["seed"],
            "parameter_count": sum(p.numel() for p in model.model.parameters()),
            "catalog_sha256": sha256(CATALOG_PATH),
            "bridge_sha256": sha256(BRIDGE_PATH),
            "bridge_source_sha256": sha256(LLG_ROOT / "scheme3/examples/tiny_model_bridge.rs"),
            "versions": {
                "python": sys.version.split()[0], "torch": torch.__version__,
                "transformers": package_version("transformers"),
                "xgrammar": package_version("xgrammar"),
                "llguidance": package_version("llguidance"),
            },
            "execution_provenance": {
                "xgrammar": "current patched Python/native checkout; mask and consume in process",
                "llguidance": "current Rust workspace llguidance 1.9.1 + llguidance_scheme3 0.1.0 via tiny_model_bridge",
                "llguidance_python_role": "installed 1.7.6 used only to serialize frontend grammars; never for mask/consume",
            },
            "selected_cases": {category: selected[category]["name"] for category in CATEGORIES},
            "active_categories": list(active_categories),
            "runs": [], "attempt_failures": [],
        }
        with tempfile.TemporaryDirectory(prefix="tiny-constrained-e2e-") as temporary:
            temporary_path = Path(temporary)
            for category_index, category in enumerate(CATEGORIES):
                if category not in active_categories:
                    continue
                case = selected[category]
                xg_case = XGrammarCase(category, case, temporary_path)
                grammar_path = temporary_path / f"{category}-llguidance.json"
                grammar_path.write_text(llguidance_grammar(category, case), encoding="utf-8")
                for backend_name in ("xgrammar", "llguidance"):
                    passed = None
                    for attempt in range(8 if category == "structural_tag" else 3):
                        seed = SAMPLING_SEED + category_index * 1000 + attempt
                        backend = xg_case.backend() if backend_name == "xgrammar" else LLGuidanceBackend(grammar_path)
                        try:
                            result = generate(
                                model, backend, category, case, seed,
                                prime_text=(case["source_spec"]["tags"][0]["begin"]
                                            if category == "structural_tag" else None),
                            )
                            result.update({
                                "category": category, "case": case["name"],
                                "backend": backend_name, "attempt": attempt,
                                "effective_frontend": xg_case.kind,
                                "execution_mode": xg_case.mode if backend_name == "xgrammar" else "native_mixed",
                                "mixed_capability_error": xg_case.mixed_error if backend_name == "xgrammar" else None,
                                "mixed_grammar_handle": xg_case.handle if backend_name == "xgrammar" else None,
                            })
                            passed = result
                            break
                        except GenerationTimeout as error:
                            report["attempt_failures"].append({
                                "category": category, "backend": backend_name,
                                "attempt": attempt, "seed": seed, "error": str(error),
                            })
                        finally:
                            backend.close()
                    if passed is None:
                        self.fail(f"{backend_name}/{category} exhausted attempts: {report['attempt_failures'][-1]}")
                    report["runs"].append(passed)
                    print(f"PASS {backend_name:10s} {category:15s} {case['name']}: {passed['text']!r} "
                          f"tokens={len(passed['generated_token_ids'])} forwards={passed['forward_calls']}", flush=True)
        assert len(report["runs"]) == expected_runs
        assert all(run["forward_calls"] == len(run["generated_token_ids"]) > 0 for run in report["runs"])
        assert all(step["masks_equal"] is not False for run in report["runs"] for step in run["steps"])
        assert all(
            step["masks_equal"]
            for run in report["runs"] if run["execution_mode"] == "native_mixed"
            for step in run["steps"]
        )
        native_only = [run for run in report["runs"] if run["execution_mode"] == "native_only"]
        assert not native_only
        assert model.forward_calls == model.hook_calls
        assert sum(run["constraint_interventions"] for run in report["runs"]) > 0
        verify_tiny_model(MODEL_DIR, expected_weights_sha256=model.manifest["weights_sha256"])
        report["summary"] = {
            "passed": len(report["runs"]), "expected": expected_runs,
            "total_forward_calls": model.forward_calls,
            "successful_run_forward_calls": sum(run["forward_calls"] for run in report["runs"]),
            "failed_attempts": len(report["attempt_failures"]),
            "native_mixed_runs": sum(run["execution_mode"] == "native_mixed" for run in report["runs"]),
            "native_only_runs": len(native_only),
            "total_constraint_interventions": sum(run["constraint_interventions"] for run in report["runs"]),
            "note": "random-weight execution-path evidence, not model-quality evidence",
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_bytes(canonical_json(report))
        print(f"REPORT {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
