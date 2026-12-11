"""Offline stock-vLLM native Kimi TikToken adapter verification.

The pinned repository tokenizers are oracles only.  The implementation under
test is vllm.tokenizers.kimi_tiktoken; no mixed-tokenizer byte mapping, mock,
HTTP route, model server, or download is used.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["MIXED_GRAMMAR_REFERENCE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
VLLM_ROOT = WORKSPACE / "vllm"
MATERIALS = WORKSPACE / "model-materials"
sys.path.insert(0, str(VLLM_ROOT))

import llguidance
import tiktoken
import xgrammar as xgr
from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import bytes_to_unicode

from vllm.tokenizers.kimi_tiktoken import (
    MERGEABLE_COUNT,
    MODEL_VOCAB_SIZE,
    KimiTikTokenTokenizer,
    _added_tokens,
    _config_token,
    _parse_tiktoken_model,
    is_kimi_tiktoken_config,
)
from vllm.tokenizers.registry import (
    TokenizerRegistry,
    _VLLM_TOKENIZERS,
    get_tokenizer,
)
from vllm.v1.structured_output.backend_guidance import GuidanceBackend

SOURCES = {
    "kimi-k26": MATERIALS / "Kimi-K2.6",
    "kimi-k3": MATERIALS / "Kimi-K3",
}
EXPECTED_REVISIONS = {
    "kimi-k26": "7eb5002f6aadc958aed6a9177b7ed26bb94011bb",
    "kimi-k3": "c7945ea0e737dcaddd22c68ddb7639b1407c081c",
}
TEXTS = (
    "ordinary ASCII contractions: Kimi's we're they'll 1234567890",
    "中文分词、汉字与标点；第二行\n包含制表符\t和回车\r\n。",
    "emoji 😀🚀🧪 and accents Café naïve résumé",
    "controls:\x00\x01\t\n\r and trailing spaces   ",
    "[BOS] [EOS] <|im_end|> <|open|> <think> </think> [PAD] [UNK]",
)
CHAT_MESSAGES = [
    {"role": "system", "content": "Answer exactly. 系统 😀"},
    {"role": "user", "content": "Literal markers [EOS] <|im_end|> <think> stay data."},
    {
        "role": "assistant",
        "content": "先前回答",
        "reasoning_content": "简短思考 😀",
    },
    {"role": "user", "content": 'Return {"value": 1} without markdown.'},
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RealNativeKimiTests(unittest.TestCase):
    """Full-vocabulary parity and native grammar bindings for both pins."""

    @classmethod
    def setUpClass(cls):
        cls.reference = {}
        cls.native = {}
        cls.manifests = {}
        for profile, source in SOURCES.items():
            manifest = json.loads((source / "material_manifest.json").read_text())
            cls.manifests[profile] = manifest
            if manifest["resolved_revision"] != EXPECTED_REVISIONS[profile]:
                raise RuntimeError(f"unexpected pinned revision for {profile}")
            for entry in manifest["files"]:
                path = source / entry["path"]
                if not path.is_file() or sha256(path) != entry["sha256"]:
                    raise RuntimeError(f"pinned material hash mismatch: {path}")
            cls.reference[profile] = AutoTokenizer.from_pretrained(
                source,
                trust_remote_code=True,
                local_files_only=True,
            )
            cls.native[profile] = KimiTikTokenTokenizer.from_pretrained(
                source,
                trust_remote_code=True,
                local_files_only=True,
            )

    def test_01_full_native_token_bytes_and_vocab_are_not_mixed_substitutes(self):
        for profile, native in self.native.items():
            reference = self.reference[profile]
            with self.subTest(profile=profile):
                self.assertIsInstance(reference.model, tiktoken.Encoding)
                self.assertIsInstance(native.tokenizer, tiktoken.Encoding)
                self.assertFalse(hasattr(native, "mixed"))
                self.assertEqual(len(native.native_token_bytes), MODEL_VOCAB_SIZE)
                self.assertEqual(
                    native.native_token_bytes,
                    tuple(
                        reference.model.decode_single_token_bytes(token_id)
                        for token_id in range(MODEL_VOCAB_SIZE)
                    ),
                )
                self.assertEqual(native.get_vocab(), reference.get_vocab())
                self.assertEqual(native.vocab_size, reference.vocab_size)
                self.assertEqual(len(native), len(reference))
                self.assertEqual(native.max_token_id, MODEL_VOCAB_SIZE - 1)
                self.assertEqual(
                    native.native_special_token_ids,
                    tuple(range(MERGEABLE_COUNT, MODEL_VOCAB_SIZE)),
                )
                byte_encoder = bytes_to_unicode()
                for token_id in (0, 1, 127, 128, 255, 256, 163583, 163584, 163839):
                    expected = "".join(
                        byte_encoder[byte]
                        for byte in reference.model.decode_single_token_bytes(token_id)
                    )
                    self.assertEqual(native.convert_ids_to_tokens([token_id]), [expected])

    def test_02_special_sets_roles_and_reserved_roundtrip_match(self):
        for profile, native in self.native.items():
            reference = self.reference[profile]
            with self.subTest(profile=profile):
                self.assertEqual(set(native.all_special_ids), set(reference.all_special_ids))
                self.assertEqual(
                    dict(zip(native.all_special_ids, native.all_special_tokens)),
                    dict(zip(reference.all_special_ids, reference.all_special_tokens)),
                )
                self.assertEqual(native.get_added_vocab(), reference.get_added_vocab())
                for role in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
                    self.assertEqual(getattr(native, role), getattr(reference, role))
                reserved = list(range(MERGEABLE_COUNT, MODEL_VOCAB_SIZE))
                rendered = native.decode(reserved)
                self.assertEqual(native.encode(rendered), reserved)
                self.assertEqual(native.convert_tokens_to_ids("not-a-native-token"), native.unk_token_id)
                self.assertEqual(native.num_special_tokens_to_add(), 0)

    def test_03_real_encode_decode_and_literal_special_policy_match(self):
        for profile, native in self.native.items():
            reference = self.reference[profile]
            for text in TEXTS:
                with self.subTest(profile=profile, text=text[:32]):
                    expected = reference.encode(text, add_special_tokens=False)
                    actual = native.encode(text, add_special_tokens=False)
                    self.assertEqual(actual, expected)
                    self.assertEqual(native.decode(actual), reference.decode(expected))
                    self.assertEqual(native.decode(actual), text)
                    self.assertEqual(
                        native.decode(actual, skip_special_tokens=True),
                        reference.decode(expected, skip_special_tokens=True),
                    )
                    literal_expected = reference.encode(text, allow_special_tokens=False)
                    literal_actual = native.encode(text, allow_special_tokens=False)
                    self.assertEqual(literal_actual, literal_expected)
                    self.assertEqual(native.decode(literal_actual), text)
                    self.assertNotIn(
                        native.eos_token_id,
                        native.encode("[EOS]", allow_special_tokens=False),
                    )

    def test_04_batch_call_truncation_and_conversion_contracts(self):
        for profile, native in self.native.items():
            reference = self.reference[profile]
            with self.subTest(profile=profile):
                texts = ["first 😀", "第二", "[EOS]"]
                expected = [reference.encode(text, add_special_tokens=False) for text in texts]
                batch = native(texts, add_special_tokens=False)
                self.assertEqual(batch["input_ids"], expected)
                self.assertEqual(batch["attention_mask"], [[1] * len(ids) for ids in expected])
                self.assertEqual(native.batch_decode(expected), texts)
                one = native("abcdef", truncation=True, max_length=2)
                self.assertEqual(one["input_ids"], native.encode("abcdef")[-2:])
                right = KimiTikTokenTokenizer.from_pretrained(
                    SOURCES[profile], truncation_side="right", local_files_only=True
                )
                self.assertEqual(
                    right("abcdef", truncation=True, max_length=2)["input_ids"],
                    right.encode("abcdef")[:2],
                )
                tokens = native.convert_ids_to_tokens(expected[0])
                self.assertEqual(native.convert_tokens_to_string(tokens), texts[0])

    def test_05_real_chat_prompts_and_ids_match_pinned_renderers(self):
        for profile, native in self.native.items():
            reference = self.reference[profile]
            with self.subTest(profile=profile):
                kwargs = {
                    "add_generation_prompt": True,
                    "thinking": True,
                    "preserve_thinking": True,
                }
                if profile == "kimi-k3":
                    kwargs.pop("preserve_thinking")
                    kwargs["thinking_effort"] = "high"
                expected_prompt = reference.apply_chat_template(
                    CHAT_MESSAGES, tokenize=False, **kwargs
                )
                actual_prompt = native.apply_chat_template(
                    CHAT_MESSAGES, tokenize=False, **kwargs
                )
                self.assertEqual(actual_prompt, expected_prompt)
                expected_ids = reference.apply_chat_template(
                    CHAT_MESSAGES, tokenize=True, **kwargs
                )
                actual_ids = native.apply_chat_template(
                    CHAT_MESSAGES, tokenize=True, **kwargs
                )
                self.assertEqual(actual_ids, expected_ids)
                actual_token_ids = (
                    actual_ids
                    if isinstance(actual_ids, list)
                    else actual_ids["input_ids"]
                )
                self.assertEqual(native.decode(actual_token_ids), expected_prompt)

    def test_06_auto_and_k3_registry_select_native_adapter_offline(self):
        for profile, mode in (
            ("kimi-k26", "auto"),
            ("kimi-k3", "auto"),
            ("kimi-k3", "kimi_k3"),
        ):
            with self.subTest(profile=profile, mode=mode):
                tokenizer = get_tokenizer(
                    SOURCES[profile],
                    tokenizer_mode=mode,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                self.assertIsInstance(tokenizer, KimiTikTokenTokenizer)
                self.assertEqual(tokenizer.get_vocab(), self.reference[profile].get_vocab())
        self.assertIs(
            TokenizerRegistry.load_tokenizer_cls("kimi_tiktoken"),
            KimiTikTokenTokenizer,
        )

    def test_07_other_tokenizer_registry_entries_remain_unchanged(self):
        expected = {
            "cohere": ("hf", "CachedHfTokenizer"),
            "deepseek_v32": ("deepseek_v32", "DeepseekV32Tokenizer"),
            "deepseek_v4": ("deepseek_v4", "DeepseekV4Tokenizer"),
            "deepseek_v41": ("deepseek_v41", "DeepseekV41Tokenizer"),
            "hf": ("hf", "CachedHfTokenizer"),
            "kimi_audio": ("kimi_audio", "KimiAudioTokenizer"),
            "mistral": ("mistral", "MistralTokenizer"),
            "inkling": ("hf", "CachedHfTokenizer"),
        }
        self.assertEqual({key: _VLLM_TOKENIZERS[key] for key in expected}, expected)

    def test_08_xgrammar_receives_raw_native_bytes_and_accepts_native_ids(self):
        document = '"原生😀"'
        for profile, native in self.native.items():
            with self.subTest(profile=profile):
                info = native.get_xgrammar_tokenizer_info(vocab_size=MODEL_VOCAB_SIZE)
                self.assertEqual(info.vocab_type, xgr.VocabType.RAW)
                self.assertEqual(info.vocab_size, MODEL_VOCAB_SIZE)
                self.assertEqual(
                    set(info.stop_token_ids),
                    {native.eos_token_id, 163586},
                )
                compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
                compiled = compiler.compile_json_schema('{"type":"string"}')
                ids = native.encode(document, add_special_tokens=False)
                for stop_id in sorted(set(info.stop_token_ids)):
                    matcher = xgr.GrammarMatcher(compiled)
                    for token_id in ids:
                        self.assertTrue(matcher.accept_token(token_id), (profile, token_id))
                    self.assertFalse(matcher.is_terminated())
                    self.assertTrue(matcher.accept_token(stop_id), (profile, stop_id))
                    self.assertTrue(matcher.is_terminated())
                self.assertEqual(b"".join(native.native_token_bytes[i] for i in ids), document.encode())

    def test_09_llguidance_receives_native_bytes_specials_and_accepts_native_ids(self):
        document = '"原生😀"'
        grammar = '{"grammars":[{"name":"json_schema","json_schema":{"type":"string"}}]}'
        for profile, native in self.native.items():
            with self.subTest(profile=profile):
                self.assertTrue(GuidanceBackend.is_tokenizer_supported(native))
                ll = native.llg_tokenizer
                self.assertIs(ll, native.llg_tokenizer)
                self.assertEqual(ll.vocab_size, MODEL_VOCAB_SIZE)
                self.assertEqual(ll.eos_token, native.eos_token_id)
                ids = native.encode(document, add_special_tokens=False)
                self.assertEqual(ll.tokenize_str(document), ids)
                self.assertEqual(ll.decode_bytes(ids), document.encode())
                matcher = llguidance.LLMatcher(ll, grammar)
                self.assertFalse(matcher.is_error(), matcher.get_error())
                self.assertEqual(matcher.validate_tokens(ids), len(ids))
                self.assertTrue(matcher.consume_tokens(ids))
                self.assertFalse(matcher.is_error(), matcher.get_error())
                self.assertTrue(matcher.is_accepting())
                terminal = llguidance.LLMatcher(ll, grammar)
                self.assertTrue(terminal.consume_tokens(ids))
                self.assertTrue(terminal.consume_token(native.eos_token_id))
                self.assertTrue(terminal.is_stopped())
                self.assertFalse(terminal.is_error(), terminal.get_error())


class FailClosedNativeKimiTests(unittest.TestCase):
    """Malformed local inputs must never select a partial/native substitute."""

    def test_10_config_recognition_is_exact(self):
        valid = json.loads((SOURCES["kimi-k26"] / "tokenizer_config.json").read_text())
        self.assertTrue(is_kimi_tiktoken_config(valid))
        cases = []
        for mutate in (
            lambda c: c.update(tokenizer_class="PreTrainedTokenizerFast"),
            lambda c: c.update(auto_map={}),
            lambda c: c["auto_map"].update(AutoTokenizer=["other.TikTokenTokenizer"]),
            lambda c: c.update(auto_map={"AutoTokenizer": "tokenization_kimi.TikTokenTokenizer"}),
            lambda c: c.pop("auto_map"),
        ):
            changed = copy.deepcopy(valid)
            mutate(changed)
            cases.append(changed)
        for config in cases:
            with self.subTest(config=config):
                self.assertFalse(is_kimi_tiktoken_config(config))
        self.assertFalse(is_kimi_tiktoken_config(None))

    def test_11_added_token_metadata_validation_fails_closed(self):
        valid = json.loads((SOURCES["kimi-k26"] / "tokenizer_config.json").read_text())
        cases = []
        changed = copy.deepcopy(valid)
        del changed["added_tokens_decoder"]
        cases.append(changed)
        changed = copy.deepcopy(valid)
        changed["added_tokens_decoder"]["0163584"] = changed["added_tokens_decoder"].pop("163584")
        cases.append(changed)
        changed = copy.deepcopy(valid)
        changed["added_tokens_decoder"]["42"] = changed["added_tokens_decoder"]["163584"]
        cases.append(changed)
        changed = copy.deepcopy(valid)
        changed["added_tokens_decoder"]["163585"]["content"] = "[BOS]"
        cases.append(changed)
        changed = copy.deepcopy(valid)
        changed["added_tokens_decoder"]["163585"]["special"] = "true"
        cases.append(changed)
        changed = copy.deepcopy(valid)
        changed["added_tokens_decoder"]["163585"]["content"] = ""
        cases.append(changed)
        for config in cases:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    _added_tokens(config)
        for role in ("bos_token", "eos_token", "pad_token", "unk_token"):
            changed = copy.deepcopy(valid)
            changed[role] = None
            with self.subTest(role=role), self.assertRaises(ValueError):
                _config_token(changed, role)

    def test_12_tiktoken_rows_are_canonical_complete_and_unique(self):
        valid_row = base64.b64encode(b"a") + b" 0\n"
        cases = (
            b"not-a-row\n",
            b"!!!! 0\n",
            base64.b64encode(b"a")[:-2] + b"AB 0\n",
            b"YQ== +0\n",
            b"YQ== 00\n",
            b"YQ== -1\n",
            b"YQ== nope\n",
            valid_row + valid_row,
            valid_row,
        )
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                _parse_tiktoken_model(raw)
        with self.assertRaises(TypeError):
            _parse_tiktoken_model("YQ== 0")

    def test_13_local_missing_invalid_and_bad_eos_materials_fail_closed(self):
        source = SOURCES["kimi-k26"]
        valid_config = (source / "tokenizer_config.json").read_text()
        valid_generation = (source / "generation_config.json").read_text()
        with tempfile.TemporaryDirectory(prefix="kimi-native-invalid-") as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "tiktoken.model not found"):
                KimiTikTokenTokenizer.from_pretrained(root, local_files_only=True)
            shutil.copy2(source / "tiktoken.model", root / "tiktoken.model")
            with self.assertRaisesRegex(ValueError, "requires tokenizer_config.json"):
                KimiTikTokenTokenizer.from_pretrained(root, local_files_only=True)
            (root / "tokenizer_config.json").write_text("not json")
            with self.assertRaisesRegex(ValueError, "Invalid Kimi tokenizer JSON"):
                KimiTikTokenTokenizer.from_pretrained(root, local_files_only=True)
            (root / "tokenizer_config.json").write_text(valid_config)
            (root / "generation_config.json").write_text(
                json.dumps({"eos_token_id": [163586, 0]})
            )
            with self.assertRaisesRegex(ValueError, "generation EOS"):
                KimiTikTokenTokenizer.from_pretrained(root, local_files_only=True)
            (root / "generation_config.json").write_text(valid_generation)
            loaded = KimiTikTokenTokenizer.from_pretrained(root, local_files_only=True)
            self.assertEqual(loaded.get_vocab(), loaded.get_vocab())

    def test_14_invalid_public_inputs_and_missing_chat_renderer_fail_closed(self):
        native = KimiTikTokenTokenizer.from_pretrained(
            SOURCES["kimi-k3"], trust_remote_code=False, local_files_only=True
        )
        with self.assertRaisesRegex(ValueError, "no Jinja chat template"):
            native.apply_chat_template([{"role": "user", "content": "hello"}])
        for operation, error in (
            (lambda: native.encode(b"bytes"), TypeError),
            (lambda: native.decode([True]), TypeError),
            (lambda: native.decode([-1]), ValueError),
            (lambda: native.decode([MODEL_VOCAB_SIZE]), ValueError),
            (lambda: native.convert_ids_to_tokens([True]), ValueError),
            (lambda: native("a", text_pair="b"), ValueError),
            (lambda: native(["ok", 1]), TypeError),
            (lambda: native.encode("abcd", truncation=True, max_length=-1), ValueError),
        ):
            with self.subTest(operation=operation), self.assertRaises(error):
                operation()
        with self.assertRaisesRegex(ValueError, "positional extras"):
            KimiTikTokenTokenizer.from_pretrained(SOURCES["kimi-k3"], "extra")
        with self.assertRaisesRegex(ValueError, "truncation_side"):
            KimiTikTokenTokenizer(
                vocab_file=SOURCES["kimi-k3"] / "tiktoken.model",
                name_or_path="invalid",
                truncation_side="middle",
            )


if __name__ == "__main__":
    unittest.main()
