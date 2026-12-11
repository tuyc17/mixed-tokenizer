"""P2 mixed Kimi-K3 legacy reasoner binding and native-parity tests."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace

from mixed_tokenizer.codec import digest_json, encode_bytes
from mixed_tokenizer.legacy_bindings import (
    LEGACY_BINDINGS_FORMAT,
    LegacyLiteralBinder,
    validate_legacy_parser_bindings,
)
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes
from mixed_tokenizer.vllm_kimi_k3 import MixedKimiK3ReasoningParser
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.kimi_k3 import KimiK3Parser
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser

OPEN = "<|open|>"
CLOSE = "<|close|>"
SEP = "<|sep|>"
THINK = "think"
RESPONSE = "response"
MESSAGE = "message"
NATIVE_MARKERS = {
    "think_open": OPEN + THINK + SEP,
    "think_close": CLOSE + THINK + SEP,
    "response_open": OPEN + RESPONSE + SEP,
    "response_close": CLOSE + RESPONSE + SEP,
    "message_close": CLOSE + MESSAGE + SEP,
}
OPEN_ID = 256
THINK_ID = 257
SEP_ID = 258
CLOSE_ID = 259
RESPONSE_ID = 260
MESSAGE_ID = 261
ROLE_IDS = {
    "think_open": (OPEN_ID, THINK_ID, SEP_ID),
    "think_close": (CLOSE_ID, THINK_ID, SEP_ID),
    "response_open": (OPEN_ID, RESPONSE_ID, SEP_ID),
    "response_close": (CLOSE_ID, RESPONSE_ID, SEP_ID),
    "message_close": (CLOSE_ID, MESSAGE_ID, SEP_ID),
}
ADDED_PIECES = {
    OPEN_ID: OPEN.encode(),
    THINK_ID: THINK.encode(),
    SEP_ID: SEP.encode(),
    CLOSE_ID: CLOSE.encode(),
    RESPONSE_ID: RESPONSE.encode(),
    MESSAGE_ID: MESSAGE.encode(),
}
PROFILE_ID = "123e4567-e89b-42d3-a456-426614174000"


def build_fixture():
    """Build a real byte-level mixed runtime with three-ID special markers."""
    permutation = BytePermutation(bytes(value ^ 0x80 for value in range(256)))
    flags = {
        "special": True,
        "normalized": False,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
    }
    payload = {
        "format": "mixed-byte-bpe-v1",
        "profile_id": PROFILE_ID,
        "source": {
            "model_id": "unittest-kimi-k3",
            "revision": "fixture",
            "files_sha256": {"fixture": "0" * 64},
        },
        "model_vocab_size": 262,
        "ordinary_vocab": [
            [token_id, encode_bytes(permutation.apply(bytes([token_id])))]
            for token_id in range(256)
        ],
        "merges": [],
        "added_tokens": [
            {
                "id": token_id,
                "bytes": encode_bytes(permutation.apply(piece)),
                "flags": flags,
            }
            for token_id, piece in ADDED_PIECES.items()
        ],
        "control_ids": {
            "tokenizer_eos": [0],
            "model_eos": [1],
            "generation_eos": [2],
            "generation_bos": [3],
            "generation_pad": [4],
        },
        "input_contract": "canonical-presegmented-bytes-v1",
        "permutation_commitment": permutation.commitment(PROFILE_ID),
    }
    runtime = MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})
    bindings = validate_legacy_parser_bindings(
        runtime,
        {
            "format": LEGACY_BINDINGS_FORMAT,
            "configs": {
                "kimi_k3": {
                    "roles": {role: list(ids) for role, ids in ROLE_IDS.items()},
                    "carriers": {
                        role: "".join(
                            bytes_to_carrier(runtime.token_bytes(token_id))
                            for token_id in ids
                        )
                        for role, ids in ROLE_IDS.items()
                    },
                }
            },
        },
    )
    return runtime, permutation, bindings


class MixedFixtureTokenizer:
    """Expose the real mixed runtime while forbidding native plaintext encode."""

    def __init__(self, runtime, permutation, bindings):
        self.mixed = runtime
        self.permutation = permutation
        self.legacy_parser_bindings = bindings

    def __len__(self):
        return self.mixed.model_vocab_size

    def encode(self, text, *args, **kwargs):
        raise AssertionError("the mixed reasoner attempted native plaintext encode")

    def encode_plain(self, text: str) -> list[int]:
        return self.mixed.encode_segment(self.permutation.apply(text.encode("utf-8")))

    def decode(self, ids, skip_special_tokens=False) -> str:
        del skip_special_tokens
        return bytes_to_carrier(
            b"".join(self.mixed.token_bytes(token_id) for token_id in ids)
        )

    def restore(self, text: str | None) -> str | None:
        if text is None:
            return None
        return self.permutation.restore(carrier_to_bytes(text)).decode("utf-8")


class NativeFixtureTokenizer:
    """Native counterpart used to check that the new default hooks are unchanged."""

    def __len__(self):
        return 262

    def encode(self, text, *args, **kwargs):
        for role, marker in NATIVE_MARKERS.items():
            if text == marker:
                return list(ROLE_IDS[role])
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return b"".join(
            ADDED_PIECES.get(token_id, bytes([token_id])) for token_id in ids
        ).decode("utf-8")


class ReasoningOnlyMixedParser(KimiK3Parser):
    reasoning_parser_cls = MixedKimiK3ReasoningParser
    tool_parser_cls = None


def make_request():
    return ChatCompletionRequest(
        model="mixed-kimi-k3-fixture",
        messages=[],
        tools=None,
        tool_choice="none",
        include_reasoning=True,
    )


class GrammarProbe:
    def __init__(self):
        self.accepted = []

    def accept_tokens(self, request_id, token_ids):
        self.accepted.append((request_id, list(token_ids)))
        return True


class MixedKimiK3ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.runtime, self.permutation, self.bindings = build_fixture()
        self.tokenizer = MixedFixtureTokenizer(
            self.runtime, self.permutation, self.bindings
        )
        self.parser = MixedKimiK3ReasoningParser(self.tokenizer)

    def restore_pair(self, values):
        return tuple(self.tokenizer.restore(value) for value in values)

    def response_ids(self, text="answer", *, closed=True):
        ids = [*ROLE_IDS["response_open"], *self.tokenizer.encode_plain(text)]
        if closed:
            ids.extend(ROLE_IDS["response_close"])
            ids.extend(ROLE_IDS["message_close"])
        return ids

    def test_exact_bound_markers_id_tuples_and_regexes(self):
        self.assertTrue(issubclass(MixedKimiK3ReasoningParser, KimiK3ReasoningParser))
        for method in (
            "is_reasoning_end",
            "is_reasoning_end_streaming",
            "extract_content_ids",
            "count_reasoning_tokens",
            "extract_reasoning",
            "extract_reasoning_streaming",
            "strip_content_streaming",
        ):
            self.assertIs(
                getattr(MixedKimiK3ReasoningParser, method),
                getattr(KimiK3ReasoningParser, method),
            )

        binder = LegacyLiteralBinder(self.tokenizer, "kimi_k3")
        for role, ids in ROLE_IDS.items():
            with self.subTest(role=role):
                carrier = "".join(
                    bytes_to_carrier(self.runtime.token_bytes(token_id))
                    for token_id in ids
                )
                self.assertEqual(binder.carrier(role), carrier)
                self.assertEqual(getattr(self.parser, f"_{role}"), carrier)
                bound_ids = getattr(self.parser, f"_{role}_ids")
                self.assertIs(type(bound_ids), tuple)
                self.assertEqual(bound_ids, ids)
                matcher = getattr(self.parser, f"_{role}_re")
                self.assertIsNotNone(matcher.fullmatch(carrier))
                self.assertIsNone(matcher.search(NATIVE_MARKERS[role]))

        plain = "step"
        carrier = self.tokenizer.decode(self.tokenizer.encode_plain(plain))
        self.assertEqual(
            binder.encode_carrier(carrier), tuple(self.tokenizer.encode_plain(plain))
        )
        with self.assertRaisesRegex(ValueError, "not an atomic"):
            binder.atomic_id("think_open")

    def test_nonstream_restores_reasoning_and_unwrapped_content(self):
        ids = [
            *ROLE_IDS["think_open"],
            *self.tokenizer.encode_plain("step"),
            *ROLE_IDS["think_close"],
            *self.response_ids(),
        ]
        result = self.parser.extract_reasoning(self.tokenizer.decode(ids), make_request())
        self.assertEqual(self.restore_pair(result), ("step", "answer"))
        self.assertEqual(self.parser.count_reasoning_tokens(ids), 4)

    def test_no_open_and_response_only_semantics(self):
        no_open = [
            *self.tokenizer.encode_plain("step"),
            *ROLE_IDS["think_close"],
            *self.response_ids(closed=False),
        ]
        text = self.tokenizer.decode(no_open)
        self.assertEqual(
            self.restore_pair(self.parser.extract_reasoning(text, make_request())),
            ("step", "answer"),
        )

        delta = self.parser.extract_reasoning_streaming(
            "", text, text, [], no_open, no_open
        )
        self.assertIsNotNone(delta)
        self.assertEqual(self.tokenizer.restore(delta.reasoning), "step")
        self.assertEqual(
            self.tokenizer.restore(delta.content), NATIVE_MARKERS["response_open"] + "answer"
        )
        stripped = self.parser.strip_content_streaming("", delta.content)
        self.assertEqual(self.tokenizer.restore(stripped.content), "answer")

        unfinished = self.tokenizer.encode_plain("unfinished")
        self.assertEqual(
            self.restore_pair(
                self.parser.extract_reasoning(
                    self.tokenizer.decode(unfinished), make_request()
                )
            ),
            ("unfinished", None),
        )
        response_only = self.response_ids()
        self.assertEqual(
            self.restore_pair(
                self.parser.extract_reasoning(
                    self.tokenizer.decode(response_only), make_request()
                )
            ),
            (None, "answer"),
        )

    def test_every_three_id_open_close_split_streams_restored_text(self):
        reasoning = self.tokenizer.encode_plain("step")
        tail = self.response_ids()
        for open_split in (1, 2):
            for close_split in (1, 2):
                with self.subTest(open_split=open_split, close_split=close_split):
                    parser = ReasoningOnlyMixedParser(self.tokenizer)
                    self.assertIsNone(parser.tool_parser)
                    chunks = [
                        ROLE_IDS["think_open"][:open_split],
                        [
                            *ROLE_IDS["think_open"][open_split:],
                            *reasoning,
                        ],
                        ROLE_IDS["think_close"][:close_split],
                        [*ROLE_IDS["think_close"][close_split:], *tail],
                    ]
                    reasoning_parts = []
                    content_parts = []
                    request = make_request()
                    for index, chunk in enumerate(chunks):
                        chunk = list(chunk)
                        delta = parser.parse_delta(
                            delta_text=self.tokenizer.decode(chunk),
                            delta_token_ids=chunk,
                            request=request,
                            finished=index == len(chunks) - 1,
                        )
                        if delta is None:
                            continue
                        if delta.reasoning:
                            reasoning_parts.append(
                                self.tokenizer.restore(delta.reasoning)
                            )
                        if delta.content:
                            content_parts.append(self.tokenizer.restore(delta.content))
                    self.assertEqual("".join(reasoning_parts), "step")
                    self.assertEqual("".join(content_parts), "answer")

    def test_direct_gate_calls_cover_each_close_split(self):
        from vllm.v1.structured_output import StructuredOutputManager

        reasoning = self.tokenizer.encode_plain("r")
        content = self.tokenizer.encode_plain("x")
        for split in (1, 2):
            with self.subTest(close_split=split):
                close_prefix = ROLE_IDS["think_close"][:split]
                close_suffix = ROLE_IDS["think_close"][split:]
                history = [*ROLE_IDS["think_open"], *reasoning, *close_prefix]
                new_ids = [*close_suffix, *content]
                self.assertFalse(self.parser.is_reasoning_end(history))
                self.assertTrue(
                    self.parser.is_reasoning_end_streaming(
                        [*history, *new_ids], new_ids
                    )
                )

                manager = StructuredOutputManager.__new__(StructuredOutputManager)
                manager.tokenizer = self.tokenizer
                manager.reasoner_cls = MixedKimiK3ReasoningParser
                manager.enable_in_reasoning = False
                manager._mixed_backend = "xgrammar"
                grammar = GrammarProbe()
                structured = SimpleNamespace(
                    reasoner=None,
                    reasoning_parser_kwargs={},
                    reasoning_ended=None,
                    grammar=grammar,
                )
                request = SimpleNamespace(
                    request_id=f"mixed-kimi-k3-{split}",
                    prompt_token_ids=list(ROLE_IDS["think_open"]),
                    all_token_ids=list(history),
                    structured_output_request=structured,
                    use_structured_output=True,
                )
                bounds = manager._get_constraint_bounds(request, new_ids)
                self.assertEqual(
                    (bounds.grammar_start, bounds.constraint_start),
                    (len(close_suffix), len(close_suffix)),
                )
                request.all_token_ids.extend(new_ids)
                self.assertTrue(manager.accept_tokens(request, new_ids))
                self.assertTrue(structured.reasoning_ended)
                self.assertEqual(
                    grammar.accepted,
                    [(f"mixed-kimi-k3-{split}", content)],
                )

        for split in (1, 2):
            partial_open = [
                *ROLE_IDS["think_close"],
                *ROLE_IDS["think_open"][:split],
            ]
            self.assertTrue(self.parser.is_reasoning_end(partial_open))
        self.assertFalse(
            self.parser.is_reasoning_end(
                [*ROLE_IDS["think_close"], *ROLE_IDS["think_open"]]
            )
        )

    def test_stale_and_repeated_markers_follow_native_newest_marker_rules(self):
        close = ROLE_IDS["think_close"]
        open_ = ROLE_IDS["think_open"]
        r1 = self.tokenizer.encode_plain("a")
        r2 = self.tokenizer.encode_plain("b")
        content = self.tokenizer.encode_plain("z")
        self.assertTrue(self.parser.is_reasoning_end(close))
        self.assertFalse(self.parser.is_reasoning_end([*close, *open_, *r1]))
        self.assertTrue(
            self.parser.is_reasoning_end([*close, *open_, *r1, *close, *close])
        )
        self.assertFalse(
            self.parser.is_reasoning_end([*close, *open_, *r1, *close, *open_])
        )
        window = [*close, *open_]
        self.assertFalse(
            self.parser.is_reasoning_end_streaming(
                [*open_, *r1, *window], iter(window)
            )
        )

        repeated = [
            *close,
            *open_,
            *r1,
            *close,
            *ROLE_IDS["response_open"],
            *content,
            *open_,
            *r2,
            *close,
            *ROLE_IDS["response_open"],
            *content,
        ]
        self.assertEqual(self.parser.count_reasoning_tokens(repeated), 2)
        self.assertEqual(
            self.parser.extract_content_ids(repeated),
            [*ROLE_IDS["response_open"], *content],
        )

    def test_thinking_disabled_is_identity_for_gates_and_streaming(self):
        for key in ("thinking", "enable_thinking"):
            with self.subTest(key=key):
                parser = MixedKimiK3ReasoningParser(
                    self.tokenizer, chat_template_kwargs={key: False}
                )
                ids = self.response_ids()
                text = self.tokenizer.decode(ids)
                self.assertFalse(parser._thinking_enabled)
                self.assertEqual(
                    self.restore_pair(parser.extract_reasoning(text, make_request())),
                    (None, "answer"),
                )
                self.assertEqual(parser.count_reasoning_tokens(ids), 0)
                self.assertTrue(parser.is_reasoning_end(ROLE_IDS["think_open"]))
                self.assertTrue(parser.is_reasoning_end_streaming([], []))
                self.assertEqual(parser.extract_content_ids(ids), ids)
                delta = parser.extract_reasoning_streaming(
                    "", text, text, [], ids, ids
                )
                self.assertIsNone(delta.reasoning)
                expected = (
                    NATIVE_MARKERS["response_open"]
                    + "answer"
                    + NATIVE_MARKERS["response_close"]
                    + NATIVE_MARKERS["message_close"]
                )
                self.assertEqual(self.tokenizer.restore(delta.content), expected)

    def test_request_flags_and_exact_carrier_spacing(self):
        request = SimpleNamespace(
            skip_special_tokens=True, spaces_between_special_tokens=True
        )
        self.assertIs(self.parser.adjust_request(request), request)
        self.assertFalse(request.skip_special_tokens)
        self.assertFalse(request.spaces_between_special_tokens)

        pieces = [
            bytes_to_carrier(self.runtime.token_bytes(token_id))
            for token_id in ROLE_IDS["think_open"]
        ]
        spaced = pieces[0] + " " + pieces[1] + " " + pieces[2]
        self.assertIsNone(self.parser._think_open_re.search(spaced))

    def test_missing_and_malformed_bindings_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "requires legacy"):
            MixedKimiK3ReasoningParser(SimpleNamespace(mixed=self.runtime))
        with self.assertRaisesRegex(ValueError, "requires legacy"):
            MixedKimiK3ReasoningParser(
                SimpleNamespace(legacy_parser_bindings=self.bindings)
            )

        malformed = []
        malformed.append(None)
        malformed.append([])
        empty = copy.deepcopy(self.bindings)
        empty["configs"] = {}
        malformed.append(empty)
        missing_role = copy.deepcopy(self.bindings)
        missing_role["configs"]["kimi_k3"]["roles"].pop("message_close")
        malformed.append(missing_role)
        none_roles = copy.deepcopy(self.bindings)
        none_roles["configs"]["kimi_k3"]["roles"] = None
        malformed.append(none_roles)
        scalar_sequence = copy.deepcopy(self.bindings)
        scalar_sequence["configs"]["kimi_k3"]["roles"]["think_open"] = OPEN_ID
        malformed.append(scalar_sequence)
        bad_id = copy.deepcopy(self.bindings)
        bad_id["configs"]["kimi_k3"]["roles"]["think_open"] = [999, THINK_ID, SEP_ID]
        malformed.append(bad_id)
        duplicate = copy.deepcopy(self.bindings)
        duplicate["configs"]["kimi_k3"]["roles"]["response_open"] = list(
            ROLE_IDS["think_open"]
        )
        malformed.append(duplicate)
        wrong_format = copy.deepcopy(self.bindings)
        wrong_format["format"] = "wrong"
        malformed.append(wrong_format)
        bad_carrier = copy.deepcopy(self.bindings)
        bad_carrier["configs"]["kimi_k3"]["carriers"]["think_open"] += "x"
        malformed.append(bad_carrier)

        for index, binding in enumerate(malformed):
            with self.subTest(malformed=index):
                tokenizer = MixedFixtureTokenizer(
                    self.runtime, self.permutation, binding
                )
                with self.assertRaises(ValueError):
                    MixedKimiK3ReasoningParser(tokenizer)

    def test_native_default_hooks_keep_native_markers_and_tolerant_regex(self):
        native = KimiK3ReasoningParser(NativeFixtureTokenizer())
        for role, ids in ROLE_IDS.items():
            self.assertEqual(getattr(native, f"_{role}"), NATIVE_MARKERS[role])
            self.assertEqual(getattr(native, f"_{role}_ids"), list(ids))
        self.assertIsNotNone(native._think_open_re.search("<|open|> think <|sep|>"))
        self.assertIsNotNone(
            native._response_close_re.search("<|close|> response <|sep|>")
        )


if __name__ == "__main__":
    unittest.main()
