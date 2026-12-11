"""P1 explicit resource and thinking configuration tests."""
from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

from mixed_tokenizer.policy import MixedServicePolicy
from mixed_tokenizer.service import service_environment
from mixed_tokenizer.service_guard import validate_abort_request, validate_completion_request
from mixed_tokenizer.transport import INPUT_PREFIX, bytes_to_carrier
from mixed_tokenizer.trusted_thinking import native_thinking_response_spec, thinking_json_spec

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"],
    "additionalProperties": False,
}
JSON_FORMAT = {"type": "json_schema", "json_schema": {"name": "weather", "schema": SCHEMA}}


def content(spec) -> dict:
    source = json.loads(spec.source) if isinstance(spec.source, str) else spec.source
    return source["format"]["elements"][0]["content"]


class ServicePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.body = {"prompt": INPUT_PREFIX + "e30="}
        self.carrier = bytes_to_carrier(b"stop")

    def test_defaults_and_as_dict_preserve_local_fixture(self) -> None:
        policy = MixedServicePolicy()
        self.assertEqual(policy.max_stop_strings, 4)
        self.assertEqual(policy.max_stop_bytes, 4096)
        self.assertEqual(policy.max_completion_work_tokens, 4096)
        self.assertEqual(len(policy.as_dict()), 10)
        self.assertTrue(all(type(value) is int for value in policy.as_dict().values()))

    def test_stop_count_and_decoded_byte_limit_are_independently_configurable(self) -> None:
        custom = replace(MixedServicePolicy(), max_stop_strings=6, max_stop_bytes=8192)
        validate_completion_request(self.body | {"stop": [self.carrier] * 5}, policy=custom)
        with self.assertRaises(ValueError):
            validate_completion_request(self.body | {"stop": [self.carrier] * 5})
        with self.assertRaises(ValueError):
            validate_completion_request(self.body | {"stop": [self.carrier] * 7}, policy=custom)
        long_carrier = bytes_to_carrier(b"x" * 5000)
        validate_completion_request(self.body | {"stop": long_carrier}, policy=custom)
        with self.assertRaises(ValueError):
            validate_completion_request(self.body | {"stop": long_carrier})
        with self.assertRaises(ValueError):
            validate_completion_request(
                self.body | {"stop": bytes_to_carrier(b"x" * 8193)}, policy=custom
            )

    def test_environment_values_drive_validation_without_request_overrides(self) -> None:
        environment = {
            "VLLM_MAX_STOP_STRINGS": "6",
            "MIXED_MAX_STOP_BYTES": "8192",
            "MIXED_MAX_COMPLETION_TOKENS": "64",
        }
        with patch.dict(os.environ, environment):
            policy = MixedServicePolicy.from_env()
            self.assertEqual((policy.max_stop_strings, policy.max_stop_bytes), (6, 8192))
            validate_completion_request(self.body | {"stop": [self.carrier] * 5})
            with self.assertRaises(ValueError):
                validate_completion_request(
                    self.body | {"MIXED_MAX_STOP_STRINGS": 100, "stop": [self.carrier] * 7}
                )

    def test_generation_and_abort_limits_use_the_same_typed_policy(self) -> None:
        policy = replace(
            MixedServicePolicy(),
            max_completion_tokens=12,
            max_completion_prompts=2,
            max_completion_n=3,
            max_completion_sequences=4,
            max_completion_work_tokens=24,
            max_abort_request_ids=2,
        )
        validate_completion_request(
            self.body | {"prompt": [self.body["prompt"]] * 2, "n": 2, "max_tokens": 6},
            policy=policy,
        )
        with self.assertRaises(ValueError):
            validate_completion_request(
                self.body | {"prompt": [self.body["prompt"]] * 2, "n": 2, "max_tokens": 7},
                policy=policy,
            )
        validate_abort_request({"request_ids": ["a", "b"]}, policy=policy)
        with self.assertRaises(ValueError):
            validate_abort_request({"request_ids": ["a", "b", "c"]}, policy=policy)

    def test_worker_and_cpu_environment_are_configurable(self) -> None:
        values = {
            "MIXED_GRAMMAR_WORKER_MAX_PROCESSES": "3",
            "VLLM_CPU_KVCACHE_SPACE": "4",
            "VLLM_CPU_OMP_THREADS_BIND": "0-3",
            "OMP_NUM_THREADS": "4",
        }
        with patch.dict(os.environ, values):
            environment = service_environment()
            self.assertEqual(environment["MIXED_GRAMMAR_WORKER_MAX_PROCESSES"], "3")
            for name, expected in list(values.items())[1:]:
                self.assertEqual(environment[name], expected)

    def test_invalid_constructor_and_environment_values_are_rejected(self) -> None:
        for value in (0, -1, True, 1.5, "4"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(MixedServicePolicy(), max_stop_strings=value)
        for variable in MixedServicePolicy.ENVIRONMENT.values():
            for raw in ("", "0", "-1", "1.5", "true"):
                with self.subTest(variable=variable, raw=raw), self.assertRaises(ValueError):
                    MixedServicePolicy.from_env({variable: raw})


class ThinkingConfigurationTests(unittest.TestCase):
    def test_default_none_adds_no_character_cap(self) -> None:
        spec = thinking_json_spec(SCHEMA, prompt_state="open")
        self.assertNotIn("max_chars", content(spec))
        native = native_thinking_response_spec(
            JSON_FORMAT, prompt_state="open", enable_in_reasoning=True
        )
        self.assertNotIn("max_chars", content(native))

    def test_custom_zero_and_positive_character_caps(self) -> None:
        for maximum in (0, 4, 32):
            with self.subTest(maximum=maximum):
                spec = thinking_json_spec(
                    SCHEMA, prompt_state="open", thinking_max_chars=maximum
                )
                self.assertEqual(content(spec)["max_chars"], maximum)

    def test_native_structural_tag_uses_the_same_cap(self) -> None:
        response_format = {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "<result>",
                "content": {"type": "json_schema", "json_schema": SCHEMA},
                "end": "</result>",
            },
        }
        spec = native_thinking_response_spec(
            response_format,
            prompt_state="open",
            enable_in_reasoning=True,
            thinking_max_chars=9,
        )
        self.assertEqual(content(spec)["max_chars"], 9)

    def test_invalid_caps_are_rejected_even_when_reasoning_is_closed(self) -> None:
        for value in (-1, True, 1.5, "16"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                thinking_json_spec(
                    SCHEMA, prompt_state="closed", thinking_max_chars=value
                )
            with self.subTest(value=value), self.assertRaises(ValueError):
                native_thinking_response_spec(
                    JSON_FORMAT,
                    prompt_state="closed",
                    enable_in_reasoning=False,
                    thinking_max_chars=value,
                )


if __name__ == "__main__":
    unittest.main()