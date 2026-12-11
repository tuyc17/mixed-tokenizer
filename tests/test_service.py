"""Capability and carrier failures that could otherwise silently change IDs."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anyio
from starlette.requests import Request
from starlette.responses import JSONResponse

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.service import (
    LEGACY_SERVICE_FORMAT,
    SERVICE_FORMAT,
    build_service_bundle,
    service_command,
    service_environment,
)
from mixed_tokenizer.service_guard import (
    MAX_MIXED_COMPLETION_N,
    MAX_MIXED_COMPLETION_PROMPTS,
    MAX_MIXED_COMPLETION_TOKENS,
    MixedRequestGuard,
    validate_completion_request,
)
from mixed_tokenizer.tiny_model import build_tiny_model
from mixed_tokenizer.transport import INPUT_PREFIX, bytes_to_carrier, carrier_to_bytes


class ServiceBoundaryTests(unittest.TestCase):
    def test_service_requires_unique_internal_request_incarnations(self):
        with (
            patch.dict(os.environ, {"VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "1"}),
            self.assertRaisesRegex(ValueError, "unique internal request"),
        ):
            service_environment()
        with patch.dict(os.environ, {"VLLM_DISABLE_REQUEST_ID_RANDOMIZATION": "0"}):
            self.assertEqual(
                service_environment()["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"],
                "0",
            )

    def test_completion_gate_rejects_unadapted_paths_and_raw_id_bypass(self):
        valid = {"model": "mixed-tiny", "prompt": "mixed-input-v1:{}"}
        validate_completion_request(valid)
        for changes in (
            {"prompt": [1, 2]},
            {"prompt": "plaintext"},
            {"prompt": []},
            {"stop": "text"},
            {"echo": True},
            {"logprobs": 1},
            {"structured_outputs": {"json": {}}},
            {"bad_words": ["word"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_completion_request(valid | changes)

    def test_completion_gate_accepts_only_strict_dual_backend_handles(self):
        valid = {"model": "mixed-tiny", "prompt": "mixed-input-v1:{}"}
        for prefix in ("mgram_", "lgram_"):
            handle = prefix + "a" * 64
            validate_completion_request(
                valid | {"structured_outputs": {"serialized_grammar_handle": handle}}
            )
            for bad in (
                prefix + "A" * 64,
                prefix + "a" * 63,
                prefix + "a" * 65,
                prefix + "g" * 64,
                "other_" + "a" * 64,
            ):
                with self.subTest(handle=bad), self.assertRaises(ValueError):
                    validate_completion_request(
                        valid
                        | {"structured_outputs": {"serialized_grammar_handle": bad}}
                    )

    def test_hardened_handles_reject_post_error_forced_generation(self):
        valid = {
            "model": "mixed-tiny",
            "prompt": "mixed-input-v1:{}",
            "structured_outputs": {"serialized_grammar_handle": "mgram_" + "a" * 64},
        }
        for changes in ({"ignore_eos": True}, {"min_tokens": 1}):
            with self.subTest(changes=changes):
                with (
                    patch.dict(os.environ, {"MIXED_GRAMMAR_PROCESS_ISOLATION": "1"}),
                    self.assertRaisesRegex(ValueError, "ignore_eos or min_tokens"),
                ):
                    validate_completion_request(valid | changes)
                with patch.dict(os.environ, {"MIXED_GRAMMAR_PROCESS_ISOLATION": "0"}):
                    validate_completion_request(valid | changes)
        with patch.dict(os.environ, {"MIXED_GRAMMAR_PROCESS_ISOLATION": "1"}):
            validate_completion_request(valid)
            unconstrained = dict(valid)
            del unconstrained["structured_outputs"]
            validate_completion_request(unconstrained | {"ignore_eos": True})

    def test_completion_gate_enforces_generation_work_boundaries(self):
        envelope = "mixed-input-v1:{}"
        valid = {"model": "mixed-tiny", "prompt": envelope}
        accepted = (
            {},
            {
                "max_tokens": MAX_MIXED_COMPLETION_TOKENS,
                "min_tokens": MAX_MIXED_COMPLETION_TOKENS,
                "ignore_eos": True,
            },
            {
                "prompt": [envelope] * MAX_MIXED_COMPLETION_PROMPTS,
                "n": 2,
                "max_tokens": 16,
            },
            {"n": MAX_MIXED_COMPLETION_N, "max_tokens": 512},
        )
        for changes in accepted:
            with self.subTest(accepted=changes):
                validate_completion_request(valid | changes)
        rejected = (
            {"max_tokens": 0},
            {"max_tokens": -1},
            {"max_tokens": True},
            {"max_tokens": 1.5},
            {"max_tokens": MAX_MIXED_COMPLETION_TOKENS + 1},
            {"max_tokens": 16, "min_tokens": 17},
            {"min_tokens": -1},
            {"min_tokens": True},
            {"n": 0},
            {"n": True},
            {"n": MAX_MIXED_COMPLETION_N + 1},
            {"prompt": [envelope] * (MAX_MIXED_COMPLETION_PROMPTS + 1)},
            {"prompt": [envelope] * 3, "n": 6, "max_tokens": 1},
            {"prompt": [envelope] * 2, "n": 8, "max_tokens": 512},
            {"ignore_eos": True, "max_tokens": 513},
        )
        for changes in rejected:
            with self.subTest(rejected=changes), self.assertRaises(ValueError):
                validate_completion_request(valid | changes)

    def test_carrier_is_lossless_for_every_byte_and_all_pair_boundaries(self):
        raw = bytes(range(256))
        for first in range(256):
            data = bytes([first]) + raw
            carrier = bytes_to_carrier(data)
            self.assertEqual(carrier_to_bytes(carrier), data)
            self.assertEqual(len(carrier), len(data))
            for split in (0, 1, 128, 257):
                self.assertEqual(
                    carrier_to_bytes(carrier[:split])
                    + carrier_to_bytes(carrier[split:]),
                    data,
                )

    def test_invalid_carrier_rejects_instead_of_silently_inserting_bytes(self):
        for invalid in (" ", "a", "\ue100", "\ufffd", "\ue000x"):
            with self.subTest(invalid=repr(invalid)), self.assertRaises(ValueError):
                carrier_to_bytes(invalid)


class StreamingRequestBodyTests(unittest.TestCase):
    """Exercise the actual BaseHTTPMiddleware cached-body boundary."""

    async def exercise(self, path, chunks, declared=None):
        messages = [
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index + 1 < len(chunks),
            }
            for index, chunk in enumerate(chunks)
        ]
        received = 0
        downstream_bodies = []
        sent = []

        async def receive():
            nonlocal received
            if received < len(messages):
                message = messages[received]
                received += 1
                return message
            return {"type": "http.disconnect"}

        async def downstream(scope, receive, send):
            body = await Request(scope, receive).body()
            downstream_bodies.append(body)
            await JSONResponse({"received": True})(scope, receive, send)

        headers = [(b"content-type", b"application/json")]
        if declared is not None:
            headers.append((b"content-length", str(declared).encode()))
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }

        async def send(message):
            sent.append(message)

        await MixedRequestGuard(downstream)(scope, receive, send)
        status = next(
            message["status"]
            for message in sent
            if message["type"] == "http.response.start"
        )
        response_body = b"".join(
            message.get("body", b"")
            for message in sent
            if message["type"] == "http.response.body"
        )
        return status, response_body, received, downstream_bodies

    def test_exact_chunked_body_limit_is_preserved_for_downstream(self):
        initial = canonical_json({"prompt": INPUT_PREFIX})
        raw = canonical_json({"prompt": INPUT_PREFIX + "x" * (64 - len(initial))})
        self.assertEqual(len(raw), 64)
        with patch.dict(os.environ, {"MIXED_MAX_REQUEST_BODY_BYTES": "64"}):
            status, _, received, downstream = anyio.run(
                self.exercise,
                "/tokenize",
                [raw[:7], raw[7:29], raw[29:]],
            )
        self.assertEqual(status, 200)
        self.assertEqual(received, 3)
        self.assertEqual(downstream, [raw])

    def test_chunked_body_is_rejected_at_cap_without_draining(self):
        raw = canonical_json({"prompt": INPUT_PREFIX + "x" * 200})
        chunks = [raw[index : index + 16] for index in range(0, len(raw), 16)]
        with patch.dict(os.environ, {"MIXED_MAX_REQUEST_BODY_BYTES": "64"}):
            status, response, received, downstream = anyio.run(
                self.exercise, "/tokenize", chunks
            )
        self.assertEqual(status, 400)
        self.assertEqual(received, 5)
        self.assertLess(received, len(chunks))
        self.assertEqual(downstream, [])
        self.assertNotIn(raw, response)
        self.assertIn(b"invalid or unsupported mixed-mode request", response)

    def test_over_cap_content_length_is_rejected_before_body_read(self):
        raw = canonical_json({"prompt": INPUT_PREFIX + "x" * 200})
        with patch.dict(os.environ, {"MIXED_MAX_REQUEST_BODY_BYTES": "64"}):
            status, _, received, downstream = anyio.run(
                self.exercise, "/tokenize", [raw], len(raw)
            )
        self.assertEqual(status, 400)
        self.assertEqual(received, 0)
        self.assertEqual(downstream, [])


class ServiceLengthTests(unittest.TestCase):
    """Real deployment files; engine/API execution is reported separately."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        source = Path(os.environ["MIXED_TOKENIZER_SOURCE_DIR"])
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.work = Path(cls.temporary.name)
        cls.model = cls.work / "native"
        build_tiny_model(source, cls.model, max_position_embeddings=8192)
        inputs = Path(
            os.environ.get(
                "MIXED_GRAMMAR_TEST_INPUTS", root / "artifacts/t03/e2e-inputs"
            )
        )
        manifest = json.loads((inputs / "e2e-manifest.json").read_bytes())
        shared_legacy = Path(manifest["profiles"]["P4"]["deployment"])
        cls.legacy_service = cls.work / "legacy-service"
        shutil.copytree(shared_legacy, cls.legacy_service)
        legacy_launch = cls.legacy_service / "launch.json"
        launch = json.loads(legacy_launch.read_bytes())
        launch["format"] = LEGACY_SERVICE_FORMAT
        launch.pop("max_num_batched_tokens", None)
        legacy_launch.write_text(json.dumps(launch))
        cls.artifact = cls.legacy_service / "tokenizer/mixed_tokenizer.json"
        cls.service = build_service_bundle(
            cls.model,
            cls.artifact,
            cls.work / "service",
            max_model_len=2048,
            max_num_batched_tokens=1024,
            max_num_seqs=4,
        )

    @staticmethod
    def option(command, name):
        return command[command.index(name) + 1]

    def test_one_bundle_supports_independent_service_contexts_without_writes(self):
        original_files = {
            str(path.relative_to(self.service)): path.read_bytes()
            for path in self.service.rglob("*")
            if path.is_file()
        }
        launch = json.loads(original_files["launch.json"])
        self.assertEqual(launch["format"], SERVICE_FORMAT)
        self.assertEqual(launch["max_model_len"], 2048)
        for length in (512, 2048, 8192):
            with self.subTest(length=length):
                command = service_command(
                    self.service,
                    8127,
                    max_model_len=length,
                    max_num_batched_tokens=1024,
                    max_num_seqs=2,
                )
                self.assertEqual(self.option(command, "--max-model-len"), str(length))
                self.assertEqual(
                    self.option(command, "--max-num-batched-tokens"), "1024"
                )
                self.assertEqual(self.option(command, "--max-num-seqs"), "2")
                self.assertEqual(
                    self.option(command, "--tokenizer"),
                    str((self.service / "tokenizer").resolve()),
                )
                self.assertIn("--enforce-eager", command)
        self.assertEqual(
            original_files,
            {
                str(path.relative_to(self.service)): path.read_bytes()
                for path in self.service.rglob("*")
                if path.is_file()
            },
        )

    def test_override_limits_reject_invalid_types_and_model_overflow(self):
        cases = [
            {"max_model_len": 8193},
            {"max_model_len": 0},
            {"max_model_len": True},
            {"max_model_len": 1.5},
            {"max_num_seqs": 0},
            {"max_num_seqs": True},
            {"max_num_batched_tokens": -1},
            {"max_num_batched_tokens": 1.5},
            {"max_num_batched_tokens": 2, "max_num_seqs": 4},
        ]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                service_command(self.service, 8127, **options)

    def test_invalid_recorded_configuration_cannot_be_hidden_by_override(self):
        path = self.service / "launch.json"
        original = path.read_bytes()
        try:
            launch = json.loads(original)
            for key, value in (
                ("max_model_len", 8193),
                ("max_num_batched_tokens", 0),
                ("max_num_seqs", True),
            ):
                broken = launch | {key: value}
                path.write_text(json.dumps(broken))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    service_command(
                        self.service,
                        8127,
                        max_model_len=512,
                        max_num_batched_tokens=512,
                        max_num_seqs=4,
                    )
        finally:
            path.write_bytes(original)

    def test_historical_t03_bundle_is_loaded_without_migration(self):
        path = self.legacy_service / "launch.json"
        original = path.read_bytes()
        self.assertEqual(json.loads(original)["format"], LEGACY_SERVICE_FORMAT)
        command = service_command(self.legacy_service, 8127)
        self.assertEqual(self.option(command, "--max-model-len"), "512")
        self.assertEqual(self.option(command, "--max-num-batched-tokens"), "512")
        self.assertEqual(self.option(command, "--max-num-seqs"), "4")
        self.assertEqual(path.read_bytes(), original)

    def test_invalid_build_limits_leave_no_partial_output(self):
        destination = self.work / "invalid-build"
        with self.assertRaisesRegex(ValueError, "position limit"):
            build_service_bundle(
                self.model, self.artifact, destination, max_model_len=8193
            )
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
