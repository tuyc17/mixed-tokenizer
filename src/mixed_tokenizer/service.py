"""CPU demo startup settings, independent of the mixed tokenizer assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from .codec import canonical_json, load_json, require_keys
from .deployment import build_tokenizer_deployment, file_digest, verify_deployment
from .policy import MixedServicePolicy
from .tiny_model import verify_tiny_model

LEGACY_SERVICE_FORMAT = "mixed-vllm-service-v1"
SERVICE_FORMAT = "mixed-vllm-service-v2"


def _validate_service_limits(
    model_positions: int,
    max_model_len: int,
    max_num_batched_tokens: int,
    max_num_seqs: int,
) -> None:
    """Validate startup resources, leaving request length rules to vLLM.

    A batch token budget may be smaller than the service context because native
    chunked prefill can consume a long prompt in multiple batches.  Conversely,
    it may exceed one request's context when several requests share a batch.
    Do not conflate this budget with the tokenizer or the prompt/output budget.
    """
    for name, value in (
        ("model max_position_embeddings", model_positions),
        ("max_model_len", max_model_len),
        ("max_num_batched_tokens", max_num_batched_tokens),
        ("max_num_seqs", max_num_seqs),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if max_model_len > model_positions:
        raise ValueError("max_model_len exceeds the model position limit")
    if max_num_batched_tokens < max_num_seqs:
        raise ValueError("batch token budget must cover max_num_seqs")


SMOLVLM_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.json",
)
SMOLVLM_WEIGHTS_SHA256 = "dcc8f4c00d30d70bb3028a1bfc373e1b1972e25919f8788183cae4ae72431ce2"


def build_smolvlm_service_bundle(
    model: Path,
    artifact: Path,
    output: Path,
    *,
    max_model_len: int = 2048,
    max_num_batched_tokens: int = 2048,
    max_num_seqs: int = 4,
) -> Path:
    """Package the pinned SmolVLM model without its original tokenizer/map."""
    model, output = Path(model), Path(output)
    config = load_json(model / "config.json")
    if (
        config.get("model_type") != "smolvlm"
        or config.get("architectures") != ["SmolVLMForConditionalGeneration"]
        or file_digest(model / "model.safetensors") != SMOLVLM_WEIGHTS_SHA256
    ):
        raise ValueError("source is not the pinned SmolVLM2-256M-Instruct model")
    model_positions = config["text_config"]["max_position_embeddings"]
    _validate_service_limits(
        model_positions, max_model_len, max_num_batched_tokens, max_num_seqs
    )
    output.mkdir(parents=True, exist_ok=False)
    model_out = output / "model"
    model_out.mkdir()
    for name in SMOLVLM_MODEL_FILES:
        shutil.copyfile(model / name, model_out / name)
    build_tokenizer_deployment(artifact, output / "tokenizer")
    launch = {
        "format": SERVICE_FORMAT,
        "model": "model",
        "tokenizer": "tokenizer",
        "tokenizer_mode": "mixed_bytes",
        "served_model_name": "mixed-tiny",
        "max_model_len": max_model_len,
        "max_num_batched_tokens": max_num_batched_tokens,
        "dtype": "float32",
        "max_num_seqs": max_num_seqs,
        "model_files_sha256": {
            name: file_digest(model_out / name) for name in SMOLVLM_MODEL_FILES
        },
    }
    (output / "launch.json").write_bytes(canonical_json(launch))
    return output


def build_service_bundle(
    model: Path,
    artifact: Path,
    output: Path,
    *,
    max_model_len: int | None = None,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int = 4,
    qwen3_reasoning_ids: dict[str, int] | None = None,
    parser_terminal_bindings: dict | None = None,
    legacy_parser_bindings: dict | None = None,
) -> Path:
    """Package only runtime assets; original tokenizer stays in trusted storage.

    The model checkpoint is copied byte-for-byte, never regenerated between the
    baseline and mixed runs. The service directory has no original tokenizer,
    chat template or permutation table, so startup cannot silently fall back.
    """
    model, output = Path(model), Path(output)
    verify_tiny_model(model)
    model_positions = load_json(model / "config.json")["max_position_embeddings"]
    if max_model_len is None:
        max_model_len = model_positions
    if max_num_batched_tokens is None:
        max_num_batched_tokens = max_model_len
    _validate_service_limits(
        model_positions, max_model_len, max_num_batched_tokens, max_num_seqs
    )
    output.mkdir(parents=True, exist_ok=False)
    model_out = output / "model"
    model_out.mkdir()
    for name in ("config.json", "generation_config.json", "model.safetensors"):
        shutil.copyfile(model / name, model_out / name)
    build_tokenizer_deployment(
        artifact,
        output / "tokenizer",
        qwen3_reasoning_ids=qwen3_reasoning_ids,
        parser_terminal_bindings=parser_terminal_bindings,
        legacy_parser_bindings=legacy_parser_bindings,
    )
    launch = {
        "format": SERVICE_FORMAT,
        "model": "model",
        "tokenizer": "tokenizer",
        "tokenizer_mode": "mixed_bytes",
        "served_model_name": "mixed-tiny",
        "max_model_len": max_model_len,
        "max_num_batched_tokens": max_num_batched_tokens,
        "dtype": "float32",
        "max_num_seqs": max_num_seqs,
        "model_files_sha256": {
            name: file_digest(model_out / name)
            for name in ("config.json", "generation_config.json", "model.safetensors")
        },
    }
    (output / "launch.json").write_bytes(canonical_json(launch))
    return output


def service_command(
    directory: Path,
    port: int,
    *,
    max_model_len: int | None = None,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
) -> list[str]:
    """Validate a bundle and resolve per-process native startup parameters.

    Overrides affect only the returned argv.  They never rewrite the tokenizer,
    profile, model configuration or launch file.  Multiple service instances can
    therefore share exactly one tokenizer directory with different contexts.
    The native renderer and engine still enforce request-level length checks.
    """
    directory = Path(directory).resolve()
    launch = load_json(directory / "launch.json")
    if not isinstance(launch, dict):
        raise ValueError("launch configuration must be an object")  # noqa: TRY004 -- invalid JSON document
    launch_format = launch.get("format")
    if launch_format not in (LEGACY_SERVICE_FORMAT, SERVICE_FORMAT):
        raise ValueError("unsupported launch configuration")
    fields = {
        "format",
        "model",
        "tokenizer",
        "tokenizer_mode",
        "served_model_name",
        "max_model_len",
        "dtype",
        "max_num_seqs",
        "model_files_sha256",
    }
    if launch_format == SERVICE_FORMAT:
        fields.add("max_num_batched_tokens")
    launch = require_keys(launch, fields, "launch configuration")
    if launch["tokenizer_mode"] != "mixed_bytes":
        raise ValueError("unsupported launch configuration")
    if launch["model"] != "model" or launch["tokenizer"] != "tokenizer":
        raise ValueError("unexpected deployment paths")
    if launch["dtype"] != "float32" or launch["served_model_name"] != "mixed-tiny":
        raise ValueError("launch configuration differs from the CPU demo contract")
    if launch_format == LEGACY_SERVICE_FORMAT and (
        launch["max_model_len"] != 512 or launch["max_num_seqs"] != 4
    ):
        raise ValueError("legacy launch configuration differs from the T02 reference")
    model_config = load_json(directory / "model/config.json")
    is_smolvlm = model_config.get("model_type") == "smolvlm"
    expected_model_files = (
        set(SMOLVLM_MODEL_FILES)
        if is_smolvlm
        else {"config.json", "generation_config.json", "model.safetensors"}
    )
    hashes = require_keys(
        launch["model_files_sha256"], expected_model_files, "model file hashes"
    )
    for name, digest in hashes.items():
        if file_digest(directory / "model" / name) != digest:
            raise ValueError("model file checksum mismatch")
    model_positions = (
        model_config["text_config"]["max_position_embeddings"]
        if is_smolvlm
        else model_config["max_position_embeddings"]
    )
    launch_batch_tokens = launch.get("max_num_batched_tokens", 512)
    # Validate recorded defaults before applying overrides.  An override must
    # not hide malformed startup metadata or widen the model's capability.
    _validate_service_limits(
        model_positions,
        launch["max_model_len"],
        launch_batch_tokens,
        launch["max_num_seqs"],
    )
    context = launch["max_model_len"] if max_model_len is None else max_model_len
    batch_tokens = (
        launch_batch_tokens
        if max_num_batched_tokens is None
        else max_num_batched_tokens
    )
    sequences = launch["max_num_seqs"] if max_num_seqs is None else max_num_seqs
    _validate_service_limits(model_positions, context, batch_tokens, sequences)
    verify_deployment(directory / "tokenizer")
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("invalid service port")
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(directory / "model"),
        "--tokenizer",
        str(directory / "tokenizer"),
        "--tokenizer-mode",
        "mixed_bytes",
        "--middleware",
        "mixed_tokenizer.service_guard.MixedRequestGuard",
        "--served-model-name",
        launch["served_model_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        launch["dtype"],
        "--max-model-len",
        str(context),
        "--max-num-seqs",
        str(sequences),
        "--max-num-batched-tokens",
        str(batch_tokens),
        "--enforce-eager",
    ]
    if is_smolvlm:
        command.extend([
            "--limit-mm-per-prompt",
            json.dumps({"image": 2, "video": 1}, separators=(",", ":"), sort_keys=True),
            "--generation-config",
            "vllm",
        ])
    return command


def service_environment() -> dict[str, str]:
    policy = MixedServicePolicy.from_env()
    env = dict(os.environ)
    if env.get("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "0") != "0":
        raise ValueError(
            "Scheme-3 requires unique internal request incarnations; "
            "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION must be 0"
        )
    env.update(
        VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="0",
        MIXED_GRAMMAR_PROCESS_ISOLATION="1",
        MIXED_GRAMMAR_WORKER_MAX_PROCESSES=str(policy.grammar_worker_max_processes),
        VLLM_PLUGINS="mixed_bytes",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    for variable, default in (
        ("VLLM_CPU_KVCACHE_SPACE", "1"),
        ("VLLM_CPU_OMP_THREADS_BIND", "nobind"),
        ("OMP_NUM_THREADS", "2"),
    ):
        env.setdefault(variable, default)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--model", required=True, type=Path)
    build.add_argument("--artifact", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--parser-terminal-bindings", type=Path)
    build.add_argument("--legacy-parser-bindings", type=Path)
    serve = sub.add_parser("serve")
    serve.add_argument("--deployment", required=True, type=Path)
    serve.add_argument("--port", type=int, default=8127)
    for command in (build, serve):
        command.add_argument("--max-model-len", type=int)
        command.add_argument("--max-num-batched-tokens", type=int)
        command.add_argument("--max-num-seqs", type=int)
    args = parser.parse_args()
    if args.command == "build":
        build_service_bundle(
            args.model,
            args.artifact,
            args.output,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=4 if args.max_num_seqs is None else args.max_num_seqs,
            parser_terminal_bindings=(
                load_json(args.parser_terminal_bindings)
                if args.parser_terminal_bindings is not None
                else None
            ),
            legacy_parser_bindings=(
                load_json(args.legacy_parser_bindings)
                if args.legacy_parser_bindings is not None
                else None
            ),
        )
        print(json.dumps({"deployment": str(args.output), "status": "BUILT"}))
    else:
        cmd = service_command(
            args.deployment,
            args.port,
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_seqs=args.max_num_seqs,
        )
        os.execve(cmd[0], cmd, service_environment())


if __name__ == "__main__":
    main()
