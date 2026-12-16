"""CPU demo startup settings, independent of the mixed tokenizer assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from .codec import canonical_json, load_json, parse_json, require_keys
from .deployment import (
    build_tokenizer_deployment,
    file_digest,
    load_deployment,
    verify_deployment,
)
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



def _validate_mixed_parser_name(value, field):
    if not isinstance(value, str) or not value.startswith("mixed_") or len(value) <= 6:
        raise ValueError(f"{field} must be a supported mixed parser name")
    return value


def _preflight_parser_bindings(
    config: dict,
    reasoning_parser: str | None,
    enable_auto_tool_choice: bool,
    tool_call_parser: str | None,
) -> None:
    """Check actual binding roles before exposing parser startup switches."""
    if not isinstance(config, dict):
        raise ValueError("tokenizer config must be an object")
    if type(enable_auto_tool_choice) is not bool:
        raise ValueError("enable_auto_tool_choice must be a bool")
    if enable_auto_tool_choice != (tool_call_parser is not None):
        raise ValueError("auto tool choice and tool_call_parser must be provided together")
    if reasoning_parser is not None:
        _validate_mixed_parser_name(reasoning_parser, "reasoning_parser")
    if tool_call_parser is not None:
        _validate_mixed_parser_name(tool_call_parser, "tool_call_parser")
    if (
        reasoning_parser is not None
        and tool_call_parser is not None
        and reasoning_parser != tool_call_parser
    ):
        raise ValueError("one superset deployment requires the same reasoning/tool parser family")
    names = {reasoning_parser, tool_call_parser} - {None}
    if not names:
        return
    supported = {
        "mixed_qwen3": "qwen3",
        "mixed_glm47": "glm47_moe",
        "mixed_deepseek_v4": "deepseek_v4",
        "mixed_deepseek_v41": "deepseek_v41",
        "mixed_kimi_k2": "kimi_k2",
        "mixed_kimi_k3": "kimi_k3",
        "mixed_minimax_m3": "minimax_m3",
    }
    name = next(iter(names))
    native = supported.get(name)
    if native is None:
        raise ValueError(f"unsupported mixed parser: {name}")
    generic_envelope = config.get("parser_terminal_bindings", {})
    legacy_envelope = config.get("legacy_parser_bindings", {})
    if not isinstance(generic_envelope, dict) or not isinstance(legacy_envelope, dict):
        raise ValueError("invalid parser binding envelope")
    generic_configs = generic_envelope.get("configs", {})
    legacy_configs = legacy_envelope.get("configs", {})
    if not isinstance(generic_configs, dict) or not isinstance(legacy_configs, dict):
        raise ValueError("invalid parser binding config set")
    generic = generic_configs.get(native)
    legacy = legacy_configs.get(native)
    if generic is not None and not isinstance(generic, dict):
        raise ValueError("invalid generic parser binding")
    if legacy is not None and not isinstance(legacy, dict):
        raise ValueError("invalid legacy parser binding")
    if reasoning_parser is not None:
        if name == "mixed_kimi_k3":
            roles = set((legacy or {}).get("roles", {}))
            if not {"think_open", "think_close", "response_open", "response_close", "message_close"}.issubset(roles):
                raise ValueError("mixed_kimi_k3 reasoning bindings are incomplete")
        elif name == "mixed_minimax_m3":
            roles = set((legacy or {}).get("roles", {}))
            if not {"think_start", "think_end"}.issubset(roles):
                raise ValueError("mixed_minimax_m3 reasoning bindings are missing")
        elif not isinstance(generic, dict) or not generic.get("token_id_terminal_sequences"):
            if not (name == "mixed_qwen3" and isinstance(config.get("qwen3_reasoning_token_ids"), dict)):
                raise ValueError(f"{name} reasoning bindings are missing")
    if tool_call_parser is not None:
        if name == "mixed_kimi_k3":
            from .legacy_bindings import KIMI_K3_TOOL_ROLES

            roles = set((legacy or {}).get("roles", {}))
            if not KIMI_K3_TOOL_ROLES.issubset(roles):
                raise ValueError("mixed_kimi_k3 requires the full tool-role superset")
        else:
            terminals = set((generic or {}).get("terminals", {}))
            if not {"TOOL_START", "TOOL_END"}.issubset(terminals):
                raise ValueError(f"{name} tool bindings are missing")

def service_command(
    directory: Path,
    port: int,
    *,
    max_model_len: int | None = None,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    reasoning_parser: str | None = None,
    enable_auto_tool_choice: bool = False,
    tool_call_parser: str | None = None,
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
    _, deployment_blobs = load_deployment(directory / "tokenizer")
    if reasoning_parser is not None or enable_auto_tool_choice or tool_call_parser is not None:
        tokenizer_config = parse_json(deployment_blobs["tokenizer_config.json"])
        _preflight_parser_bindings(
            tokenizer_config, reasoning_parser, enable_auto_tool_choice, tool_call_parser
        )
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
    if reasoning_parser is not None:
        command.extend(["--reasoning-parser", reasoning_parser])
    if enable_auto_tool_choice:
        command.extend([
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            tool_call_parser,
        ])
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
    serve.add_argument("--reasoning-parser")
    serve.add_argument("--enable-auto-tool-choice", action="store_true")
    serve.add_argument("--tool-call-parser")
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
            reasoning_parser=args.reasoning_parser,
            enable_auto_tool_choice=args.enable_auto_tool_choice,
            tool_call_parser=args.tool_call_parser,
        )
        os.execve(cmd[0], cmd, service_environment())


if __name__ == "__main__":
    main()
