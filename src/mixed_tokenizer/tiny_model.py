"""Build a fixed random Qwen3.5 attention-only test model, not a trained model.

The source Qwen3.8-27B tokenizer, added IDs and generation control IDs are kept
unchanged.  The output uses vLLM's existing ``Qwen3_5ForCausalLM`` implementation
with one full-attention layer.  No model forward or platform plugin is supplied
here.  This exercises that attention subpath, not the original hybrid/vision/MTP
architecture, model quality, or 910B3 execution.

Native and mixed-input experiments must load the *same generated weight bytes*
and record their SHA-256.  Separate deployment directories are allowed: the
mixed service copies the weights/config but supplies its own mixed tokenizer,
without copying the original tokenizer assets.  A seed is useful for reproducing
a build in the same library environment; it does not replace weight verification.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .codec import canonical_json
from .reference import MODEL_ID, REVISION, SOURCE_SHA256, load_reference

VLLM_COMMIT = "5df63a7203cdb9328d824a27b682e77c7b9928be"
DEFAULT_SEED = 20261111
VOCAB_SIZE = 248320
HIDDEN_SIZE = 32
HEAD_DIM = 32
INTERMEDIATE_SIZE = 64
MAX_POSITIONS = 512
LEGACY_FORMAT = "qwen-full-vocab-random-attention-v1"
FORMAT = "qwen-full-vocab-random-attention-v2"


@dataclass(frozen=True)
class TinyModelBuild:
    """Paths and measured sizes of an immutable test-model deployment."""

    directory: Path
    weights_path: Path
    manifest_path: Path
    weights_sha256: str
    parameter_count: int
    tensor_bytes: int
    weights_file_bytes: int


def make_config(
    original_config: dict, *, max_position_embeddings: int = MAX_POSITIONS
) -> dict:
    """Derive the small text-only config without changing the token ID space.

    head_dim=32 is the smallest supported CPU_ATTN head size in fixed vLLM.
    The original quarter-head rotary fraction gives rotary_dim=8 here, so
    mrope_section=[2,1,1] sums to rotary_dim/2.  Query output gating, Q/K norm,
    Gemma-style RMSNorm, SiLU MLP, and untied embedding/head remain enabled.

    The config is flat ``qwen3_5_text`` rather than a multimodal wrapper.  With
    layer_types=['full_attention'], fixed ModelConfig.is_hybrid returns False;
    no Gated DeltaNet layer or vision tower needs to be instantiated.

    The context capability belongs to this model configuration, not its
    tokenizer or tensor shapes.  RoPE has no learned position table here, so
    changing this value does not consume random numbers or change any weight.
    Keep the source model's declared range rather than inventing a larger
    positional capability for the test model.
    """
    text = copy.deepcopy(original_config["text_config"])
    if text["vocab_size"] != VOCAB_SIZE or text["model_type"] != "qwen3_5_text":
        raise ValueError("tiny model requires the pinned Qwen text configuration")
    if (
        type(max_position_embeddings) is not int
        or not 0 < max_position_embeddings <= text["max_position_embeddings"]
    ):
        raise ValueError("max_position_embeddings must fit the source model range")
    text.update(
        architectures=["Qwen3_5ForCausalLM"],
        dtype="float32",
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=HEAD_DIM,
        layer_types=["full_attention"],
        full_attention_interval=1,
        max_position_embeddings=max_position_embeddings,
        tie_word_embeddings=False,
        # These unused config fields are kept valid for shared config readers.
        # There is no linear-attention or MTP layer in the checkpoint.
        linear_key_head_dim=HEAD_DIM,
        linear_value_head_dim=HEAD_DIM,
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        mtp_num_hidden_layers=0,
    )
    text["rope_parameters"]["mrope_section"] = [2, 1, 1]
    return text


def tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Return standard HF checkpoint names and exact tensor dimensions.

    q_proj includes the attention output gate: twice one head's width.  Norm
    weights use the Qwen/Gemma offset convention (effective scale is 1+weight).
    There are no biases because the pinned configuration disables them.
    """
    prefix = "model.layers.0"
    return {
        "model.embed_tokens.weight": (VOCAB_SIZE, HIDDEN_SIZE),
        f"{prefix}.input_layernorm.weight": (HIDDEN_SIZE,),
        f"{prefix}.post_attention_layernorm.weight": (HIDDEN_SIZE,),
        f"{prefix}.self_attn.q_proj.weight": (2 * HEAD_DIM, HIDDEN_SIZE),
        f"{prefix}.self_attn.k_proj.weight": (HEAD_DIM, HIDDEN_SIZE),
        f"{prefix}.self_attn.v_proj.weight": (HEAD_DIM, HIDDEN_SIZE),
        f"{prefix}.self_attn.o_proj.weight": (HIDDEN_SIZE, HEAD_DIM),
        f"{prefix}.self_attn.q_norm.weight": (HEAD_DIM,),
        f"{prefix}.self_attn.k_norm.weight": (HEAD_DIM,),
        f"{prefix}.mlp.gate_proj.weight": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
        f"{prefix}.mlp.up_proj.weight": (INTERMEDIATE_SIZE, HIDDEN_SIZE),
        f"{prefix}.mlp.down_proj.weight": (HIDDEN_SIZE, INTERMEDIATE_SIZE),
        "model.norm.weight": (HIDDEN_SIZE,),
        "lm_head.weight": (VOCAB_SIZE, HIDDEN_SIZE),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_tiny_model(
    source_dir: Path,
    output_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    max_position_embeddings: int = MAX_POSITIONS,
) -> TinyModelBuild:
    """Write a single-shard FP32 safetensors model and a measured manifest.

    The random generator is a local CPU generator, never the process-global
    RNG.  Linear/embedding weights are N(0, 0.02); offset RMSNorm weights are
    zero (unit effective scales), matching the model's norm convention.
    Tensor order is fixed by sorted checkpoint names.  Full padding rows are
    retained too: a test sampler must report or explicitly handle padding IDs,
    not silently resize the vocabulary or edit the weights.

    The destination must not exist.  The manifest is written last; a failed
    build without a manifest is not a usable deployment.  No trained weights
    are read or downloaded.  Torch and safetensors are imported only here.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    reference = load_reference(source_dir)
    config_raw = (source_dir / "config.json").read_bytes()
    if hashlib.sha256(config_raw).hexdigest() != SOURCE_SHA256["config.json"]:
        raise ValueError("source checksum mismatch: config.json")
    original = json.loads(config_raw)
    config = make_config(original, max_position_embeddings=max_position_embeddings)

    # Capture and verify exact source buffers before copying them; no unverified
    # second read may quietly change the tokenizer after source validation.
    asset_bytes = {}
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    ):
        raw = (source_dir / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256[filename]:
            raise ValueError(f"source checksum mismatch: {filename}")
        asset_bytes[filename] = raw
    import safetensors
    import torch
    from safetensors.torch import save_file

    generator = torch.Generator(device="cpu").manual_seed(seed)
    state = {}
    for name, shape in sorted(tensor_shapes().items()):
        if len(shape) == 1:
            value = torch.zeros(shape, dtype=torch.float32, device="cpu")
        else:
            value = torch.randn(
                shape, generator=generator, dtype=torch.float32, device="cpu"
            )
            value.mul_(0.02)
        state[name] = value.contiguous()
    parameters = sum(value.numel() for value in state.values())
    tensor_bytes = sum(value.numel() * value.element_size() for value in state.values())
    output_dir.mkdir(parents=False, exist_ok=False)
    (output_dir / "config.json").write_bytes(canonical_json(config))
    for filename, raw in asset_bytes.items():
        (output_dir / filename).write_bytes(raw)
    weights_path = output_dir / "model.safetensors"
    save_file(state, str(weights_path), metadata={"format": "pt"})
    weights_sha256 = _sha256(weights_path)
    files = {path.name: _sha256(path) for path in sorted(output_dir.iterdir())}
    manifest = {
        "format": FORMAT,
        "purpose": "random full-vocabulary Qwen full-attention subpath test only",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "vllm_commit": VLLM_COMMIT,
        "seed": seed,
        "max_position_embeddings": max_position_embeddings,
        "torch_version": torch.__version__,
        "safetensors_version": safetensors.__version__,
        "dtype": "float32",
        "parameter_count": parameters,
        "tensor_bytes": tensor_bytes,
        "weights_file_bytes": weights_path.stat().st_size,
        "weights_sha256": weights_sha256,
        "tensor_shapes": {name: list(value.shape) for name, value in state.items()},
        "model_vocab_size": VOCAB_SIZE,
        "ordinary_token_count": len(reference.vocab),
        "added_token_count": len(reference.tokenizer["added_tokens"]),
        "control_ids": reference.control_ids,
        "files_sha256": files,
        "not_validated_by_build": [
            "vLLM loading or inference",
            "model quality",
            "27B trained weights",
            "hybrid linear-attention layers",
            "vision",
            "MTP",
            "910B3",
        ],
    }
    manifest_path = output_dir / "tiny_model_manifest.json"
    manifest_path.write_bytes(canonical_json(manifest))
    return TinyModelBuild(
        output_dir,
        weights_path,
        manifest_path,
        weights_sha256,
        parameters,
        tensor_bytes,
        weights_path.stat().st_size,
    )


def verify_tiny_model(
    directory: Path, *, expected_weights_sha256: str | None = None
) -> dict:
    """Verify the generated native-baseline directory and return its manifest.

    This is an integrity check against the caller's recorded hash, not a
    signature or an authorization mechanism.  No tensor or tokenizer changes
    are made; missing, modified, or differently bound files fail explicitly.
    A separate mixed-service bundle must retain this weight hash but validate
    its own file manifest, which deliberately excludes the original tokenizer.
    """
    directory = Path(directory)
    manifest = json.loads((directory / "tiny_model_manifest.json").read_bytes())
    manifest_format = manifest.get("format")
    if manifest_format not in (LEGACY_FORMAT, FORMAT):
        raise ValueError("unsupported tiny model manifest")
    expected_files = {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors",
    }
    files = manifest.get("files_sha256", {})
    if set(files) != expected_files:
        raise ValueError("tiny model file manifest mismatch")
    for filename, expected in files.items():
        if _sha256(directory / filename) != expected:
            raise ValueError(f"tiny model checksum mismatch: {filename}")
    # Version 1 implied the original 512-position fixture.  Version 2 records
    # the explicit model capability independently from tokenizer metadata.
    # Existing files and hashes are read only; no migration rewrites a model.
    config = json.loads((directory / "config.json").read_bytes())
    expected_positions = (
        MAX_POSITIONS
        if manifest_format == LEGACY_FORMAT
        else manifest.get("max_position_embeddings")
    )
    if (
        type(expected_positions) is not int
        or expected_positions <= 0
        or config.get("max_position_embeddings") != expected_positions
    ):
        raise ValueError("tiny model context binding mismatch")
    if files["model.safetensors"] != manifest.get("weights_sha256"):
        raise ValueError("tiny model weight binding mismatch")
    if (
        expected_weights_sha256 is not None
        and manifest["weights_sha256"] != expected_weights_sha256
    ):
        raise ValueError("native and mixed runs must use the same weight hash")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-position-embeddings", type=int, default=MAX_POSITIONS)
    args = parser.parse_args()
    result = build_tiny_model(
        args.source_dir,
        args.output_dir,
        seed=args.seed,
        max_position_embeddings=args.max_position_embeddings,
    )
    print(
        json.dumps(
            {
                "directory": str(result.directory),
                "weights_sha256": result.weights_sha256,
                "parameter_count": result.parameter_count,
                "tensor_bytes": result.tensor_bytes,
                "weights_file_bytes": result.weights_file_bytes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
