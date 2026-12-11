"""Reviewed source profiles for the nine-model functional pre-research matrix."""

from __future__ import annotations

from dataclasses import dataclass

_STANDARD_BPE_OPTIONS = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": "",
    "end_of_word_suffix": "",
    "fuse_unk": False,
    "byte_fallback": False,
    "ignore_merges": False,
}


@dataclass(frozen=True)
class ModelProfile:
    """Immutable trust root and tokenizer-family policy for one source snapshot."""

    name: str
    material_dir: str
    model_id: str
    revision: str
    manifest_sha256: str
    tokenizer_kind: str
    model_vocab_size: int
    bpe_options: dict[str, object] | None = None
    added_policy: str = "none"
    byte_alphabet_policy: str = "complete"


def _hf(
    name: str,
    material_dir: str,
    model_id: str,
    revision: str,
    manifest_sha256: str,
    model_vocab_size: int,
    *,
    bpe_options: dict[str, object] | None = None,
    added_policy: str = "none",
    byte_alphabet_policy: str = "complete",
) -> ModelProfile:
    return ModelProfile(
        name=name,
        material_dir=material_dir,
        model_id=model_id,
        revision=revision,
        manifest_sha256=manifest_sha256,
        tokenizer_kind="hf_bytelevel_bpe",
        model_vocab_size=model_vocab_size,
        bpe_options=dict(_STANDARD_BPE_OPTIONS if bpe_options is None else bpe_options),
        added_policy=added_policy,
        byte_alphabet_policy=byte_alphabet_policy,
    )


def _tiktoken(
    name: str,
    material_dir: str,
    model_id: str,
    revision: str,
    manifest_sha256: str,
) -> ModelProfile:
    return ModelProfile(
        name=name,
        material_dir=material_dir,
        model_id=model_id,
        revision=revision,
        manifest_sha256=manifest_sha256,
        tokenizer_kind="tiktoken",
        model_vocab_size=163840,
        added_policy="reserved_256",
    )


_GLM_BPE_OPTIONS = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "fuse_unk": False,
    "byte_fallback": False,
    "ignore_merges": True,
}
_DEEPSEEK_BPE_OPTIONS = {
    "type": "BPE",
    "dropout": None,
    "unk_token": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "fuse_unk": False,
    "byte_fallback": False,
}
_SMOL_BPE_OPTIONS = {
    **_STANDARD_BPE_OPTIONS,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
}
_MINIMAX_BPE_OPTIONS = {
    key: value for key, value in _STANDARD_BPE_OPTIONS.items() if key != "ignore_merges"
}

PROFILES = {
    profile.name: profile
    for profile in (
        _hf(
            "qwen36-27b",
            "Qwen3.6-27B",
            "Qwen/Qwen3.6-27B",
            "1cda14dd71a3f47115850eb790f416f165da1cb5",
            "3477252630318507f2b680da99ae722e58a109ae704879b99551826748f30471",
            248320,
            added_policy="config_overlay",
        ),
        _hf(
            "qwen38-27b-current",
            "Qwen3.8-27B",
            "Qwen/Qwen3.8-27B",
            "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
            "7b5c3544082ba461485c355b1b234a5064f0bc6aa1d3d1b12016ec01c26ad2f0",
            248320,
        ),
        _hf(
            "glm52",
            "GLM-5.2",
            "zai-org/GLM-5.2",
            "cf457fa734ab149ffef225f80893eb38c6ff5cdc",
            "8c7012884a8006f3aaa8f70d3c967a604f84ba13d42b3442e449aeefd53fe7f9",
            154880,
            bpe_options=_GLM_BPE_OPTIONS,
        ),
        _hf(
            "glm53",
            "GLM-5.3",
            "zai-org/GLM-5.3",
            "ba32f8c19c8738e2c57c71798c601d477a7bf844",
            "a9c98039d6dd612cfc8fe967a32b2c00b47c34c2b26c4b8a9fda7230582e4a32",
            154880,
            bpe_options=_GLM_BPE_OPTIONS,
        ),
        _hf(
            "deepseek-v4-flash",
            "DeepSeek-V4-Flash",
            "deepseek-ai/DeepSeek-V4-Flash",
            "60d8d70770c6776ff598c94bb586a859a38244f1",
            "c1096ebc76dff734e6a4528147fe1bbdd9168dc1eac780010b115573c84e0104",
            129280,
            bpe_options=_DEEPSEEK_BPE_OPTIONS,
            added_policy="special_overlay_0_1_2",
        ),
        _hf(
            "deepseek-v41-flash",
            "DeepSeek-V4.1-Flash",
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "314113f8a7dadb388215396ba5fbee2c610a04d6",
            "f8125a3b137cb67514a60a48a256b3e246e4fa09db449962cd6f3ba31debd813",
            129280,
            bpe_options=_DEEPSEEK_BPE_OPTIONS,
            added_policy="special_overlay_0_1_2",
        ),
        _hf(
            "smolvlm2-256m-instruct",
            "SmolVLM2-256M-Instruct",
            "HuggingFaceTB/SmolVLM2-256M-Instruct",
            "9cda5c165b28c68a52e9bb542d2b89f0f6963709",
            "c6a7b96f51a4b03d8bb780c84aacd50d5ebf65996e8f0157bcf43b7d1f08bbca",
            49280,
            bpe_options=_SMOL_BPE_OPTIONS,
            added_policy="exact_model_overlap",
            byte_alphabet_policy="smol_native_235",
        ),
        _tiktoken(
            "kimi-k26",
            "Kimi-K2.6",
            "moonshotai/Kimi-K2.6",
            "7eb5002f6aadc958aed6a9177b7ed26bb94011bb",
            "71b77888ba74d3159d0e90eee32504b5ff398d9cdef09a073d07a350ac728a51",
        ),
        _tiktoken(
            "kimi-k3",
            "Kimi-K3",
            "moonshotai/Kimi-K3",
            "c7945ea0e737dcaddd22c68ddb7639b1407c081c",
            "c07533c25928071830a57e7f51fa1db2402afe78c9a4043b00bee66fa532645c",
        ),
        _hf(
            "minimax-m3",
            "MiniMax-M3",
            "MiniMaxAI/MiniMax-M3",
            "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe",
            "4420ccdb63b42ddbe6549efc754d28cfbfa45d3939df5660866c0e2d82d3a1d1",
            200064,
            bpe_options=_MINIMAX_BPE_OPTIONS,
        ),
    )
}


def resolve_profile(profile: str | ModelProfile) -> ModelProfile:
    if isinstance(profile, ModelProfile):
        if PROFILES.get(profile.name) != profile:
            raise ValueError("unregistered model profile")
        return profile
    try:
        return PROFILES[profile]
    except KeyError as error:
        raise ValueError(f"unknown model profile: {profile}") from error
