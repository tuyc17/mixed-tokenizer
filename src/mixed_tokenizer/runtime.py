"""Runtime-only mixed byte tokenizer, with no original vocabulary or permutation.

This is intentionally not an HF AutoTokenizer replacement. Unicode processing,
chat templates and added-token recognition belong to a trusted frontend. The
runtime accepts only bytes segments whose boundaries that frontend has fixed.
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from uuid import UUID

from .bpe import ByteBPE, MergeRule
from .codec import (
    decode_bytes,
    digest_json,
    load_json,
    require_int,
    require_keys,
    require_sha256,
)

FORMAT = "mixed-byte-bpe-v1"
PAYLOAD_KEYS = {
    "format",
    "profile_id",
    "source",
    "model_vocab_size",
    "ordinary_vocab",
    "merges",
    "added_tokens",
    "control_ids",
    "input_contract",
    "permutation_commitment",
}
ADDED_FLAGS = {"special", "normalized", "single_word", "lstrip", "rstrip"}
CONTROL_ROLES = {
    "tokenizer_eos",
    "model_eos",
    "generation_eos",
    "generation_bos",
    "generation_pad",
}


def validate_profile_id(value: object) -> str:
    """Require a random, opaque UUID4 identifier, independent of table contents."""
    if not isinstance(value, str):
        raise ValueError("invalid profile identifier")
    try:
        parsed = UUID(value)
    except ValueError:
        raise ValueError("invalid profile identifier") from None
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError("profile identifier must be a canonical UUID4")
    return value


def _require_list(value: object, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def validate_mixed_engine_terminal_ids(
    control_ids: Mapping[str, object],
    effective_engine_eos: object,
    *,
    require_declared_generation: bool = True,
) -> tuple[list[int], int]:
    """Validate artifact roles against the effective engine generation EOS."""
    if type(effective_engine_eos) is int:
        engine = [effective_engine_eos]
    elif isinstance(effective_engine_eos, (list, tuple)):
        engine = list(effective_engine_eos)
    else:
        raise ValueError("effective mixed-engine generation EOS must be a nonempty integer list")
    if not engine or any(type(token) is not int for token in engine):
        raise ValueError("effective mixed-engine generation EOS must be a nonempty integer list")
    artifact = control_ids.get("generation_eos")
    if not isinstance(artifact, (list, tuple)):
        raise ValueError("artifact-declared generation EOS must be a nonempty integer list")
    artifact = list(artifact)
    if type(require_declared_generation) is not bool:
        raise TypeError("require_declared_generation must be bool")
    if (require_declared_generation and not artifact) or any(
        type(token) is not int for token in artifact
    ):
        raise ValueError("artifact-declared generation EOS must be a nonempty integer list")
    matcher = control_ids.get("tokenizer_eos")
    if not isinstance(matcher, (list, tuple)):
        raise ValueError("artifact tokenizer EOS must be a nonempty integer list")
    matcher = list(matcher)
    if not matcher or any(type(token) is not int for token in matcher):
        raise ValueError("artifact tokenizer EOS must be a nonempty integer list")
    if len(matcher) != 1:
        raise ValueError("mixed Guidance requires one tokenizer EOS")
    if not set(artifact).issubset(engine):
        raise ValueError(
            "artifact-declared generation EOS is not a subset of effective mixed-engine EOS"
        )
    if matcher[0] not in engine:
        raise ValueError("tokenizer EOS is not in effective mixed-engine EOS")
    return engine, matcher[0]


class MixedTokenizer:
    """Validated snapshot of a mixed vocabulary and its original-ID BPE rules.

    There is deliberately no ``encode(str)`` or ``decode(...)->str`` API. Such an
    API could accidentally run original Unicode rules over permuted bytes or
    replace invalid UTF-8. ``token_bytes`` is raw lookup only; it does not apply
    stop/control logic and never drops an added token based on its HF flag.
    """

    @classmethod
    def from_file(
        cls, path: Path, *, expected_digest: str | None = None
    ) -> MixedTokenizer:
        return cls(load_json(path), expected_digest=expected_digest)

    def __init__(self, envelope: object, *, expected_digest: str | None = None) -> None:
        envelope = require_keys(envelope, {"payload", "sha256"}, "artifact envelope")
        raw_payload = envelope["payload"]
        optional_keys = {
            "bpe_ignore_merges",
            "added_overlap_policy",
            "byte_alphabet_policy",
            "smolvlm_media",
            "smolvlm_video",
        }
        payload_keys = PAYLOAD_KEYS | (
            optional_keys & set(raw_payload)
            if isinstance(raw_payload, dict)
            else set()
        )
        payload = require_keys(raw_payload, payload_keys, "artifact payload")
        supplied_digest = require_sha256(envelope["sha256"], "artifact checksum")
        digest = digest_json(payload)
        if not hmac.compare_digest(supplied_digest, digest):
            raise ValueError("artifact checksum mismatch")
        if expected_digest is not None:
            require_sha256(expected_digest, "expected digest")
            if not hmac.compare_digest(expected_digest, digest):
                raise ValueError("artifact does not match the expected digest")
        if (
            payload["format"] != FORMAT
            or payload["input_contract"] != "canonical-presegmented-bytes-v1"
        ):
            raise ValueError("unsupported artifact format or input contract")
        self._profile_id = validate_profile_id(payload["profile_id"])
        commitment = require_sha256(
            payload["permutation_commitment"], "permutation commitment"
        )
        self._permutation_commitment = commitment
        source = require_keys(
            payload["source"],
            {"model_id", "revision", "files_sha256"},
            "source binding",
        )
        if not all(
            isinstance(source[key], str) and source[key]
            for key in ("model_id", "revision")
        ):
            raise ValueError("invalid source identity")
        if not isinstance(source["files_sha256"], dict) or not source["files_sha256"]:
            raise ValueError("missing source file bindings")
        # Native TikToken artifacts use the reviewed vLLM adapter whose
        # LLGuidance tokenizer exposes the full generation-EOS union. This is a
        # source-format capability, not a profile-name allowlist.
        self._native_tiktoken = "effective_tiktoken.json" in source["files_sha256"]
        for filename, checksum in source["files_sha256"].items():
            if (
                not isinstance(filename, str)
                or not isinstance(checksum, str)
                or len(checksum) != 64
            ):
                raise ValueError("invalid source checksum binding")
            if any(char not in "0123456789abcdef" for char in checksum):
                raise ValueError("invalid source checksum binding")
        width = require_int(
            payload["model_vocab_size"], "model vocabulary width", 1 << 24
        )
        if width == 0:
            raise ValueError("model vocabulary must be nonempty")

        raw_by_id: dict[int, bytes] = {}
        ordinary_by_bytes: dict[bytes, int] = {}
        for row in _require_list(payload["ordinary_vocab"], "ordinary vocabulary"):
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError("invalid ordinary vocabulary row")
            token_id = require_int(row[0], "ordinary token ID", width)
            token_bytes = decode_bytes(row[1])
            if (
                not token_bytes
                or token_id in raw_by_id
                or token_bytes in ordinary_by_bytes
            ):
                raise ValueError("empty or duplicate ordinary vocabulary entry")
            raw_by_id[token_id] = token_bytes
            ordinary_by_bytes[token_bytes] = token_id
        # Preserve each reviewed tokenizer's actual native alphabet. Missing
        # entries remain unencodable; no substitute token IDs are invented.
        missing_bytes = {
            byte for byte in range(256) if bytes([byte]) not in ordinary_by_bytes
        }
        alphabet_policy = payload.get("byte_alphabet_policy", "complete")
        expected_missing = {
            "complete": set(),
            # The trusted builder binds the exact original missing set. After
            # permutation only its reviewed cardinality remains observable.
            "smol_native_235": None,
        }
        expected = expected_missing.get(alphabet_policy)
        if alphabet_policy not in expected_missing or (
            len(missing_bytes) != 21
            if expected is None
            else missing_bytes != expected
        ):
            raise ValueError("ordinary vocabulary alphabet does not match its policy")

        rules: list[MergeRule] = []
        for index, row in enumerate(_require_list(payload["merges"], "merges")):
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError("invalid merge row")
            left, right, result, rank = (
                require_int(value, "merge field") for value in row
            )
            if rank != index or any(
                value not in raw_by_id for value in (left, right, result)
            ):
                raise ValueError("merge rank or ordinary-ID reference mismatch")
            rules.append(MergeRule(raw_by_id[left], raw_by_id[right], rank, result))
        self._bpe = ByteBPE(
            ordinary_by_bytes,
            rules,
            ignore_merges=payload.get("bpe_ignore_merges", False),
        )
        self._ordinary_count = len(raw_by_id)

        added_ids: set[int] = set()
        special_ids: set[int] = set()
        for row in _require_list(payload["added_tokens"], "added tokens"):
            row = require_keys(row, {"id", "bytes", "flags"}, "added token")
            token_id = require_int(row["id"], "added token ID", width)
            token_bytes = decode_bytes(row["bytes"])
            flags = require_keys(row["flags"], ADDED_FLAGS, "added token flags")
            if any(type(value) is not bool for value in flags.values()):
                raise ValueError("added token flags must be booleans")
            if token_id in added_ids or not token_bytes:
                raise ValueError("duplicate added ID or empty added token")
            if token_id in raw_by_id:
                if (
                    payload.get("added_overlap_policy") != "exact_model_overlap"
                    or raw_by_id[token_id] != token_bytes
                ):
                    raise ValueError("added/model overlap must be exact and explicit")
            # Added entries use their literal UTF-8 bytes, permuted offline.
            # Their bytes may equal an ordinary token's bytes: IDs/kinds remain
            # distinct, so never deduplicate the combined table by byte string.
            raw_by_id[token_id] = token_bytes
            added_ids.add(token_id)
            if flags["special"]:
                special_ids.add(token_id)

        if "added_overlap_policy" in payload and payload["added_overlap_policy"] not in {
            "exact_model_overlap"
        }:
            raise ValueError("unsupported added/model overlap policy")
        media = payload.get("smolvlm_media")
        if media is not None:
            media = require_keys(
                media,
                {
                    "image_token_id",
                    "fake_image_token_id",
                    "global_image_token_id",
                    "end_of_utterance_id",
                    "newline_token_id",
                    "row_col_ids",
                },
                "SmolVLM media controls",
            )
            for role in (
                "image_token_id",
                "fake_image_token_id",
                "global_image_token_id",
                "end_of_utterance_id",
                "newline_token_id",
            ):
                require_int(media[role], role, width)
                if media[role] not in raw_by_id:
                    raise ValueError("SmolVLM control has no token bytes")
            if (
                not isinstance(media["row_col_ids"], list)
                or len(media["row_col_ids"]) != 36
                or len(set(media["row_col_ids"])) != 36
            ):
                raise ValueError("SmolVLM row/col control layout mismatch")
            for token_id in media["row_col_ids"]:
                require_int(token_id, "row/col token ID", width)
                if token_id not in added_ids:
                    raise ValueError("row/col controls must be added tokens")
            for role in (
                "image_token_id",
                "fake_image_token_id",
                "global_image_token_id",
                "end_of_utterance_id",
            ):
                if media[role] not in added_ids:
                    raise ValueError("SmolVLM media marker must be an added token")
            if media["newline_token_id"] in added_ids:
                raise ValueError("newline must remain on the ordinary BPE path")
            self.smolvlm_media = MappingProxyType(dict(media))
        else:
            self.smolvlm_media = None
        video = payload.get("smolvlm_video")
        video_target_bytes = None
        video_target_ids = None
        if video is not None:
            if media is None:
                raise ValueError("SmolVLM video controls require image controls")
            video = require_keys(
                video,
                {
                    "intro_prefix_ids",
                    "frame_prefix_ids",
                    "outro_ids",
                    "target_ids",
                    "target_mixed_bytes_b64",
                },
                "SmolVLM video controls",
            )
            expected_intro_keys = {
                f"{frames}:{duration}"
                for frames in range(1, 5)
                for duration in range(60)
            }
            intro = video["intro_prefix_ids"]
            if not isinstance(intro, dict) or set(intro) != expected_intro_keys:
                raise ValueError("SmolVLM video intro layout mismatch")
            if (
                not isinstance(video["frame_prefix_ids"], list)
                or len(video["frame_prefix_ids"]) != 60
            ):
                raise ValueError("SmolVLM video timestamp layout mismatch")
            sequences = [
                *intro.values(),
                *video["frame_prefix_ids"],
                video["outro_ids"],
                video["target_ids"],
            ]
            for sequence in sequences:
                if not isinstance(sequence, list) or not sequence:
                    raise ValueError("SmolVLM video token sequence must be nonempty")
                for token_id in sequence:
                    require_int(token_id, "SmolVLM video token ID", width)
                    if token_id in added_ids:
                        raise ValueError("video text components must use ordinary IDs")
            video_target_bytes = decode_bytes(video["target_mixed_bytes_b64"])
            if not video_target_bytes:
                raise ValueError("video target bytes must not be empty")
            video_target_ids = tuple(video["target_ids"])
            self.smolvlm_video = MappingProxyType({
                "intro_prefix_ids": MappingProxyType({
                    key: tuple(value) for key, value in intro.items()
                }),
                "frame_prefix_ids": tuple(
                    tuple(value) for value in video["frame_prefix_ids"]
                ),
                "outro_ids": tuple(video["outro_ids"]),
                "target_ids": video_target_ids,
            })
        else:
            self.smolvlm_video = None
        roles = require_keys(payload["control_ids"], CONTROL_ROLES, "control roles")
        controls = {}
        for role, ids in roles.items():
            ids = _require_list(ids, "control IDs")
            for token_id in ids:
                require_int(token_id, "control ID", width)
                if token_id not in raw_by_id:
                    raise ValueError("control ID has no real vocabulary entry")
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate control ID")
            controls[role] = tuple(ids)
        if video_target_ids is not None:
            if tuple(self._bpe.encode_segment(video_target_bytes)) != video_target_ids:
                raise ValueError("video target bytes/IDs disagree")
            self.video_target_bytes = video_target_bytes
        else:
            self.video_target_bytes = None
        self._raw_by_id = MappingProxyType(raw_by_id)
        self._added_ids = frozenset(added_ids)
        self._special_ids = frozenset(special_ids)
        self._controls = MappingProxyType(controls)
        self._width = width
        self._digest = digest

    @property
    def profile_id(self) -> str:
        return self._profile_id

    @property
    def artifact_digest(self) -> str:
        return self._digest

    @property
    def permutation_commitment(self) -> str:
        return self._permutation_commitment

    @property
    def model_vocab_size(self) -> int:
        return self._width

    @property
    def real_token_count(self) -> int:
        return len(self._raw_by_id)

    @property
    def native_tiktoken(self) -> bool:
        """Whether the bound source uses the native-TikToken serving adapter."""
        return self._native_tiktoken

    @property
    def control_ids(self) -> MappingProxyType:
        """Numeric configuration roles; this is not an XGrammar classification."""
        return self._controls

    @property
    def vocab_bytes(self) -> MappingProxyType:
        """Read-only original-ID to mixed-bytes view for deployment adapters."""
        return self._raw_by_id

    @property
    def added_ids(self) -> frozenset[int]:
        return self._added_ids

    @property
    def special_ids(self) -> frozenset[int]:
        """HF special identity, deliberately distinct from EOS/stop roles."""
        return self._special_ids

    def encode_segment(self, mixed_bytes: bytes) -> list[int]:
        """Run BPE inside one canonical segment; never scan for added markers."""
        return self._bpe.encode_segment(mixed_bytes)

    def encode_segments(self, segments: list[bytes] | tuple[bytes, ...]) -> list[int]:
        """Keep trusted segment boundaries; joining them can change the IDs."""
        if not isinstance(segments, (list, tuple)):
            raise TypeError("segments must be a list or tuple of bytes")
        result = []
        for segment in segments:
            result.extend(self.encode_segment(segment))
        return result

    def accept_added_id(self, token_id: int) -> int:
        """Validate an explicit added-token event identified by the frontend.

        This does not infer EOS, apply templates, or recognize a marker spelling
        in an ordinary segment. Such text must stay on the ordinary BPE path.
        """
        require_int(token_id, "added token ID", self._width)
        if token_id not in self._added_ids:
            raise ValueError("ID is not an explicit added token")
        return token_id

    def token_bytes(self, token_id: int) -> bytes:
        """Return exact mixed bytes; padding or invalid IDs are rejected."""
        require_int(token_id, "output token ID", self._width)
        try:
            return self._raw_by_id[token_id]
        except KeyError:
            raise ValueError("output token ID has no byte representation") from None
