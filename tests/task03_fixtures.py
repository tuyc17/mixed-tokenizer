"""Approved scheme-3 R3 inputs and independent semantic checks for T03.

The source catalog is the reviewed S3 snapshot, not a scheme-3.1 artifact.
Named P0--P10 permutations reuse the T01 implementation exactly. Optional
seeded permutations are public test data and are never production profiles.

This module imports neither xgrammar nor the candidate translator. Byte
languages use an independent regex implementation; JSON fixtures use a
separate JSON Schema validator. JSON value validation does not claim to be a
byte-prefix oracle for XGrammar's formatting/escaping subset. A successful
semantic check is separate from equality with the unmodified native backend.
"""

from __future__ import annotations

import codecs
import copy
import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from fixtures import profile_tables, seeded_table, swap_table

from mixed_tokenizer.permutation import BytePermutation

CATALOG_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs/design/混淆字节约束解码_方案3_S3测试用例目录.json"
)
CATALOG_SHA256 = "d04d19a6c77e1d0d0dc1d6d4ea55a4a0fd65ec9fd486dec73a46342b4cda1efb"
GRAMMAR_IDS = tuple(f"F{index:02}" for index in range(1, 16))
POSITIVE_IDS = tuple(name for name in GRAMMAR_IDS if name not in {"F13", "F14"})
DIAGNOSTIC_IDS = ("F13", "F14")
PROFILE_IDS = tuple(f"P{index}" for index in range(11))
CYCLE_COUNTS = (0, 1, 2, 31, 32, 127, 128, 129, 257, 4096)
VOCAB_SIZE = 248320
MASK_WORDS = 7760


@lru_cache(maxsize=1)
def _catalog() -> dict[str, Any]:
    """Fail if a different test specification silently replaces the baseline."""
    raw = CATALOG_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CATALOG_SHA256:
        raise ValueError("T03 requires the approved scheme-3 S3 catalog")
    document = json.loads(raw)
    if tuple(item["id"] for item in document["grammar_fixtures"]) != GRAMMAR_IDS:
        raise ValueError("unexpected grammar fixture IDs")
    if tuple(item["id"] for item in document["profiles"]) != PROFILE_IDS:
        raise ValueError("unexpected permutation profile IDs")
    if document["vocab_size"] != VOCAB_SIZE or document["mask_words"] != MASK_WORDS:
        raise ValueError("unexpected target vocabulary dimensions")
    return document


def grammar_fixture(fixture_id: str) -> dict[str, Any]:
    """Return the exact reviewed source and annotations as a fresh object."""
    for item in _catalog()["grammar_fixtures"]:
        if item["id"] == fixture_id:
            return copy.deepcopy(item)
    raise ValueError(f"unknown grammar fixture: {fixture_id}")


def grammar_fixtures() -> dict[str, dict[str, Any]]:
    return {fixture_id: grammar_fixture(fixture_id) for fixture_id in GRAMMAR_IDS}


def profile_definition(profile_id: str) -> dict[str, str]:
    for item in _catalog()["profiles"]:
        if item["id"] == profile_id:
            return dict(item)
    raise ValueError(f"unknown S3 profile: {profile_id}")


def test_permutation(profile_id: str) -> BytePermutation:
    """Use frozen P6--P8 seeds, never replace them with a caller's seed."""
    profile_definition(profile_id)
    return BytePermutation(profile_tables()[profile_id])


# Prevent pytest from interpreting this public fixture factory as a test case.
test_permutation.__test__ = False


def deterministic_test_permutation(seed: str) -> BytePermutation:
    """Additional explicit test seed; not an alias that changes named P0--P10."""
    if not isinstance(seed, str) or not seed:
        raise ValueError("a nonempty explicit public test seed is required")
    return BytePermutation(seeded_table(seed))


def fixed_compile_options() -> dict[str, Any]:
    """The S3 comparison configuration, separate from backend defaults."""
    return {
        "max_threads": 1,
        "cache_enabled": False,
        "any_whitespace": False,
        "indent": None,
        "separators": (",", ":"),
        "strict_mode": True,
        "max_whitespace_cnt": None,
        "any_order": False,
        "compile_options": {},
        "print_converted_ebnf": False,
    }


def _main_permutation() -> BytePermutation:
    table = bytearray(range(256))
    for left, right in ((0x61, 0xFF), (0x62, 0x00), (0x64, 0x10)):
        table[left], table[right] = table[right], table[left]
    return BytePermutation(bytes(table))


@dataclass(frozen=True)
class CompilerFixture:
    """Concrete inputs plus expected observations; never a compiled artifact.

    ``raw_vocab`` omits padding slots deliberately, as the reviewed recipes do.
    ``permutation`` is None when S3 expects the caller to choose a global Pn.
    An expected sigma is an assertion to verify against native construction,
    not permission to overwrite a different native result.
    """

    name: str
    ebnf: str
    raw_vocab: tuple[bytes, ...]
    stop_token_ids: tuple[int, ...]
    vocab_size: int
    ordinary_sigma_ids: tuple[int, ...]
    permutation: BytePermutation | None
    expected: dict[str, Any]


def compiler_fixture(
    name: str,
    *,
    threshold_n: int = 998,
    observer_case: int = 0,
    profile_id: str | None = None,
) -> CompilerFixture:
    """Expand C_* recipes exactly; observer_case is zero-based (0 through 4).

    The named toy mapping is the default for C_MAIN/C_PLAN/C_ASCII. Passing an
    explicit profile_id supports the approved cross-profile test matrix; it
    does not modify raw vocabulary IDs, expected sigma, or source text.
    """
    raw = _catalog()["compiler_fixtures"]
    if name not in {"C_MAIN", "C_PLAN", "C_THRESHOLD", "C_ASCII", "C_OBSERVER"}:
        raise ValueError(f"unknown compiler fixture: {name}")
    expected = copy.deepcopy(raw[name])
    permutation = None
    if name == "C_THRESHOLD":
        if type(threshold_n) is not int or threshold_n not in {998, 999, 1000}:
            raise ValueError("C_THRESHOLD N must be 998, 999, or 1000")
        n = threshold_n
        vocab = (b"a", b"ab") + tuple(
            f"b{index:04d}".encode("ascii") for index in range(n)
        )
        vocab += (b"<eos>", b"")
        stop_ids, vocab_size = (n + 2,), n + 5
        sigma = tuple(range(n + 2))
        ebnf = expected["ebnf"]
        expected.update(
            N=n,
            root_intervals=[(0, 2), (n + 2, n + 2), (n + 2, n + 2)],
            stop_id=n + 2,
            empty_special_id=n + 3,
            padding_ids=[n + 4],
            threshold_event=copy.deepcopy(
                next(x for x in expected["expected_threshold_events"] if x["N"] == n)
            ),
        )
    elif name == "C_OBSERVER":
        if type(observer_case) is not int or not 0 <= observer_case < 5:
            raise ValueError("C_OBSERVER case must be in [0, 4]")
        recipe = expected["frozen_recipe"]
        tail = recipe["tail_sources"][observer_case]
        ebnf = f'root ::= r tail\nr ::= "a" r | "a"\ntail ::= {tail}\n'
        vocab = tuple(bytes.fromhex(value) for value in recipe["raw_vocab_by_id_hex"])
        stop_ids = tuple(recipe["explicit_stop_ids"])
        vocab_size = recipe["vocab_size"]
        sigma = tuple(recipe["ordinary_sigma_ids"])
        expected.update(
            observer_case=observer_case,
            target_id=recipe["subcase_target_ids"][observer_case],
            subcase=copy.deepcopy(expected["subcases"][observer_case]),
            lookahead_result=(
                (True, True),
                (True, True),
                (True, False),
                (False, False),
                (True, True),
            )[observer_case],
        )
    else:
        ebnf = expected["ebnf"]
        vocab = tuple(bytes.fromhex(value) for value in expected["raw_vocab_by_id_hex"])
        stop_ids = tuple(expected["explicit_stop_ids"])
        vocab_size = expected["vocab_size"]
        if name == "C_ASCII":
            sigma = (0, 1, 2)
            permutation = BytePermutation(swap_table(0x61, 0xFF))
        else:
            sigma = tuple(expected["ordinary_sigma_ids"])
            permutation = _main_permutation()
    if profile_id is not None:
        permutation = test_permutation(profile_id)
    return CompilerFixture(
        name, ebnf, vocab, stop_ids, vocab_size, sigma, permutation, expected
    )


@dataclass(frozen=True)
class SemanticObservation:
    """Independent C result, not a compatibility or end-to-end success flag.

    A completed value may be a viable prefix too. For JSON, ``prefix_possible``
    is None: value validation does not certify native byte-prefix behavior.
    A valid value alone does not prove EOS/stream/UTF-8 lifecycle success.
    """

    complete_member: bool
    prefix_possible: bool | None
    reason: str


def _invalid_json_constant(value: str) -> None:
    raise ValueError("non-JSON numeric constant")


def _has_nonfinite_number(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(_has_nonfinite_number(item) for item in value)
    if isinstance(value, dict):
        return any(_has_nonfinite_number(item) for item in value.values())
    return False


def semantic_oracle(fixture_id: str, original_bytes: bytes) -> SemanticObservation:
    """Check original bytes independently of native/candidate compiler outputs.

    F13/F14 are checked against their intended language even when the fixed
    native mask is wrong. Callers must report those conflicts separately; A=B
    is never sufficient for semantic success. JSON uses Draft202012Validator
    on the exact source schema, allowing equivalent JSON escaping/order that
    the narrower native byte grammar may or may not implement.
    """
    if not isinstance(original_bytes, bytes):
        raise TypeError("semantic oracle input must be original bytes")
    fixture = grammar_fixture(fixture_id)
    if fixture["format"] == "json_schema":
        from jsonschema import Draft202012Validator

        try:
            text = original_bytes.decode("utf-8", errors="strict")
            value = json.loads(text, parse_constant=_invalid_json_constant)
        except UnicodeDecodeError:
            return SemanticObservation(False, None, "invalid_utf8")
        except (ValueError, RecursionError):
            return SemanticObservation(False, None, "invalid_json")
        if _has_nonfinite_number(value):
            return SemanticObservation(False, None, "nonfinite_json_number")
        accepted = Draft202012Validator(fixture["source"]).is_valid(value)
        return SemanticObservation(
            accepted,
            None,
            "json_schema_member" if accepted else "json_schema_violation",
        )

    if fixture_id == "F09":
        # Negation is over Unicode scalar characters, not over 256 raw bytes.
        # A legal incomplete UTF-8 suffix can still complete to a non-ASCII
        # character, provided the two-character limit is not already reached.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        try:
            text = decoder.decode(original_bytes, final=False)
        except UnicodeDecodeError:
            return SemanticObservation(False, False, "invalid_utf8_prefix")
        pending, _ = decoder.getstate()
        viable = (
            all(character not in "abc" for character in text)
            and len(text) <= 2
            and (not pending or len(text) < 2)
        )
        complete = viable and not pending and 1 <= len(text) <= 2
        return SemanticObservation(complete, viable, "unicode_negated_character_class")

    import regex

    unicode_alternatives = (
        b"(?:"
        + b"|".join(character.encode("utf-8") for character in ("é", "中", "😀"))
        + b")"
    )
    patterns = {
        "F01": rb"(?:a|ab|ac)",
        "F02": rb"[a-c]{0,4}",
        "F03": unicode_alternatives,
        "F04": regex.escape(b'"<|image_pad|>"'),
        "F05": rb"(?:ab|ac)*d",
        "F10": rb"",
        "F12": unicode_alternatives + rb"+!",
        "F13": b"b+(?:" + "乡".encode() + b"|" + "乢".encode() + b")x",
        "F14": rb"\r\r\n",
    }
    expression = regex.compile(patterns[fixture_id])
    complete = expression.fullmatch(original_bytes) is not None
    possible = expression.fullmatch(original_bytes, partial=True) is not None
    return SemanticObservation(complete, possible, "independent_byte_regular_language")


def long_cycle_witness(fixture_id: str, repetitions: int) -> tuple[bytes, bool]:
    """S3's exact long-cycle strings; False marks the prescribed k=0 negatives."""
    if type(repetitions) is not int or repetitions < 0:
        raise ValueError("repetitions must be a nonnegative integer")
    if fixture_id == "F05":
        return b"ab" * repetitions + b"d", True
    if fixture_id == "F11":
        value = {"action": "run_tests", "path": "tests/" + "a" * repetitions + ".py"}
        return json.dumps(value, separators=(",", ":")).encode(), repetitions > 0
    if fixture_id == "F12":
        return ("é中😀" * repetitions + "!").encode(), repetitions > 0
    raise ValueError("long-cycle witness is defined only for F05/F11/F12")
