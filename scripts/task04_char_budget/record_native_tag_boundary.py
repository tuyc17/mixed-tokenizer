"""Record the unchanged native TagDispatch split-codepoint limitation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SCHEME3_PROTOTYPE", str(HERE.parents[2] / "prototype")))
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src"), str(ROOT / "scripts")]

from benchmark_task03_rule_cache import actual_native_library
from test_task04_char_budget import compile_budget_pair, effective_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "native-tagdispatch-split-boundary.json")
    args = parser.parse_args()
    source = {"type": "structural_tag", "format": {"type": "tag", "begin": "<summary>",
              "content": {"type": "any_text", "max_chars": 3}, "end": "</summary>"}}
    witness = "<summary>OK中</summary>"
    observations = {}
    for profile in ("P0", "P4", "P6", "P10"):
        pair = compile_budget_pair(source, profile, source_kind="structural_tag")
        left, right = pair.matchers()
        steps = []
        for position, byte in enumerate(witness.encode()):
            _, a = effective_mask(left)
            _, b = effective_mask(right)
            native_allowed = bool(int(a[0, byte // 32]) & (1 << (byte % 32)))
            mixed_allowed = bool(int(b[0, byte // 32]) & (1 << (byte % 32)))
            native_accepted, mixed_accepted = left.accept_token(byte), right.accept_token(byte)
            steps.append({"position": position, "token_id": byte, "original_byte_hex": f"{byte:02x}",
                          "mapped_byte_hex": f"{pair.permutation.table[byte]:02x}",
                          "native_allowed": native_allowed, "mixed_allowed": mixed_allowed,
                          "native_accepted": native_accepted, "mixed_accepted": mixed_accepted,
                          "native_completed": left.is_completed(), "mixed_completed": right.is_completed()})
            if not native_accepted or not mixed_accepted:
                break
        assert steps[-1]["position"] == 12 and steps[-1]["original_byte_hex"] == "b8"
        assert not steps[-1]["native_accepted"] and not steps[-1]["mixed_accepted"]
        observations[profile] = steps
    document = {"classification": "NATIVE_SEMANTIC_DEFECT_PRESERVED",
                "business_semantic_pass": False, "source": source, "witness": witness,
                "segmentation": "One UTF-8 byte per token, original byte value equals token ID",
                "actual_native_library": actual_native_library(), "profiles": observations}
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
