"""Offline export/inspect commands. No inference or engine integration here."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="export a fresh random permutation and mixed tokenizer")
    build.add_argument("--source-dir", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="validate a runtime artifact without private data")
    inspect.add_argument("artifact", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        from .build import build_bundle
        result = asdict(build_bundle(args.source_dir, args.output_dir))
        print(json.dumps(result, default=str, indent=2))
    else:
        from .runtime import MixedTokenizer
        tokenizer = MixedTokenizer.from_file(args.artifact)
        print(json.dumps({"profile_id": tokenizer.profile_id, "artifact_sha256": tokenizer.artifact_digest,
                          "real_token_count": tokenizer.real_token_count,
                          "model_vocab_size": tokenizer.model_vocab_size}, indent=2))


if __name__ == "__main__":
    main()
