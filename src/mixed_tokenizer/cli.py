"""Offline export/inspect commands. No inference or engine integration here."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path


def _add_native_options(parser, *, required: bool) -> None:
    parser.add_argument(
        "--tokenizer-kind",
        choices=("hf_bytelevel_bpe", "tiktoken"),
        required=required,
    )
    parser.add_argument(
        "--added-policy",
        choices=("none", "config_overlay", "exact_model_overlap", "special_overlay_0_1_2", "reserved_256"),
        required=required,
    )
    parser.add_argument(
        "--byte-alphabet-policy",
        default="complete" if required else None,
    )
    parser.add_argument(
        "--frontend-adapter",
        choices=("default", "deepseek", "glm", "minimax_m3", "kimi_k3"),
        default="default" if required else None,
    )
    parser.add_argument("--model-id")


def _native_options(args):
    if args.tokenizer_kind is None and args.added_policy is None:
        if args.model_id or args.byte_alphabet_policy or args.frontend_adapter:
            raise ValueError("native model options require tokenizer-kind and added-policy")
        return None
    if args.tokenizer_kind is None or args.added_policy is None:
        raise ValueError("native construction requires tokenizer-kind and added-policy")
    from .native_source import NativeSourceOptions

    return NativeSourceOptions(
        tokenizer_kind=args.tokenizer_kind,
        added_policy=args.added_policy,
        byte_alphabet_policy=args.byte_alphabet_policy or "complete",
        frontend_adapter=args.frontend_adapter or "default",
        model_id=args.model_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="export a fresh random permutation and mixed tokenizer")
    build.add_argument("--source-dir", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    _add_native_options(build, required=False)
    superset = commands.add_parser(
        "build-superset", help="build all reasoning/tool bindings for one native parser family"
    )
    superset.add_argument("--source-dir", type=Path, required=True)
    superset.add_argument("--artifact", type=Path, required=True)
    superset.add_argument("--trusted-map", type=Path, required=True)
    superset.add_argument("--output", type=Path, required=True)
    superset.add_argument("--native-parser", required=True)
    _add_native_options(superset, required=True)
    inspect = commands.add_parser("inspect", help="validate a runtime artifact without private data")
    inspect.add_argument("artifact", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        from .build import build_bundle

        result = asdict(
            build_bundle(
                args.source_dir,
                args.output_dir,
                native_options=_native_options(args),
            )
        )
        print(json.dumps(result, default=str, indent=2))
    elif args.command == "build-superset":
        from .deployment_bindings import build_superset_tokenizer_deployment

        result = asdict(
            build_superset_tokenizer_deployment(
                args.source_dir,
                args.artifact,
                args.trusted_map,
                args.output,
                native_options=_native_options(args),
                native_parser=args.native_parser,
            )
        )
        print(json.dumps(result, default=str, indent=2))
    else:
        from .runtime import MixedTokenizer

        tokenizer = MixedTokenizer.from_file(args.artifact)
        print(json.dumps({"profile_id": tokenizer.profile_id, "artifact_sha256": tokenizer.artifact_digest,
                          "real_token_count": tokenizer.real_token_count,
                          "model_vocab_size": tokenizer.model_vocab_size}, indent=2))


if __name__ == "__main__":
    main()
