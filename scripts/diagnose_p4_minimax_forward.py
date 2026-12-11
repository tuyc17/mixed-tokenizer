#!/usr/bin/env python3
"""One original-prompt native/mixed forward diagnostic; not a PASS cell."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_p4_minimax_http as d

SOURCE_RUN = d.ARTIFACTS / "attempt20/xgrammar"
OUT = d.ARTIFACTS / "forward-diagnostic2"


def main() -> int:
    assert not OUT.exists()
    adapters = OUT / "adapters"
    adapters.mkdir(parents=True)
    shutil.copyfile(d.RUNTIME_SOURCE, adapters / d.RUNTIME_SOURCE.name)
    (adapters / "sitecustomize.py").write_text(
        "from p4_minimax_http_runtime import install_runtime_adapters\n"
        "install_runtime_adapters()\n"
    )
    build = json.loads((SOURCE_RUN / "build.json").read_text())
    image, video, metadata = d.prepare_media()
    runtime = d.MixedTokenizer.from_file(d.BUNDLE / "runtime/mixed_tokenizer.json")
    permutation = d.load_trusted_mapping(
        d.BUNDLE / "trusted/byte_permutation.json",
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    native = d.trusted_native_tokenizer()
    reference = d.load_reference(d.reference_source(), d.PROFILE)
    report = {
        "schema": "minimax-forward-diagnostic-v1",
        "diagnostic_complete": False,
        "not_an_http_acceptance_cell": True,
        "source_run": str(SOURCE_RUN),
        "original_prompt_unchanged": True,
        "native_weights_sha256": build["native_weights_sha256"],
        "mixed_weights_sha256": build["mixed_weights_sha256"],
        "hidden_basis": build["hidden_basis"],
        "results": {}, "commands": {}, "logs_sha256": {},
    }
    for mode in ("native", "mixed"):
        request = (
            d.native_request(image, video)
            if mode == "native"
            else d.mixed_request(build, "xgrammar", image, video, metadata, reference, runtime, permutation, native)
        )
        port = d.free_port()
        logfile = OUT / f"{mode}.log"
        base_env = d.service_environment()
        environment = base_env | {
            "P4_MINIMAX_HTTP": mode,
            "P4_MINIMAX_TIMESTAMP_IDS": json.dumps(d.timestamp_bindings(native)),
            "P4_MINIMAX_LOGIT_EVIDENCE": "1",
            "P4_MINIMAX_FORWARD_EVIDENCE": "1",
            "P4_MINIMAX_HIDDEN_BASIS": json.dumps(build["hidden_basis"]),
            "PYTHONPATH": str(adapters) + os.pathsep + base_env.get("PYTHONPATH", ""),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": "/tmp/minimax-p4-http-pycache", "OMP_NUM_THREADS": "1",
        }
        if mode == "mixed":
            environment["MIXED_GRAMMAR_DIRECTORY"] = str(SOURCE_RUN / "grammars/xgrammar")
        command = d.server_command(build, SOURCE_RUN, mode, "xgrammar", port)
        report["commands"][mode] = command
        with d.locked_server(command, environment, logfile, port) as base:
            response = d.post(
                base, "/v1/chat/completions" if mode == "native" else "/v1/completions", request
            )
        text, ids, original = d.restore_plain(response, runtime, permutation, native, mode)
        report["results"][mode] = {
            "text": text, "token_ids": ids, "original_token_text": original,
            "forward_event_count": sum(e.get("kind") == "forward_tensor" for e in d.events(logfile)),
        }
        report["logs_sha256"][mode] = d.sha256(logfile)
        (OUT / "report.json").write_bytes(d.canonical_json(report))
    report["diagnostic_complete"] = True
    (OUT / "report.json").write_bytes(d.canonical_json(report))
    print(json.dumps({"diagnostic_complete": True, "report": str(OUT / "report.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
