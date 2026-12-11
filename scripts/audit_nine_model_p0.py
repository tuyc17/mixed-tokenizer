"""Reproduce the P0 nine-model material, processor, and CPU import audit.

This is an audit, not feature acceptance. It never downloads model weights and
never treats a tokenizer-only AutoProcessor fallback as a media processor.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

from mixed_tokenizer.profiles import PROFILES, ModelProfile
from mixed_tokenizer.reference import load_reference

ROOT = Path(__file__).resolve().parents[2]
MATERIALS = ROOT / "model-materials"
ORIGINAL_NINE = tuple(
    name for name in PROFILES if name != "smolvlm2-256m-instruct"
)
ARCHITECTURES = {
    "qwen36-27b": ("vllm.model_executor.models.qwen3_5", "Qwen3_5ForConditionalGeneration"),
    "qwen38-27b-current": ("vllm.model_executor.models.qwen3_5", "Qwen3_5ForConditionalGeneration"),
    "glm52": ("vllm.models.deepseek_v32", "GlmMoeDsaForCausalLM"),
    "glm53": ("vllm.models.deepseek_v32", "GlmMoeDsaForCausalLM"),
    "deepseek-v4-flash": ("vllm.models.deepseek_v4", "DeepseekV4ForCausalLM"),
    "deepseek-v41-flash": ("vllm.models.deepseek_v41", "DeepseekV41ForCausalLM"),
    "kimi-k26": ("vllm.model_executor.models.kimi_k25", "KimiK25ForConditionalGeneration"),
    "kimi-k3": ("vllm.models.kimi_k3", "KimiK3ForConditionalGeneration"),
    "minimax-m3": ("vllm.models.minimax_m3", "MiniMaxM3SparseForConditionalGeneration"),
}
MULTIMODAL = {
    "qwen36-27b": ("image", "video"),
    "qwen38-27b-current": ("image", "video"),
    "kimi-k26": ("image", "video"),
    "kimi-k3": ("image",),
    "deepseek-v41-flash": ("image",),
    "minimax-m3": ("image", "video"),
}
IMPORT_CODE = r'''
import importlib,json,sys
m,c=sys.argv[1:3]
try:
 mod=importlib.import_module(m); cls=getattr(mod,c)
 print(json.dumps({"status":"IMPORT_PASS","class":cls.__name__,"supports_multimodal":bool(getattr(cls,"supports_multimodal",False))}))
except Exception as e:
 print(json.dumps({"status":"IMPORT_ERROR","error_type":type(e).__name__,"error":str(e)}))
 sys.exit(2)
'''
PROCESSOR_CODE = r'''
import json,sys
from pathlib import Path
from transformers import AutoProcessor
p=Path(sys.argv[1]); trusted=sys.argv[2]=='1'
try:
 proc=AutoProcessor.from_pretrained(p,local_files_only=True,trust_remote_code=trusted)
 attrs={k:type(getattr(proc,k)).__name__ for k in ("image_processor","video_processor") if hasattr(proc,k)}
 # Transformers may fall back to a tokenizer object. That is not media PASS.
 status="PROCESSOR_PASS" if attrs else "TOKENIZER_FALLBACK_NOT_MEDIA"
 print(json.dumps({"status":status,"class":type(proc).__name__,"media_attributes":attrs}))
except Exception as e:
 print(json.dumps({"status":"PROCESSOR_ERROR","error_type":type(e).__name__,"error":str(e)[-3000:]}))
 sys.exit(2)
'''


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def isolated(code: str, args: list[str], timeout: int = 90) -> dict:
    env = os.environ.copy()
    env.update(VLLM_TARGET_DEVICE="cpu", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, *args],
            text=True,
            capture_output=True,
            env=env,
            timeout=timeout,
            check=False,
        )
        lines = proc.stdout.strip().splitlines()
        result = json.loads(lines[-1]) if lines else {"status": "NO_JSON"}
        result["returncode"] = proc.returncode
        if proc.returncode and not lines:
            result["stderr"] = proc.stderr[-2000:]
        return result
    except Exception as error:  # audit must preserve all independent model results
        return {"status": "AUDIT_ERROR", "error": f"{type(error).__name__}: {error}"}


def audit_tokenizer(profile: ModelProfile) -> dict:
    reference = load_reference(MATERIALS / profile.material_dir, profile)
    return {
        "status": "PASS",
        "material_dir": profile.material_dir,
        "repo_id": profile.model_id,
        "revision": profile.revision,
        "manifest_sha256": profile.manifest_sha256,
        "tokenizer_kind": profile.tokenizer_kind,
        "model_vocab_size": reference.vocab_size,
        "decoded_vocab_entries": len(reference.vocab),
        "control_ids": reference.control_ids,
    }


def remote_materials(profile: ModelProfile) -> dict:
    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(profile.model_id, revision=profile.revision)
        relevant = [
            name
            for name in files
            if any(part in name.lower() for part in ("process", "vision", "media", "chat_template"))
            or name == "model.safetensors.index.json"
        ]
        return {
            "status": "LISTED",
            "remote_file_count": len(files),
            "relevant_files": relevant,
            "weights_downloaded": False,
        }
    except Exception as error:
        return {
            "status": "REMOTE_LIST_ERROR",
            "error": f"{type(error).__name__}: {error}",
            "weights_downloaded": False,
        }


def audit_one(name: str, *, remote: bool) -> dict:
    profile = PROFILES[name]
    source = MATERIALS / profile.material_dir
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    result = {
        "material_dir": profile.material_dir,
        "architecture": config.get("architectures"),
        "model_type": config.get("model_type"),
        "modalities": list(MULTIMODAL.get(name, ())),
        "tokenizer": audit_tokenizer(profile),
    }
    module, cls = ARCHITECTURES[name]
    result["native_import"] = isolated(IMPORT_CODE, [module, cls])
    expected_mm = name in MULTIMODAL
    if result["native_import"].get("supports_multimodal") is not expected_mm:
        raise ValueError(f"native multimodal registry mismatch: {name}")
    if expected_mm:
        trusted = name.startswith("kimi") or name == "minimax-m3"
        result["auto_processor"] = isolated(
            PROCESSOR_CODE, [str(source), "1" if trusted else "0"]
        )
        result["local_processor_files"] = sorted(
            path.name
            for path in source.iterdir()
            if path.is_file() and any(key in path.name.lower() for key in ("process", "vision", "media"))
        )
        result["has_preprocessor_config"] = (source / "preprocessor_config.json").is_file()
        result["has_video_preprocessor_config"] = (source / "video_preprocessor_config.json").is_file()
        if remote:
            result["remote"] = remote_materials(profile)
    result["native_vision_forward"] = "NOT_RUN_REQUIRES_TINY_FIXTURE"
    result["native_multimodal_e2e"] = "NOT_RUN_P0_AUDIT_ONLY"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remote", action="store_true", help="List pinned remote files; download nothing")
    args = parser.parse_args()
    if set(ORIGINAL_NINE) != set(ARCHITECTURES) or len(ORIGINAL_NINE) != 9:
        raise ValueError("audit profile scope drift")
    if set(MULTIMODAL) != {
        "qwen36-27b", "qwen38-27b-current", "kimi-k26", "kimi-k3", "deepseek-v41-flash", "minimax-m3"
    }:
        raise ValueError("audit modality scope drift")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {args.output}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {name: executor.submit(audit_one, name, remote=args.remote) for name in ORIGINAL_NINE}
        models = {name: future.result() for name, future in futures.items()}
    local_ok = all(
        item["tokenizer"]["status"] == "PASS"
        and item["native_import"].get("status") == "IMPORT_PASS"
        for item in models.values()
    )
    report = {
        "schema_version": "scheme3-nine-model-p0-audit-v1",
        "status": "PASS_WITH_DECLARED_GAPS" if local_ok else "FAIL",
        "audit_only_not_feature_acceptance": True,
        "profile_count": len(models),
        "multimodal_profile_count": len(MULTIMODAL),
        "video_profile_count": sum("video" in modes for modes in MULTIMODAL.values()),
        "weights_downloaded": False,
        "remote_downloads_performed": False,
        "models": models,
        "declared_gaps": [
            "P0 validates pinned tokenizer material and native imports, not native forward execution.",
            "Six native multimodal profiles still require complete pinned processor configuration and tiny checkpoints.",
            "Remote listing errors are evidence of the current network condition, not downloaded or substituted materials.",
            "Current mixed_qwen3 does not yet establish other-model reasoner or native tool-terminal parity.",
        ],
        "implementation_sha256": {"audit_script": sha256(Path(__file__).resolve())},
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "output": str(args.output),
        "profiles": len(models),
        "tokenizer_pass": sum(m["tokenizer"]["status"] == "PASS" for m in models.values()),
        "native_import_pass": sum(m["native_import"].get("status") == "IMPORT_PASS" for m in models.values()),
        "remote_errors": sum(m.get("remote", {}).get("status") == "REMOTE_LIST_ERROR" for m in models.values()),
    }, indent=2))
    return 0 if local_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())