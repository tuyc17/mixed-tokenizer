"""Real native/mixed SmolVLM image and video acceptance for --feature multimodal."""
from __future__ import annotations

import copy
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run_task02_e2e import free_port, server
from run_features_e2e import _attach_native_display, completion
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedNativeOutputDecoder,
    TrustedOutputDecoder,
)
from mixed_tokenizer.grammar_options import frontend_options_from_vllm
from mixed_tokenizer.media import serialize_media_envelope
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import (
    SMOLVLM_WEIGHTS_SHA256,
    service_command,
    service_environment,
)
from mixed_tokenizer.trusted_constraints import GrammarSpec, TrustedGrammarFactory
from mixed_tokenizer.transport import carrier_to_bytes


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _native_direct_display(tokenizer, result, sampling_params) -> tuple[str, object]:
    """Replay a direct LLM output without replacing its existing raw text field."""
    output = result.outputs[0]
    if output.finish_reason is None:
        raise AssertionError("native multimodal output is missing finish_reason")
    prompt_ids = list(result.prompt_token_ids)
    token_ids = list(output.token_ids)
    if not prompt_ids or not token_ids:
        raise AssertionError("native multimodal output is missing prompt/output IDs")
    decoder = TrustedNativeOutputDecoder(
        tokenizer,
        request_id="p4-multimodal-native",
        prompt_token_ids=prompt_ids,
        sampling_params=sampling_params,
    )
    text = decoder.feed_token_ids(
        token_ids,
        finished=True,
        stop_terminated=output.finish_reason == "stop",
        delta=False,
    )
    return text, output.stop_reason


def run_multimodal_feature(args) -> dict:
    deployment = args.deployment.resolve(strict=True)
    source_dir = args.source_dir.resolve(strict=True)
    native_model = args.native_model.resolve(strict=True)
    trusted_map = args.trusted_map.resolve(strict=True)
    artifact = deployment / "tokenizer/mixed_tokenizer.json"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    modalities = ("image", "video") if args.media == "all" else (args.media,)
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        source_dir,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
        model_profile="smolvlm2-256m-instruct",
    )
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["Paris"]}},
        "required": ["city"],
        "additionalProperties": False,
    }
    spec = GrammarSpec(
        "json_schema", schema, frontend_options=frontend_options_from_vllm(True)
    )
    factory = TrustedGrammarFactory(
        source_dir=source_dir,
        artifact=artifact,
        trusted_map=trusted_map,
        profile=deployment / "tokenizer/grammar_profile.json",
        output_dir=output / "grammars",
        model_profile="smolvlm2-256m-instruct",
    )
    handle = factory.compile(spec)["handle"]
    image = Image.fromarray(
        np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    )
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": "Describe."}],
    }]
    video = np.arange(2 * 64 * 64 * 3, dtype=np.uint8).reshape(2, 64, 64, 3)
    metadata = {
        "total_num_frames": 2,
        "fps": 2.0,
        "duration": 1.0,
        "frames_indices": [0, 1],
        "height": 64,
        "width": 64,
    }
    video_text = "<video>\nDescribe."
    from transformers import AutoTokenizer

    native_tokenizer = AutoTokenizer.from_pretrained(native_model, local_files_only=True)
    image_text = native_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    envelopes = {
        "image": frontend.prepare_image_chat(messages, [image]),
        "video": frontend.prepare_video(video_text, video, metadata),
    }
    clouds = {key: serialize_media_envelope(value) for key, value in envelopes.items()}
    native_prompts = {
        "image": {"prompt": image_text, "multi_modal_data": {"image": image}},
        "video": {
            "prompt": video_text,
            "multi_modal_data": {"video": (video, metadata)},
        },
    }
    source_files = {
        "driver": Path(__file__),
        "native_replay_driver": Path(__file__).resolve().parent / "run_features_e2e.py",
        "native_decoder": Path(__file__).resolve().parents[1]
        / "src/mixed_tokenizer/frontend.py",
        "model_adapter": Path(__file__).resolve().parents[2]
        / "vllm/vllm/model_executor/models/smolvlm.py",
        "media": Path(__file__).resolve().parents[1]
        / "src/mixed_tokenizer/media.py",
    }
    implementation = {name: _sha256(path) for name, path in source_files.items()}
    launch = json.loads((deployment / "launch.json").read_text())
    assert _sha256(native_model / "model.safetensors") == SMOLVLM_WEIGHTS_SHA256
    assert _sha256(deployment / "model/model.safetensors") == SMOLVLM_WEIGHTS_SHA256
    report = {
        "format": "scheme3-eight-features-e2e-v1",
        "feature": "multimodal",
        "stage": "S6",
        "status": "RUNNING",
        "real_model_execution": True,
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "new_http_routes": False,
        "model_revision": "9cda5c165b28c68a52e9bb542d2b89f0f6963709",
        "weights_sha256": SMOLVLM_WEIGHTS_SHA256,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "grammar_handle": handle,
        "implementation_sha256": implementation,
        "media_selection": list(modalities),
        "native": [],
        "cases": [],
        "negative": [],
    }

    def write():
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    write()
    try:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        llm = LLM(
            model=str(native_model),
            tokenizer=str(native_model),
            tokenizer_mode="hf",
            model_impl="vllm",
            dtype="float32",
            max_model_len=launch["max_model_len"],
            max_num_seqs=1,
            gpu_memory_utilization=0.5,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 2, "video": 1},
            generation_config="vllm",
            structured_outputs_config={
                "backend": "xgrammar", "disable_any_whitespace": True
            },
        )
        try:
            for modality in modalities:
                for constraint in ("unconstrained", "json_schema"):
                    params = SamplingParams(
                        temperature=0,
                        seed=19,
                        skip_special_tokens=False,
                        max_tokens=(
                            args.max_tokens
                            if constraint == "unconstrained"
                            else args.structured_max_tokens
                        ),
                        structured_outputs=(
                            None
                            if constraint == "unconstrained"
                            else StructuredOutputsParams(
                                json=schema, disable_any_whitespace=True
                            )
                        ),
                    )
                    result = llm.generate(
                        [native_prompts[modality]], params, use_tqdm=False
                    )[0]
                    native_display, native_stop_reason = _native_direct_display(
                        native_tokenizer, result, params
                    )
                    assert native_display == result.outputs[0].text
                    report["native"].append({
                        "modality": modality,
                        "constraint": constraint,
                        "prompt_token_ids": list(result.prompt_token_ids),
                        "token_ids": list(result.outputs[0].token_ids),
                        "text": result.outputs[0].text,
                        "native_display_text": native_display,
                        "native_display_contract": "stock_vllm_incremental_from_original_token_ids",
                        "finish_reason": result.outputs[0].finish_reason,
                        "stop_reason": native_stop_reason,
                    })
        finally:
            llm.llm_engine.engine_core.shutdown()
            del llm
            gc.collect()

        environment = service_environment() | {
            "VLLM_TARGET_DEVICE": "cpu",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "MIXED_GRAMMAR_DIRECTORY": str(output / "grammars"),
            "MIXED_GRAMMAR_MAX_THREADS": "1",
            "MIXED_GRAMMAR_WAIT_DEADLINE_S": "300",
            "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "300",
            "MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S": "60",
            "MIXED_GRAMMAR_RULE_CACHE": "0",
            "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
        }
        command = service_command(deployment, free_port())
        report["command"] = command
        with server(command, environment, logs / "mixed.log") as (base, pid):
            report["pid"] = pid
            for native in report["native"]:
                modality = native["modality"]
                options = {
                    "max_tokens": (
                        args.max_tokens
                        if native["constraint"] == "unconstrained"
                        else args.structured_max_tokens
                    ),
                    "temperature": 0,
                    "seed": 19,
                    "ignore_eos": False,
                    "skip_special_tokens": False,
                }
                if native["constraint"] == "json_schema":
                    options["structured_outputs"] = {
                        "serialized_grammar_handle": handle
                    }
                plain = completion(base, clouds[modality], **options)
                streamed = completion(base, clouds[modality], stream=True, **options)
                assert plain["ids"] == streamed["ids"] == native["token_ids"]
                assert plain["prompt_ids"] == streamed["prompt_ids"]
                assert plain["prompt_ids"] == native["prompt_token_ids"]
                output_ids = [
                    token_id for token_id in plain["ids"]
                    if token_id not in runtime.control_ids["generation_eos"]
                ]
                raw = b"".join(runtime.token_bytes(token_id) for token_id in output_ids)
                assert carrier_to_bytes(plain["text"]) == raw
                legacy_restored = TrustedOutputDecoder(mapping).feed_bytes(raw, final=True)
                decoder = TrustedOutputDecoder(mapping)
                legacy_stream_text = "".join(
                    decoder.feed_bytes(carrier_to_bytes(frame))
                    for frame in streamed["frames"]
                ) + decoder.finish()
                # Preserve the independent old raw/inverse evidence chain.
                assert legacy_restored == legacy_stream_text == native["text"]
                _attach_native_display(plain, native_tokenizer)
                _attach_native_display(streamed, native_tokenizer)
                restored = plain["native_text"]
                stream_text = streamed["native_text"]
                assert restored == stream_text == native["native_display_text"]
                if native["constraint"] == "json_schema":
                    assert restored == '{"city":"Paris"}'
                report["cases"].append({
                    **{key: native[key] for key in ("modality", "constraint")},
                    "native_token_ids": native["token_ids"],
                    "mixed_token_ids": plain["ids"],
                    "native_prompt_ids": native["prompt_token_ids"],
                    "mixed_prompt_ids": plain["prompt_ids"],
                    "restored_text": restored,
                    "stream_text": stream_text,
                    "native_display_text": plain["native_text"],
                    "native_display_frames": plain["native_frames"],
                    "native_stream_display_frames": streamed["native_frames"],
                    "native_display_contract": "stock_vllm_incremental_from_original_token_ids",
                    "native_finish_reason": plain["finish_reason"],
                    "native_stop_reason": plain["stop_reason"],
                    "legacy_inverse_text": legacy_restored,
                    "legacy_stream_inverse_text": legacy_stream_text,
                    "inverse_raw_audit_matches_native_display": (
                        legacy_restored == plain["native_text"]
                    ),
                    "stream_frames": len(streamed["frames"]),
                    "finish_reason": plain["finish_reason"],
                    "status": "PASS",
                })
            for modality in modalities:
                envelope = envelopes[modality]
                bad = copy.deepcopy(envelope)
                bad["media"][0]["sha256"] = "0" * 64
                try:
                    completion(
                        base,
                        serialize_media_envelope(bad),
                        max_tokens=1,
                        temperature=0,
                    )
                except RuntimeError as error:
                    assert "HTTP 400" in str(error)
                else:
                    raise AssertionError(f"bad {modality} digest was accepted")
                report["negative"].append({
                    "modality": modality, "case": "bad_sha256", "http": 400
                })
            if "video" in modalities:
                bad_video = copy.deepcopy(envelopes["video"])
                bad_video["media"][0]["metadata"]["fps"] = 3.0
                try:
                    completion(
                        base,
                        serialize_media_envelope(bad_video),
                        max_tokens=1,
                        temperature=0,
                    )
                except RuntimeError as error:
                    assert "HTTP 400" in str(error)
                else:
                    raise AssertionError("inconsistent video metadata was accepted")
                report["negative"].append({
                    "modality": "video", "case": "metadata_frame_mismatch", "http": 400
                })
        log = (logs / "mixed.log").read_text(errors="replace")
        assert image_text not in log and video_text not in log
        assert all(text not in clouds[modality] for modality, text in (
            ("image", image_text), ("video", video_text)
        ))
        assert implementation == {
            name: _sha256(path) for name, path in source_files.items()
        }
        report["assertions"] = {
            "image_gate_pass": "image" in modalities,
            "video_gate_pass": "video" in modalities,
            "native_mixed_prompt_ids_equal": True,
            "native_mixed_output_ids_equal": True,
            "nonstream_stream_equal": True,
            "constraint_with_selected_media": True,
            "complete_s6_image_and_video": args.media == "all",
            "plaintext_absent_from_cloud_envelopes_and_logs": True,
            "malformed_media_http_400": True,
        }
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {
            str(path): _sha256(path) for path in sorted(logs.glob("*.log"))
        }
        write()
    return report