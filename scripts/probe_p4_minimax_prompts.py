#!/usr/bin/env python3
"""Select a real MiniMax MM prompt satisfying unchanged exact-ID HTTP gates."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_p4_minimax_http as d

SOURCE_RUN = d.ARTIFACTS / "attempt18/xgrammar"
OUT = d.ARTIFACTS / "prompt-probe2"
BASE_PROMPTS = [
    "Inspect the image and 12-frame video; city Paris.",
    "Inspect image and 12-frame video; city Paris.",
    "Inspect the image and 12-frame video. City Paris.",
    "Inspect the image and 12-frame video, city Paris.",
    "Inspect the image and 12-frame video; city: Paris.",
    "Inspect the image and video; city Paris.",
    "Describe the image and 12-frame video; city Paris.",
    "Analyze the image and 12-frame video; city Paris.",
    "Review the image and 12-frame video; city Paris.",
    "City Paris. Inspect the image and 12-frame video.",
    "Return city Paris for the image and 12-frame video.",
    "Inspect the image and 12-frame video; return city Paris.",
    "Inspect the image and 12-frame video; answer city Paris.",
    "Inspect this image and 12-frame video; city Paris.",
    "Inspect an image and 12-frame video; city Paris.",
    "Image and 12-frame video inspection; city Paris.",
    "Inspect the image and 12-frame video; Paris is the city.",
    "Inspect the image and 12-frame video; output city Paris.",
    "Inspect the image and 12-frame video; use city Paris.",
    "Read the image and 12-frame video; city Paris.",
    "Inspect the image and 12-frame video; city Paris. JSON.",
    "Inspect the image and 12-frame video; city Paris. Answer.",
    "Inspect the image and 12-frame video; city Paris. Return JSON.",
]
PROMPTS = BASE_PROMPTS + [
    f"Inspect the image and 12-frame video; city Paris. Case {i}."
    for i in range(41)
]


def render_prompt(native, prompt: str) -> str:
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "video"}, {"type": "text", "text": prompt}
    ]}]
    text = native.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, thinking_mode="disabled"
    )
    assert text.count("]<]image[>[") == text.count("]<]video[>[") == 1
    return text


def main() -> int:
    assert not OUT.exists()
    OUT.mkdir(parents=True)
    build = json.loads((SOURCE_RUN / "build.json").read_text())
    image, video, metadata = d.prepare_media()
    runtime_path, trusted_map, runtime, permutation = d.prepare_bundle()
    native = d.trusted_native_tokenizer()
    reference = d.load_reference(d.reference_source(), d.PROFILE)
    expected = native.encode(d.EXPECTED_TEXT, add_special_tokens=False)
    report = {
        "schema": "minimax-http-real-prompt-selection-v1", "status": "FAIL",
        "backend": "xgrammar", "source_run": str(SOURCE_RUN),
        "native_weights_sha256": build["native_weights_sha256"],
        "mixed_weights_sha256": build["mixed_weights_sha256"],
        "expected_ids": expected, "expected_full_ids": expected + d.STOP_IDS,
        "candidate_count": len(PROMPTS), "raw_prompt_token_limit": 216,
        "results": {}, "selected_prompt": None,
        "output_substitution": False, "weights_or_sampler_modified": False,
        "lock": d.LOCK,
    }
    path = OUT / "report.json"
    def save():
        path.write_bytes(d.canonical_json(report))
    save()

    def request_for(prompt: str, mode: str):
        if mode == "native":
            request = d.native_request(image, video)
            request["messages"][0]["content"][2]["text"] = prompt
            return request
        original = d.render_chat
        d.render_chat = lambda tokenizer: render_prompt(tokenizer, prompt)
        try:
            return d.mixed_request(
                build, "xgrammar", image, video, metadata, reference,
                runtime, permutation, native,
            )
        finally:
            d.render_chat = original

    candidates = list(enumerate(PROMPTS))
    native_pass = []
    selected = None
    for mode in ("native", "mixed"):
        if mode == "mixed" and not native_pass:
            report["error"] = "no native candidate satisfied exact canonical IDs"
            break
        if mode == "mixed":
            candidates = [(i, PROMPTS[i]) for i in native_pass]
        port = d.free_port()
        logfile = OUT / f"{mode}.log"
        base_env = d.service_environment()
        environment = base_env | {
            "P4_MINIMAX_HTTP": mode,
            "P4_MINIMAX_TIMESTAMP_IDS": json.dumps(d.timestamp_bindings(native)),
            "PYTHONPATH": str(SOURCE_RUN / "adapters") + os.pathsep + base_env.get("PYTHONPATH", ""),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": "/tmp/minimax-p4-http-pycache", "OMP_NUM_THREADS": "1",
        }
        if mode == "mixed":
            environment["MIXED_GRAMMAR_DIRECTORY"] = str(SOURCE_RUN / "grammars/xgrammar")
        command = d.server_command(build, SOURCE_RUN, mode, "xgrammar", port)
        report.setdefault("commands", {})[mode] = command
        try:
            with d.locked_server(command, environment, logfile, port) as base:
                for index, prompt in candidates:
                    rendered = render_prompt(native, prompt)
                    raw_ids = native.encode(rendered, add_special_tokens=False)
                    item = {"prompt": prompt, "raw_prompt_tokens": len(raw_ids)}
                    if len(raw_ids) > 216:
                        item["skipped"] = "prompt plus 24 output tokens could exceed max_model_len"
                    else:
                        response = d.post(
                            base,
                            "/v1/chat/completions" if mode == "native" else "/v1/completions",
                            request_for(prompt, mode),
                        )
                        if "http_status" in response:
                            item.update(http_status=response["http_status"], response=response, pass_exact=False)
                        else:
                            text, ids, original = d.restore_plain(
                                response, runtime, permutation, native, mode
                            )
                            emitted = d.without_trailing_stop(ids)
                            item.update(
                                http_status=200, ids=ids, text=text,
                                original_text=original,
                                finish_reason=response["choices"][0].get("finish_reason"),
                                pass_exact=(
                                    text == d.EXPECTED_TEXT
                                    and emitted == expected
                                    and ids == expected + d.STOP_IDS
                                    and native.decode(emitted, skip_special_tokens=False) == d.EXPECTED_TEXT
                                ),
                            )
                            if mode == "native" and item["pass_exact"]:
                                native_pass.append(index)
                    report["results"][f"{mode}/{index}"] = item
                    save()
                    if mode == "mixed" and item.get("pass_exact"):
                        selected = index
                        break
        except BaseException as exc:
            report[f"{mode}_exception"] = {
                "type": f"{type(exc).__module__}.{type(exc).__name__}",
                "message": str(exc), "traceback": traceback.format_exc(),
            }
            save()
            break
        report.setdefault("logs_sha256", {})[mode] = d.sha256(logfile)
        save()
        if mode == "mixed" and selected is not None:
            break
    report["native_pass_indices"] = native_pass
    if selected is not None:
        report["selected_index"] = selected
        report["selected_prompt"] = PROMPTS[selected]
        report["status"] = "PASS"
    save()
    print(json.dumps({
        "status": report["status"], "selected_prompt": report["selected_prompt"],
        "native_pass_indices": native_pass, "report": str(path), "sha256": d.sha256(path),
    }))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
