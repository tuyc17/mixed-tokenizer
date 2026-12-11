"""Train a local StructTag trigger fixture; never run a model service.

This script genuinely fine-tunes the pinned random one-layer Qwen3.5 fixture
with ordinary Hugging Face causal-LM training. It is intended to create local
functional evidence for a later native/mixed integration run, not evidence of
pretrained model quality.

The rendered prompts contain no ``<tool>`` or ``</tool>`` text. Only assistant
training targets contain the tagged response. Optional held-out validation uses
unmodified greedy ``AutoModelForCausalLM.generate`` from the prompt alone: no
allowed-token list, logit bias, forced prefix, replay, or grammar mask is used.

The output directory must not exist. Original model/tokenizer files are read
only and are rehashed after training. New metadata is written with exclusive
file creation so an existing checkpoint or report cannot be overwritten.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = ROOT / "artifacts/t03/tiny-model"
DATASET_NAME = "structtag_dataset.json"
TRAINING_LOG_NAME = "structtag_training_log.json"
MANIFEST_NAME = "structtag_training_manifest.json"
EXPECTED_BASE_FORMAT = "qwen-full-vocab-random-attention-v2"
EXPECTED_PARAMETER_COUNT = 15_903_904
EXPECTED_VOCAB_SIZE = 248_320

SYSTEM_PROMPTS = (
    "You are a helpful assistant. Follow the user's tool-call instructions exactly.",
    "You are a concise assistant that invokes the requested result tool.",
)

PROMPT_TEMPLATES = (
    (
        "Please call the result tool with integer value {value}. "
        "Start with a brief natural preamble."
    ),
    (
        "Submit the number {value} through the result tool. "
        "Say something natural before the call."
    ),
    "I need the value {value} returned by the tool. Include a short preface.",
    "Use the result tool for {value}, and begin with one natural sentence.",
    "Send {value} as the tool's integer value. Add a brief preamble first.",
    "Return integer {value} with the result tool after a short natural introduction.",
)

# These formulations are deliberately absent from training. Together with the
# disjoint integer ranges, they make held-out generation more than exact recall
# of a training prompt string.
HELD_OUT_PROMPT_TEMPLATES = (
    (
        "Could you pass the integer {value} to the result tool? "
        "Please preface the call naturally."
    ),
    (
        "The requested number is {value}. Invoke the result tool and "
        "write a short introduction first."
    ),
    (
        "Please use your result tool for the value {value}, but do not begin "
        "the response with the call itself."
    ),
    (
        "I would like {value} submitted as an integer. Give a natural preface "
        "and then invoke the result tool."
    ),
)

PREAMBLES = (
    "I'll send that value now.",
    "Here is the requested result.",
    "I found the number and will send it now.",
    "I can help with that request.",
    "The value is ready for submission.",
    "I'll return it in the requested envelope.",
    "Here's the result you asked for.",
    "I'm passing the number to the tool.",
    "The requested integer is ready.",
    "I'll provide the result now.",
    "This is the value from your request.",
    "I'll submit the response now.",
)


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path: Path, payload: bytes) -> None:
    """Create exactly once; never truncate an existing artifact."""
    with path.open("xb") as stream:
        stream.write(payload)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def make_records() -> list[dict]:
    specifications = (
        ("train", range(1, 49), PROMPT_TEMPLATES),
        ("validation", range(101, 113), PROMPT_TEMPLATES),
        ("held_out", range(201, 213), HELD_OUT_PROMPT_TEMPLATES),
    )
    records = []
    for split, values, templates in specifications:
        for index, value in enumerate(values):
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPTS[index % len(SYSTEM_PROMPTS)],
                },
                {
                    "role": "user",
                    "content": templates[index % len(templates)].format(value=value),
                },
            ]
            preamble = PREAMBLES[index % len(PREAMBLES)]
            records.append(
                {
                    "id": f"{split}-{index:02d}-value-{value}",
                    "split": split,
                    "value": value,
                    "messages": messages,
                    "assistant_target": (
                        f'{preamble}\n<tool>{{"value":{value}}}</tool>'
                    ),
                }
            )
    validate_records(records)
    return records


def validate_records(records: list[dict]) -> None:
    counts = {
        split: sum(record["split"] == split for record in records)
        for split in ("train", "validation", "held_out")
    }
    assert counts == {"train": 48, "validation": 12, "held_out": 12}, counts
    assert len({record["id"] for record in records}) == len(records)
    value_sets = []
    for split in ("train", "validation", "held_out"):
        split_values = {
            record["value"] for record in records if record["split"] == split
        }
        assert not any(prior & split_values for prior in value_sets)
        value_sets.append(split_values)
    for record in records:
        prompt_text = "\n".join(message["content"] for message in record["messages"])
        assert "<tool>" not in prompt_text and "</tool>" not in prompt_text
        target = record["assistant_target"]
        assert target.count("<tool>") == target.count("</tool>") == 1
        prefix, tagged = target.split("<tool>", 1)
        body, suffix = tagged.split("</tool>", 1)
        assert prefix.strip() and not suffix
        assert json.loads(body) == {"value": record["value"]}


def render_prompt(tokenizer, messages: list[dict]) -> str:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("chat template did not render a nonempty string")
    # In particular, the assistant generation prefix must not prime the trigger.
    if "<tool>" in rendered or "</tool>" in rendered:
        raise ValueError("rendered prompt unexpectedly contains a tool tag")
    return rendered


def render_dataset(tokenizer, records: list[dict], base_hashes: dict) -> dict:
    rendered_records = []
    for record in records:
        rendered = render_prompt(tokenizer, record["messages"])
        rendered_records.append(
            {
                **record,
                "rendered_prompt": rendered,
                "rendered_prompt_sha256": sha256_bytes(rendered.encode("utf-8")),
            }
        )
    return {
        "format": "stage4-structtag-fixture-dataset-v1",
        "evidence_scope": (
            "synthetic prompts for a locally trained functional fixture; "
            "not pretrained model-quality data"
        ),
        "source_files_sha256": base_hashes,
        "prompt_policy": (
            "chat-rendered system/user prompt only; no tool tag in any prompt "
            "and no assistant target text in the generation prefix"
        ),
        "records": rendered_records,
    }


def make_integration_prompts(records: list[dict]) -> list[dict]:
    """Export exact held-out native prompts for the later integration driver."""
    integration_prompts = []
    for record in records:
        if record["split"] != "held_out":
            raise ValueError("integration prompts must come only from held-out records")
        prompt = record["rendered_prompt"]
        if "<tool>" in prompt or "</tool>" in prompt:
            raise ValueError("integration prompt contains a tool tag")
        marker = "\n<tool>"
        if marker not in record["assistant_target"]:
            raise ValueError("held-out target has no expected natural preamble")
        expected_preamble = record["assistant_target"].split(marker, 1)[0]
        if not expected_preamble.strip():
            raise ValueError("held-out expected preamble is empty")
        integration_prompts.append(
            {
                "id": record["id"],
                "prompt": prompt,
                "prompt_sha256": record["rendered_prompt_sha256"],
                "expected_preamble": expected_preamble,
                "expected_tool_value": record["value"],
            }
        )
    if len(integration_prompts) < 4:
        raise ValueError("at least four held-out integration prompts are required")
    return integration_prompts


def prepare_examples(
    records: list[dict], tokenizer, *, max_length: int, eos_token_id: int
) -> dict[str, list[dict]]:
    if type(eos_token_id) is not int or eos_token_id < 0:
        raise ValueError("tokenizer must define a nonnegative EOS token ID")
    prepared = {"train": [], "validation": [], "held_out": []}
    for record in records:
        prompt_ids = tokenizer(record["rendered_prompt"], add_special_tokens=False)[
            "input_ids"
        ]
        target_ids = tokenizer(record["assistant_target"], add_special_tokens=False)[
            "input_ids"
        ]
        if not prompt_ids or not target_ids:
            raise ValueError(f"empty tokenization for {record['id']}")
        if target_ids[-1] != eos_token_id:
            target_ids.append(eos_token_id)
        input_ids = prompt_ids + target_ids
        if len(input_ids) > max_length:
            raise ValueError(
                f"{record['id']} has {len(input_ids)} tokens; increase --max-length"
            )
        prepared[record["split"]].append(
            {
                "id": record["id"],
                "input_ids": input_ids,
                "labels": [-100] * len(prompt_ids) + target_ids,
            }
        )
    return prepared


def collate(examples: list[dict], pad_token_id: int, torch):
    width = max(len(example["input_ids"]) for example in examples)
    input_ids, labels, attention_mask = [], [], []
    for example in examples:
        padding = width - len(example["input_ids"])
        input_ids.append(example["input_ids"] + [pad_token_id] * padding)
        labels.append(example["labels"] + [-100] * padding)
        attention_mask.append([1] * len(example["input_ids"]) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def chunks(values: list, size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def response_tokens(batch: dict) -> int:
    return int((batch["labels"] != -100).sum().item())


def evaluate_loss(model, examples: list[dict], *, batch_size: int, pad_id: int, torch):
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    with torch.inference_mode():
        for group in chunks(examples, batch_size):
            batch = collate(group, pad_id, torch)
            count = response_tokens(batch)
            output = model(**batch, use_cache=False, return_dict=True)
            value = float(output.loss.detach().item())
            if not math.isfinite(value):
                raise RuntimeError("nonfinite validation loss")
            weighted_loss += value * count
            token_count += count
    if not token_count:
        raise ValueError("evaluation has no assistant target tokens")
    return weighted_loss / token_count


def train_model(model, examples: dict[str, list[dict]], args, pad_id: int, torch):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        foreach=False,
    )
    best_state = None
    best_loss = math.inf
    best_epoch = None
    history = []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = list(range(len(examples["train"])))
        random.Random(args.seed + epoch).shuffle(indices)
        batches = [
            [
                examples["train"][index]
                for index in indices[start : start + args.micro_batch_size]
            ]
            for start in range(0, len(indices), args.micro_batch_size)
        ]
        weighted_loss = 0.0
        token_count = 0
        for start in range(0, len(batches), args.gradient_accumulation):
            group = batches[start : start + args.gradient_accumulation]
            optimizer.zero_grad(set_to_none=True)
            for example_group in group:
                batch = collate(example_group, pad_id, torch)
                count = response_tokens(batch)
                output = model(**batch, use_cache=False, return_dict=True)
                value = float(output.loss.detach().item())
                if not math.isfinite(value):
                    raise RuntimeError(f"nonfinite training loss at epoch {epoch}")
                (output.loss / len(group)).backward()
                weighted_loss += value * count
                token_count += count
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
        train_loss = weighted_loss / token_count
        validation_loss = evaluate_loss(
            model,
            examples["validation"],
            batch_size=args.micro_batch_size,
            pad_id=pad_id,
            torch=torch,
        )
        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": args.learning_rate,
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(entry)
        print(json.dumps(entry, sort_keys=True), flush=True)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
    if best_state is None or best_epoch is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return best_epoch, best_loss, history


def analyze_generation(text: str, expected_value: int) -> dict:
    match = re.search(r"<tool>(.*?)</tool>", text, flags=re.DOTALL)
    schema_valid = False
    correct_value = False
    parsed_value = None
    if match is not None:
        try:
            body = json.loads(match.group(1))
        except json.JSONDecodeError:
            body = None
        schema_valid = (
            type(body) is dict and set(body) == {"value"} and type(body["value"]) is int
        )
        if schema_valid:
            parsed_value = body["value"]
            correct_value = parsed_value == expected_value
    prefix = text[: match.start()] if match is not None else ""
    trailing = text[match.end() :] if match is not None else ""
    single_complete_call = (
        match is not None
        and text.count("<tool>") == 1
        and text.count("</tool>") == 1
        and not trailing.strip()
    )
    return {
        "trigger_observed": "<tool>" in text,
        "complete_call_observed": match is not None,
        "schema_valid": schema_valid,
        "correct_value": correct_value,
        "single_complete_call": single_complete_call,
        "natural_free_prefix": bool(prefix.strip()),
        "prefix_text": prefix,
        "parsed_value": parsed_value,
    }


def greedy_validate(model, tokenizer, records: list[dict], args, torch) -> dict:
    model.eval()
    generations = []
    for record in records:
        prompt = record["rendered_prompt"]
        if "<tool>" in prompt or "</tool>" in prompt:
            raise AssertionError("held-out prompt contains a tool tag")
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(prompt_ids) + args.max_new_tokens > model.config.max_position_embeddings:
            raise ValueError(f"generation budget exceeds positions for {record['id']}")
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
            )
        generated_ids = output[0, len(prompt_ids) :].tolist()
        text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        analysis_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        analysis = analyze_generation(analysis_text, record["value"])
        generations.append(
            {
                "id": record["id"],
                "expected_value": record["value"],
                "rendered_prompt_sha256": record["rendered_prompt_sha256"],
                "generated_token_ids": generated_ids,
                "generated_text": text,
                "analysis_text_without_special_tokens": analysis_text,
                **analysis,
            }
        )
    if not generations:
        raise ValueError("greedy validation requires held-out records")
    total = len(generations)

    def rate(predicate) -> float:
        return sum(bool(predicate(item)) for item in generations) / total

    metrics = {
        "example_count": total,
        "trigger_rate": rate(lambda item: item["trigger_observed"]),
        "complete_schema_valid_rate": rate(
            lambda item: item["complete_call_observed"] and item["schema_valid"]
        ),
        "correct_complete_call_rate": rate(
            lambda item: (
                item["single_complete_call"]
                and item["schema_valid"]
                and item["correct_value"]
            )
        ),
        "correct_call_with_free_prefix_rate": rate(
            lambda item: (
                item["single_complete_call"]
                and item["schema_valid"]
                and item["correct_value"]
                and item["natural_free_prefix"]
            )
        ),
    }
    return {"metrics": metrics, "generations": generations}


def json_arguments(args) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def validate_arguments(args) -> None:
    for name in (
        "epochs",
        "micro_batch_size",
        "gradient_accumulation",
        "max_length",
        "max_new_tokens",
        "cpu_threads",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.learning_rate <= 0 or not math.isfinite(args.learning_rate):
        raise ValueError("--learning-rate must be finite and positive")
    if args.weight_decay < 0 or not math.isfinite(args.weight_decay):
        raise ValueError("--weight-decay must be finite and nonnegative")
    if args.max_grad_norm <= 0 or not math.isfinite(args.max_grad_norm):
        raise ValueError("--max-grad-norm must be finite and positive")


def run(args) -> dict:
    validate_arguments(args)
    base = args.base_model.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"output path already exists: {output}")
    if output == base or base in output.parents:
        raise ValueError("output must not be inside the original base model")
    required = (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tiny_model_manifest.json",
        "model.safetensors",
    )
    for name in required:
        if not (base / name).is_file():
            raise FileNotFoundError(base / name)
    base_hashes = {name: sha256_file(base / name) for name in required}
    base_manifest = json.loads((base / "tiny_model_manifest.json").read_text("utf-8"))
    if base_manifest.get("format") != EXPECTED_BASE_FORMAT:
        raise ValueError("base model is not the pinned random one-layer fixture")
    if base_manifest.get("weights_sha256") != base_hashes["model.safetensors"]:
        raise ValueError("base weight hash differs from its manifest")
    if base_manifest.get("parameter_count") != EXPECTED_PARAMETER_COUNT:
        raise ValueError("unexpected base parameter count")

    # Reserve a new output path before any expensive work. Nothing is written
    # beneath the base model, launch manifest, tokenizer, or mixed artifact.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    code_path = Path(__file__).resolve()
    code_sha256 = sha256_file(code_path)
    started_utc = utc_now()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        base,
        local_files_only=True,
        trust_remote_code=False,
    )
    records = make_records()
    dataset = render_dataset(tokenizer, records, base_hashes)
    dataset_raw = canonical_bytes(dataset) + b"\n"
    dataset_sha256 = sha256_bytes(dataset_raw)
    write_new(output / DATASET_NAME, dataset_raw)

    model, loading_info = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=torch.float32,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="eager",
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if loading_info[key]:
            raise ValueError(
                f"base checkpoint loading failed: {key}={loading_info[key]}"
            )
    if model.config.vocab_size != EXPECTED_VOCAB_SIZE:
        raise ValueError("unexpected model vocabulary width")
    if model.config.num_hidden_layers != 1 or model.config.hidden_size != 32:
        raise ValueError("base model is not the expected one-layer hidden-32 model")
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("--max-length exceeds the model position limit")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise ValueError("loaded parameter count differs from the base manifest")
    model.to("cpu")
    model.config.use_cache = False

    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = model.config.pad_token_id
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("tokenizer/model must define a nonnegative padding ID")
    examples = prepare_examples(
        dataset["records"],
        tokenizer,
        max_length=args.max_length,
        eos_token_id=eos_token_id,
    )
    best_epoch, best_validation_loss, history = train_model(
        model, examples, args, pad_token_id, torch
    )
    held_out_records = [
        record for record in dataset["records"] if record["split"] == "held_out"
    ]
    held_out_loss = evaluate_loss(
        model,
        examples["held_out"],
        batch_size=args.micro_batch_size,
        pad_id=pad_token_id,
        torch=torch,
    )
    held_out = {
        "teacher_forced_next_token_loss": held_out_loss,
        "greedy_validation_performed": False,
        "real_model_trigger_generation": None,
        "metrics": None,
        "generations": [],
    }
    if args.validate_greedy:
        model.config.use_cache = True
        greedy = greedy_validate(model, tokenizer, held_out_records, args, torch)
        held_out.update(
            greedy_validation_performed=True,
            real_model_trigger_generation=any(
                item["trigger_observed"] for item in greedy["generations"]
            ),
            metrics=greedy["metrics"],
            generations=greedy["generations"],
        )
    model.config.use_cache = True

    write_new(
        output / TRAINING_LOG_NAME,
        canonical_bytes({"epochs": history, "best_epoch": best_epoch}) + b"\n",
    )
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    new_hashes = {name: sha256_file(base / name) for name in required}
    if new_hashes != base_hashes:
        raise RuntimeError("an original base-model file changed during training")

    checkpoint_files = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name not in {
            DATASET_NAME,
            TRAINING_LOG_NAME,
            MANIFEST_NAME,
        }:
            checkpoint_files[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    new_weight_sha256 = checkpoint_files["model.safetensors"]["sha256"]
    if new_weight_sha256 == base_hashes["model.safetensors"]:
        raise RuntimeError("fine-tuning did not change the model weights")
    manifest = {
        "format": "stage4-structtag-locally-trained-fixture-v1",
        "status": "COMPLETE",
        "created_utc": started_utc,
        "completed_utc": utc_now(),
        "evidence_scope": {
            "locally_trained_functional_fixture": True,
            "pretrained_model_quality_evidence": False,
            "production_rollout_approval": False,
            "note": (
                "Genuine local next-token fine-tuning for StructTag lazy-trigger "
                "integration evidence; not a pretrained prompt-following claim."
            ),
        },
        "command": {
            "argv": sys.argv,
            "cwd": os.getcwd(),
        },
        "code": {"path": str(code_path), "sha256": code_sha256},
        "base_model": {
            "path": str(base),
            "files_sha256": base_hashes,
            "format": base_manifest["format"],
            "random_weight_seed": base_manifest["seed"],
            "weights_sha256": base_hashes["model.safetensors"],
            "original_files_unchanged_after_training": True,
        },
        "dataset": {
            "path": str(output / DATASET_NAME),
            "sha256": dataset_sha256,
            "counts": {
                split: sum(record["split"] == split for record in dataset["records"])
                for split in ("train", "validation", "held_out")
            },
            "values_disjoint_across_splits": True,
            "held_out_prompt_templates_absent_from_training": True,
            "tool_tags_absent_from_all_rendered_prompts": True,
        },
        "training": {
            "method": (
                "standard Hugging Face AutoModelForCausalLM response-only "
                "next-token cross-entropy with torch AdamW on CPU"
            ),
            "arguments": json_arguments(args),
            "parameter_count": parameter_count,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "log_path": str(output / TRAINING_LOG_NAME),
            "log_sha256": sha256_file(output / TRAINING_LOG_NAME),
            "model_loading_info": {
                key: sorted(str(item) for item in loading_info[key])
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
            },
        },
        "checkpoint": {
            "path": str(output),
            "write_once_new_output": True,
            "files": checkpoint_files,
            "weights_sha256": new_weight_sha256,
            "base_weights_sha256": base_hashes["model.safetensors"],
            "weights_changed_by_training": True,
        },
        "integration_prompts": make_integration_prompts(held_out_records),
        "held_out": held_out,
        "generation_policy": {
            "library": "Hugging Face AutoModelForCausalLM.generate",
            "mode": "greedy" if args.validate_greedy else "not run",
            "prompt_only_no_assistant_target": True,
            "allowed_token_ids_used": False,
            "logit_bias_used": False,
            "forced_or_replayed_generation_used": False,
            "grammar_mask_used": False,
            "special_tokens_removed_for_analysis_only": True,
            "do_sample": False,
            "num_beams": 1,
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "platform": platform.platform(),
            "device": "cpu",
        },
    }
    write_new(output / MANIFEST_NAME, canonical_bytes(manifest) + b"\n")
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "output": str(output),
                "base_weights_sha256": base_hashes["model.safetensors"],
                "new_weights_sha256": new_weight_sha256,
                "held_out_metrics": held_out["metrics"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new nonexisting checkpoint/report directory; never overwritten",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--validate-greedy",
        action="store_true",
        help="run unmodified greedy HF generation on held-out prompts after training",
    )
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
