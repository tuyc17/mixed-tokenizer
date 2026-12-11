"""SmolVLM processor construction with an explicitly injected mixed tokenizer."""
from __future__ import annotations

from pathlib import Path

from .codec import load_json


def load_smolvlm_processor(model_directory, tokenizer):
    from transformers import (
        AutoImageProcessor,
        AutoVideoProcessor,
        SmolVLMProcessor,
    )

    directory = Path(model_directory)
    image_processor = AutoImageProcessor.from_pretrained(
        directory, local_files_only=True
    )
    video_processor = AutoVideoProcessor.from_pretrained(
        directory, local_files_only=True
    )
    processor_config = load_json(directory / "processor_config.json")
    if processor_config != {"image_seq_len": 64, "processor_class": "SmolVLMProcessor"}:
        raise ValueError("unexpected SmolVLM processor configuration")
    chat_template = load_json(directory / "chat_template.json")
    if set(chat_template) != {"chat_template"} or not isinstance(
        chat_template["chat_template"], str
    ):
        raise ValueError("unexpected SmolVLM chat-template document")
    return SmolVLMProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
        image_seq_len=processor_config["image_seq_len"],
        chat_template=chat_template["chat_template"],
    )