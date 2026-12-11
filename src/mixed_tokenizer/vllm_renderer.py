"""Small renderer extension: preserve native processing, reject ID bypasses."""

from vllm.renderers.base import BaseRenderer
from vllm.renderers.chat_utils import ChatTemplateResolutionError

from .media import MEDIA_INPUT_PREFIX, decode_media_envelope
from .transport import INPUT_PREFIX


class MixedRenderer(BaseRenderer):
    """Use vLLM's normal text tokenization and process_for_engine paths.

    The trusted frontend supplies an envelope through the standard completion
    text field. Raw ID/embedding inputs would bypass the interface being tested
    and are deliberately unavailable in this demo mode.
    """

    def render_prompt(self, prompt):
        if not isinstance(prompt, dict) or set(prompt) != {"prompt"}:
            raise ValueError("mixed mode accepts only an envelope text prompt")
        if not isinstance(prompt["prompt"], str) or not prompt["prompt"].startswith(
            (INPUT_PREFIX, MEDIA_INPUT_PREFIX)
        ):
            raise ValueError("mixed mode requires a mixed-input-v1/v2 envelope")
        if prompt["prompt"].startswith(MEDIA_INPUT_PREFIX):
            if self.tokenizer is None or not hasattr(self.tokenizer, "mixed"):
                raise ValueError("media envelope requires the mixed tokenizer")
            return decode_media_envelope(prompt["prompt"], self.tokenizer.mixed)
        return prompt

    async def _render_prompt_async(self, prompt):
        return self.render_prompt(prompt)

    def render_messages(self, messages, params):
        raise ChatTemplateResolutionError(
            "render chat in the trusted frontend and submit its envelope as a completion"
        )
