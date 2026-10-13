"""Per-query model cost, the same way for every system.

A harness makes more model calls than a single agent (orchestrator, specialists, verifier,
plus the page reader both use), so a quality comparison needs the compute beside it. Each
vLLM generation is logged to the query's trace as an "llm_call" event with the model and the
prompt and completion lengths in characters (about four per token), and report.py sums them.
"""

import functools

from dr_agent.client import LLMToolClient

from . import context

_METHOD = "_generate_single_response_vllm"


def counted(generate):
    """Wrap a client's single-generation method so each call is logged to the current query."""
    if getattr(generate, "_mot_counted", False):
        return generate

    @functools.wraps(generate)
    async def wrapper(self, prompt, *args, **kwargs):
        text = await generate(self, prompt, *args, **kwargs)
        state = context.current()
        if state is not None:
            state.tracer.log(
                "llm_call", model=self.model_name,
                prompt_chars=len(prompt) if isinstance(prompt, str) else None,
                completion_chars=len(text) if isinstance(text, str) else None,
            )
        return text

    wrapper._mot_counted = True
    return wrapper


def install() -> None:
    """Count every vLLM generation from here on (idempotent)."""
    setattr(LLMToolClient, _METHOD, counted(getattr(LLMToolClient, _METHOD)))
