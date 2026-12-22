"""Render doctor conversations for Qwen3 with thinking disabled.

Inference and SFT use the same text. Every assistant turn carries the empty thinking block, as in
LlamaFactory's ``qwen3`` template with ``enable_thinking=false``. Hugging Face's chat template drops
that block from earlier assistant turns, so using it for prompts would make a multi-turn training
sequence disagree with the prompts seen during rollout.
"""

EMPTY_THINK = "<think>\n\n</think>\n\n"
ASSISTANT = "<|im_start|>assistant\n" + EMPTY_THINK


def _turn(message):
    role, content = message["role"], message["content"]
    if role not in ("system", "user", "assistant"):
        raise ValueError(f"Unsupported role {role}")
    if "<think>" in content or "</think>" in content:
        raise ValueError("Doctor messages must not contain thinking markers")
    if role == "assistant":
        return ASSISTANT + content + "<|im_end|>\n"
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def conversation(messages):
    """The complete conversation, used as one training sequence."""
    return "".join(_turn(m) for m in messages)


def prompt(messages):
    """The prompt for the next doctor turn."""
    if messages[-1]["role"] == "assistant":
        raise ValueError("A prompt must end with a user or system message")
    return conversation(messages) + ASSISTANT


def check(tokenizer, messages):
    """Confirm the renderer matches the official template where the two must agree."""
    first = [m for m in messages if m["role"] != "assistant"][:2]
    official = tokenizer.apply_chat_template(first, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    if prompt(first) != official:
        raise ValueError("Renderer disagrees with the Qwen3 template on the first doctor prompt")
    reply = first + [{"role": "assistant", "content": "A"}]
    if conversation(reply) != tokenizer.apply_chat_template(reply, tokenize=False, enable_thinking=False):
        raise ValueError("Renderer disagrees with the Qwen3 template on the final doctor turn")
