from __future__ import annotations


def build_chat_messages(user_text: str, assistant_text: str | None = None):
    messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    if assistant_text is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    return messages


def render_chat_template(processor, tokenizer, messages, add_generation_prompt: bool) -> str:
    if processor is not None:
        return str(
            processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
            )
        )
    text_messages = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, list):
            content = "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
        text_messages.append({"role": msg["role"], "content": content})
    return str(
        tokenizer.apply_chat_template(
            text_messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    )
