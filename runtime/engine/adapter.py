import json

class Usage:
    def __init__(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


class AdapterResponse(dict):
    def __init__(self, content: str, usage: Usage) -> None:
        super().__init__(
            choices=[{"message": {"content": content}, "finish_reason": "stop"}]
        )
        self.usage = usage


def message_text(content) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)
