from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_TOTAL_CHARS = 128_000
MODEL_ID_PATTERN = r"^[a-zA-Z0-9._:-]{1,64}$"


class ToolCallFunctionSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    arguments: str = Field(default="{}", max_length=32000)


class ToolCallSchema(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    type: Literal["function"] = "function"
    function: ToolCallFunctionSchema


class ChatMessageSchema(BaseModel):
    """OpenAI-compatible chat message: text, tool calls, and tool outputs."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=32000)
    tool_calls: list[ToolCallSchema] | None = Field(default=None, max_length=32)
    tool_call_id: str | None = Field(default=None, max_length=128)
    name: str | None = Field(default=None, max_length=128)

    @field_validator("role", mode="before")
    @classmethod
    def _developer_is_system(cls, value: Any) -> Any:
        return "system" if value == "developer" else value

    @field_validator("content", mode="before")
    @classmethod
    def _join_text_parts(cls, value: Any) -> Any:
        if value is None or not isinstance(value, list):
            return value
        if not all(
            isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
            for p in value
        ):
            # Images cannot be masked, so they are refused instead of forwarded.
            raise ValueError("only text content is supported")
        return "\n".join(p["text"] for p in value)

    @model_validator(mode="after")
    def _check_message(self) -> "ChatMessageSchema":
        if self.content is None and not (self.role == "assistant" and self.tool_calls):
            raise ValueError("content is required unless assistant returns tool_calls")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool_call_id is required for tool messages")
        return self


class StreamOptionsSchema(BaseModel):
    include_usage: bool = False


class ChatCompletionRequestSchema(BaseModel):
    """OpenAI-compatible /v1/chat/completions request body."""

    model: str = Field(default="auto", pattern=MODEL_ID_PATTERN)
    messages: list[ChatMessageSchema] = Field(min_length=1, max_length=100)
    stream: bool = False
    stream_options: StreamOptionsSchema | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    n: int | None = None
    tools: list[dict[str, Any]] | None = Field(default=None, max_length=64)
    tool_choice: str | dict[str, Any] | None = None
    functions: list[Any] | None = None
    response_format: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check(self) -> "ChatCompletionRequestSchema":
        total_chars = sum(
            len(m.content or "") + sum(len(tc.function.arguments) for tc in (m.tool_calls or ()))
            for m in self.messages
        )
        if total_chars > MAX_TOTAL_CHARS:
            raise ValueError(f"messages exceed {MAX_TOTAL_CHARS} characters in total")
        if self.functions:
            raise ValueError("legacy functions parameter is not supported; use tools")
        if self.tools:
            for tool in self.tools:
                fn = tool.get("function") if isinstance(tool, dict) else None
                if (
                    not isinstance(tool, dict)
                    or tool.get("type") != "function"
                    or not isinstance(fn, dict)
                    or not isinstance(fn.get("name"), str)
                    or not fn["name"].strip()
                ):
                    raise ValueError("each tool must be a function definition with a name")
        if self.n not in (None, 1):
            raise ValueError("only n=1 is supported")
        if self.response_format is not None:
            fmt_type = self.response_format.get("type")
            if fmt_type not in ("text", "json_object", "json_schema"):
                raise ValueError("response_format.type must be text, json_object, or json_schema")
            if fmt_type == "json_schema" and not isinstance(
                self.response_format.get("json_schema"), dict
            ):
                raise ValueError("response_format.json_schema must be an object")
        if len(self.stop_sequences) > 4 or any(len(s) > 64 for s in self.stop_sequences):
            raise ValueError("at most 4 stop sequences of 64 characters")
        return self

    @property
    def stop_sequences(self) -> tuple[str, ...]:
        if isinstance(self.stop, str):
            return (self.stop,)
        return tuple(self.stop or ())


class XrayPreviewRequestSchema(BaseModel):
    """Bounded payload for live PII masking preview."""

    text: str = Field(default="", max_length=10000)


class AuditSearchSchema(BaseModel):
    """The value is hashed and discarded; it goes in the body to stay out of access logs."""

    value: str = Field(min_length=3, max_length=300)


class ChoiceMessageSchema(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChoiceSchema(BaseModel):
    index: int
    finish_reason: str
    message: ChoiceMessageSchema


class UsageSchema(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponseSchema(BaseModel):
    """OpenAI-compatible /v1/chat/completions response body."""

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChoiceSchema]
    usage: UsageSchema


class AnthropicToolSchema(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=4000)
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class AnthropicMessageSchema(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[dict[str, Any]]


class AnthropicMessageRequestSchema(BaseModel):
    """Anthropic-compatible /v1/messages request body."""

    model: str = Field(default="auto", pattern=MODEL_ID_PATTERN)
    max_tokens: int = Field(default=1024, ge=1)
    messages: list[AnthropicMessageSchema] = Field(min_length=1, max_length=100)
    system: str | list[dict[str, Any]] | None = None
    stream: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    stop_sequences: list[str] | None = None
    tools: list[AnthropicToolSchema] | None = Field(default=None, max_length=64)
    tool_choice: dict[str, Any] | str | None = None

    @model_validator(mode="after")
    def _check(self) -> "AnthropicMessageRequestSchema":
        if self.stop_sequences and (
            len(self.stop_sequences) > 4 or any(len(s) > 64 for s in self.stop_sequences)
        ):
            raise ValueError("at most 4 stop_sequences of 64 characters")
        if isinstance(self.system, str):
            total_chars = len(self.system)
        elif isinstance(self.system, list):
            total_chars = 0
            for block in self.system:
                if not isinstance(block, dict) or block.get("type") != "text":
                    raise ValueError("system blocks must have type='text'")
                total_chars += len(str(block.get("text", "")))
        else:
            total_chars = 0
        for m in self.messages:
            if isinstance(m.content, str):
                total_chars += len(m.content)
            else:
                for block in m.content:
                    btype = block.get("type")
                    if btype == "text":
                        total_chars += len(str(block.get("text", "")))
                    elif btype == "tool_result":
                        total_chars += len(str(block.get("content", "")))
                    elif btype == "tool_use":
                        total_chars += len(str(block.get("input", "")))
                    else:
                        raise ValueError(f"unsupported content block type: {btype}")
        if total_chars > MAX_TOTAL_CHARS:
            raise ValueError(f"messages exceed {MAX_TOTAL_CHARS} characters in total")
        return self
