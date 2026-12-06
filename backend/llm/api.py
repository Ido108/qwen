"""The one entry point for text model calls (shared types; the provider calls are filled in by the LLM package)."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal

ERROR_CODES = ('OAUTH_RECONNECT_REQUIRED', 'NOT_CONNECTED', 'CONTENT_REFUSED', 'USAGE_LIMIT',
               'UNSUPPORTED_ATTACHMENT', 'TIMEOUT', 'PROVIDER_ERROR')


@dataclass(frozen=True)
class Attachment:
    kind: Literal['image', 'audio', 'video']
    mime: str
    data: bytes
    name: str = ''


@dataclass(frozen=True)
class TextRequest:
    system: str
    user: str
    attachments: tuple[Attachment, ...] = ()
    json_mode: bool = True
    provider: str | None = None        # None = the saved selection
    model: str | None = None
    auth_mode: str | None = None
    reasoning: str | None = None       # None = the model default (registry rules)
    max_output_tokens: int = 16384
    temperature: float | None = 0.2
    purpose: str = 'director'
    timeout_s: float = 1800


@dataclass(frozen=True)
class TextResult:
    text: str
    provider: str
    model: str
    auth_mode: str
    wire_model: str | None
    usage: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)
    fallback: dict | None = None


class LlmError(RuntimeError):
    """A failed model call. `code` is one of ERROR_CODES; `provider` is the provider that failed, when known."""

    def __init__(self, code: str, message: str | None = None, provider: str | None = None):
        if code not in ERROR_CODES:
            raise ValueError(f'Unknown LLM error code {code}')
        super().__init__(message or code)
        self.code = code
        self.provider = provider


def call_text_model(req: TextRequest) -> TextResult:
    raise LlmError('NOT_CONNECTED', 'No model is connected.')


def call_json(req: TextRequest, schema: dict, repairs: int = 2) -> tuple[dict, TextResult]:
    raise LlmError('NOT_CONNECTED', 'No model is connected.')
