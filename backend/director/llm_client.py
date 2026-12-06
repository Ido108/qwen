"""The Director's view of the LLM layer: four roles, JSON answers checked against a schema (design 7.5).
RealLlmClient over backend.llm.api is added below the protocol."""
from __future__ import annotations
from typing import Literal, Protocol
from ..llm.api import Attachment, TextResult

Role = Literal['analyze_audio', 'plan', 'write', 'check']
ROLES: tuple[str, ...] = Role.__args__


class LlmClient(Protocol):
    def call_json(self, role: Role, step: str, system: str, user: str,
                  schema: dict, attachments: tuple[Attachment, ...] = (), repairs: int = 2) -> tuple[dict, TextResult]: ...
    def connected(self) -> dict[str, bool]: ...      # {'analyze_audio': bool, 'plan': bool, 'write': bool, 'check': bool}
