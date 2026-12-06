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


class RealLlmClient:
    """LlmClient over backend.llm.api: analyze_audio on the first connected Gemini surface with gemini-4-hydrogen,
    plan, write and check on the saved selection, and the content-refusal chain of design 17."""
    AUDIO_SURFACES = ('antigravity', 'oauth', 'apiKey')
    AUDIO_MODEL = 'gemini-4-hydrogen'
    REFUSAL_CHAIN = (('gemini', 'gemini-3.8-flash'), ('openai', 'gpt-6.2-astra'), ('xai', 'grok-4.7'))
    SUBSCRIPTIONS = {'gemini': ('antigravity', 'oauth'), 'openai': ('oauth',), 'xai': ('oauth',)}
    # The client cannot see the project's content level, so the lower level is asked for in the prompt itself.
    LOWER_LEVEL_NOTE = ('\n\nYour last answer was declined for its content. Write this one content level lower than asked '
                        '(bold becomes implied, implied becomes clean) and keep every other rule.')

    def __init__(self, call_json=None):
        from ..llm import api
        self._call_json = call_json or api.call_json

    def _audio_auth(self) -> str | None:
        from ..llm.api import is_connected
        return next((auth for auth in self.AUDIO_SURFACES if is_connected('gemini', auth)), None)

    def connected(self) -> dict[str, bool]:
        from ..llm import settings
        from ..llm.api import is_connected
        saved = settings.load()
        selected = is_connected(saved['provider'], saved['authModes'][saved['provider']])
        return {'analyze_audio': self._audio_auth() is not None, 'plan': selected, 'write': selected, 'check': selected}

    def _request(self, role: str, step: str, system: str, user: str, attachments) -> 'TextRequest':
        from ..llm.api import LlmError, TextRequest
        from ..llm.errors import connection_missing_message
        purpose = f'director-{step}'
        if role != 'analyze_audio':
            return TextRequest(system=system, user=user, attachments=tuple(attachments), purpose=purpose)
        auth = self._audio_auth()
        if auth is None:
            raise LlmError('NOT_CONNECTED', connection_missing_message('gemini'), 'gemini')
        return TextRequest(system=system, user=user, attachments=tuple(attachments), provider='gemini',
                           model=self.AUDIO_MODEL, auth_mode=auth, purpose=purpose)

    def _fallback_auth(self, provider: str, allow_key: bool) -> str | None:
        from ..llm.api import is_connected
        for auth in self.SUBSCRIPTIONS[provider] + (('apiKey',) if allow_key else ()):
            if is_connected(provider, auth):
                return auth
        return None

    def _second_model(self, request):
        """The hard check (design 13.2) on the first connected model of the role chain other than the saved selection,
        so a second model looks for the hard problems; the same model with a fresh request when none is connected."""
        from dataclasses import replace
        from ..llm import settings
        saved = settings.load()
        for provider, model in self.REFUSAL_CHAIN:
            auth = self._fallback_auth(provider, saved['allowApiKeyFallback'])
            if auth is not None and (provider, model) != (saved['provider'], saved['model']):
                return replace(request, provider=provider, model=model, auth_mode=auth, reasoning=None)
        return request

    def call_json(self, role, step: str, system: str, user: str, schema: dict,
                  attachments: tuple[Attachment, ...] = (), repairs: int = 2) -> tuple[dict, TextResult]:
        from dataclasses import replace
        from ..llm import settings
        from ..llm.api import LlmError
        from ..llm.errors import MODEL_DECLINED_MESSAGE
        request = self._request(role, step, system, user, attachments)
        if step == 'hard_check':
            request = self._second_model(request)
        try:
            return self._call_json(request, schema, repairs)
        except LlmError as failure:
            if failure.code != 'CONTENT_REFUSED':
                raise
            refused = failure
        # 1. Once more with the refusal noted and the content level one step lower.
        lowered = replace(request, user=request.user + self.LOWER_LEVEL_NOTE)
        try:
            return self._call_json(lowered, schema, repairs)
        except LlmError as failure:
            if failure.code != 'CONTENT_REFUSED':
                raise
        # 2. The short role chain: connected subscriptions only, a paid key only with allowApiKeyFallback.
        saved = settings.load()
        first = (request.provider or saved['provider'], request.model or saved['model'])
        for provider, model in self.REFUSAL_CHAIN:
            auth = self._fallback_auth(provider, saved['allowApiKeyFallback'])
            if auth is None or (provider, model) == first:
                continue
            try:
                return self._call_json(replace(lowered, provider=provider, model=model, auth_mode=auth, reasoning=None),
                                       schema, repairs)
            except LlmError:
                continue
        raise LlmError('CONTENT_REFUSED', MODEL_DECLINED_MESSAGE, refused.provider)
