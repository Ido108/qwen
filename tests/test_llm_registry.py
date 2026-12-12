"""The text model registry against the pinned weboss snapshot (design 7.6, models.md 1.4 and 1.5)."""
from __future__ import annotations
import tests.test_llm_support  # noqa: F401 - sets the scratch data folder before the first backend import
import json
import unittest
from pathlib import Path
from backend.llm import registry
from backend.llm.params import anthropic_thinking, gemini_thinking_config, openai_reasoning_effort, supports_openai_chat_temperature, xai_reasoning_effort

SNAPSHOT = json.loads((Path(registry.__file__).parent / 'registry_snapshot.json').read_text(encoding='utf-8'))


class SnapshotTests(unittest.TestCase):
    def test_every_provider_and_auth_mode_matches_the_snapshot(self):
        self.assertEqual(set(SNAPSHOT['models']), set(registry.PROVIDERS))
        for provider, modes in SNAPSHOT['models'].items():
            for auth_mode in registry.AUTH_MODES:
                ids = [m['id'] for m in registry.get_models_for_auth_mode(provider, auth_mode)]
                self.assertEqual(ids, modes.get(auth_mode, []), f'{provider} {auth_mode}')
        self.assertIn('9d68a87', SNAPSHOT['source'])

    def test_ids_are_unique_and_rows_complete(self):
        ids = [m['id'] for models in registry.BUILTIN_MODELS.values() for m in models]
        self.assertEqual(len(ids), len(set(ids)))
        rows = registry.models_for('anthropic', 'oauth')
        self.assertEqual(rows[0], {'id': 'claude-fable-5-2', 'name': 'Claude Fable 5.2', 'reasoningLevels': ['low', 'medium', 'high', 'xhigh', 'max'],
                                   'defaultReasoning': 'low', 'maxOutputTokens': 65536})


class FilterTests(unittest.TestCase):
    def ids(self, provider, auth_mode):
        return [m['id'] for m in registry.get_models_for_auth_mode(provider, auth_mode)]

    def test_per_auth_filters(self):
        self.assertNotIn('gemini-2.5-pro', self.ids('gemini', 'oauth'))
        self.assertNotIn('claude-opus-5', self.ids('anthropic', 'oauth'))
        self.assertIn('claude-haiku-5-5', self.ids('anthropic', 'oauth'))
        self.assertIn('grok-4.7-build-fast', self.ids('xai', 'oauth'))
        self.assertNotIn('grok-4.7-build-fast', self.ids('xai', 'apiKey'))
        self.assertNotIn('gpt-5.5', self.ids('openai', 'oauth'))
        for auth_mode in registry.AUTH_MODES:
            self.assertEqual(self.ids('openai', auth_mode)[:2], ['gpt-6.3-astra', 'gpt-6.2-astra'], auth_mode)

    def test_defaults_and_auto_pick(self):
        self.assertEqual((registry.DEFAULT_PROVIDER, registry.DEFAULT_MODEL), ('gemini', 'gemini-3.8-flash'))
        self.assertEqual(registry.DEFAULT_AUTH_MODES, {'gemini': 'oauth', 'openai': 'oauth', 'anthropic': 'oauth', 'xai': 'apiKey', 'kimi': 'apiKey'})
        self.assertEqual(registry.DEFAULT_MODEL_PARAMS, {'maxOutputTokens': 16384, 'reasoning': 'off', 'temperature': 0.2})
        pick = lambda p, a, r=None: registry.pick_auto_selected_model_id(p, registry.get_models_for_auth_mode(p, a), r)  # noqa: E731
        self.assertEqual([pick('gemini', 'oauth'), pick('openai', 'oauth'), pick('anthropic', 'oauth'), pick('anthropic', 'apiKey'),
                          pick('xai', 'apiKey'), pick('kimi', 'apiKey')],
                         ['gemini-3.8-flash', 'gpt-6.3-astra', 'claude-fable-5-2', 'claude-fable-5-2', 'grok-4.7', 'kimi-k2.5'])
        self.assertEqual(pick('openai', 'oauth', 'gpt-6-luna'), 'gpt-6-luna')
        self.assertEqual(pick('openai', 'oauth', 'gpt-5.5'), 'gpt-6.3-astra')
        self.assertEqual(pick('openai', 'apiKey', 'gpt-6.2-astra'), 'gpt-6.2-astra')
        self.assertEqual(registry.remembered_text_model({'openai:apiKey': 'gpt-5.5', 'openai': 'gpt-6-sol'}, 'openai', 'apiKey'), 'gpt-5.5')


class ReasoningTests(unittest.TestCase):
    def test_levels_and_defaults(self):
        cases = {('gemini-3.8-flash', 'oauth'): (['low', 'medium', 'high'], 'medium'),
                 ('gemini-4-hydrogen', 'oauth'): (['low', 'medium', 'high', 'xhigh'], 'medium'),
                 ('gemini-2.5-flash', 'apiKey'): (['off', 'low', 'medium', 'high', 'max'], 'off'),
                 ('gpt-6.3-astra', 'oauth'): (['low', 'medium', 'high', 'xhigh', 'max'], 'low'),
                 ('gpt-6.3-astra', 'apiKey'): (['low', 'medium', 'high', 'xhigh', 'max'], 'low'),
                 ('gpt-6.2-astra', 'oauth'): (['low', 'medium', 'high', 'xhigh', 'max'], 'medium'),
                 ('gpt-6-luna', 'oauth'): (['off', 'low', 'medium', 'high', 'xhigh', 'max'], 'off'),
                 ('gpt-5-mini', 'apiKey'): (['minimal', 'low', 'medium', 'high'], 'minimal'),
                 ('claude-fable-5-2', 'oauth'): (['low', 'medium', 'high', 'xhigh', 'max'], 'low'),
                 ('claude-sonnet-4-6', 'oauth'): (['off', 'low', 'medium', 'high', 'max'], 'off'),
                 ('grok-4.3-latest', 'apiKey'): (['off', 'low', 'medium', 'high'], 'off'),
                 ('kimi-k2.5', 'apiKey'): (['off', 'high'], 'off')}
        for (model, auth_mode), (levels, default) in cases.items():
            got = registry.get_model_reasoning_levels(model, auth_mode)
            self.assertEqual((got, registry.get_default_reasoning_level(model, auth_mode, got)), (levels, default), model)
        self.assertEqual(registry.get_reasoning_level_label('gpt-5.6-terra', 'off'), 'none')
        self.assertEqual(registry.get_reasoning_level_label('grok-4.3-latest', 'off'), 'none')

    def test_params_normalize(self):
        self.assertEqual(registry.normalize_model_params_for_model('gpt-4.1', {'reasoning': 'high', 'maxOutputTokens': 999999}),
                         {'maxOutputTokens': 32768, 'reasoning': 'off', 'temperature': 0.2})
        self.assertEqual(registry.normalize_model_params_for_model('gemini-4-hydrogen', {'reasoning': 'max'})['reasoning'], 'xhigh')
        self.assertEqual(registry.get_model_max_output_tokens('gemini-2.5-flash-lite'), 65536)
        self.assertEqual(registry.get_model_max_output_tokens('gpt-6.3-astra'), 128000)
        self.assertEqual(registry.normalize_model_params_for_model('gpt-6.3-astra', {'reasoning': 'off'}, 'oauth')['reasoning'], 'low')

    def test_wire_parameters(self):
        self.assertEqual(gemini_thinking_config('gemini-4-hydrogen', 'max'), {'thinkingLevel': 'xhigh'})
        self.assertEqual(gemini_thinking_config('gemini-3.8-flash', 'max'), {'thinkingLevel': 'high'})
        self.assertEqual(gemini_thinking_config('gemini-2.5-pro', 'medium'), {'thinkingBudget': 8192})
        self.assertIsNone(gemini_thinking_config('gemini-3.8-flash', 'off'))
        self.assertEqual([openai_reasoning_effort('gpt-6.1-terra', 'off'), openai_reasoning_effort('gpt-6.2-astra', 'off'),
                          openai_reasoning_effort('gpt-5.2', 'max'), openai_reasoning_effort('gpt-5.6-sol', 'max'),
                          openai_reasoning_effort('gpt-5-mini', 'minimal')], ['none', None, 'xhigh', 'max', 'minimal'])
        self.assertFalse(supports_openai_chat_temperature('gpt-6.2-astra'))
        self.assertEqual([openai_reasoning_effort('gpt-6.3-astra', level) for level in ('off', 'minimal', 'low', 'max')],
                         [None, 'low', 'low', 'max'])
        self.assertFalse(supports_openai_chat_temperature('gpt-6.3-astra'))
        self.assertTrue(supports_openai_chat_temperature('gpt-5.2', 'none'))
        self.assertFalse(supports_openai_chat_temperature('gpt-5.2', 'high'))
        self.assertTrue(supports_openai_chat_temperature('gpt-4.1'))
        self.assertEqual([xai_reasoning_effort('grok-4.7', 'max'), xai_reasoning_effort('grok-4.3-latest', 'off'),
                          xai_reasoning_effort('grok-3', 'high')], ['xhigh', 'none', None])
        self.assertEqual(anthropic_thinking('claude-haiku-5-5', 'minimal'), {'thinkingType': 'adaptive', 'thinkingEffort': 'low'})
        self.assertEqual(anthropic_thinking('claude-sonnet-4-5-20250929', 'high'), {'thinkingType': 'enabled', 'thinkingBudget': 20000})
        self.assertEqual(anthropic_thinking('claude-fable-5-2', 'off'), {})


class RetirementTests(unittest.TestCase):
    def test_saved_models_move_to_their_replacements(self):
        migrate = registry.migrate_saved_text_model
        self.assertEqual(migrate('gemini', 'gemini-3-pro-preview', 'oauth'), 'gemini-3.1-pro-preview')
        self.assertEqual(migrate('xai', 'grok-4-fast', 'apiKey'), 'grok-4.7')
        self.assertEqual(migrate('xai', 'grok-4.7-build-fast', 'apiKey'), 'grok-4.7')
        self.assertEqual(migrate('xai', 'grok-4.7-build-fast', 'oauth'), 'grok-4.7-build-fast')
        self.assertEqual(migrate('openai', 'gpt-5.5', 'oauth'), 'gpt-5.6-terra')
        self.assertEqual(migrate('openai', 'o3', 'oauth'), 'gpt-5.6-terra')
        self.assertEqual(migrate('openai', 'gpt-5.5', 'apiKey'), 'gpt-5.5')
        self.assertEqual(migrate('anthropic', 'claude-3-5-sonnet-20241022', 'apiKey'), 'claude-sonnet-5')
        self.assertEqual(migrate('anthropic', 'claude-sonnet-4-5-20250929', 'apiKey'), 'claude-sonnet-4-5-20250929')


if __name__ == '__main__':
    unittest.main()
