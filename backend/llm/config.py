"""Constants of the weboss LLM integration (weboss server.js 28451-28592), and the clock the flows and refreshes read.

The two Google client secrets are the public installed-app secrets weboss ships in its source; they are stored joined
the way weboss stores them."""
from __future__ import annotations
import json
import os
import time

OAUTH_CALLBACK_PORT = 1455
REFRESH_BUFFER_MS = 300_000
REFRESH_TIMEOUT_S = 15

OAUTH_PROVIDERS = {
    'openai': {
        'clientId': 'app_EMoamEEZ73f0CkXaXp7hrann',
        'authorizeUrl': 'https://auth.openai.com/oauth/authorize',
        'tokenUrl': 'https://auth.openai.com/oauth/token',
        'redirectUri': 'http://localhost:1455/auth/callback',
        'scope': 'openid profile email offline_access',
        'useJson': False,
    },
    'anthropic': {
        'clientId': '9d1c250a-e61b-44d9-88ed-5944d1962f5e',
        'authorizeUrl': 'https://claude.ai/oauth/authorize',
        'tokenUrl': 'https://console.anthropic.com/v1/oauth/token',
        'redirectUri': 'https://console.anthropic.com/oauth/code/callback',
        'scope': 'org:create_api_key user:profile user:inference',
        'useJson': True,
    },
    'gemini': {
        'clientId': '681255809395-oo8ft2oprdrnp9e3aqf6av3hmdib135j.apps.googleusercontent.com',
        'clientSecret': ''.join(['GOCSPX', '-4uHgMPm', '-1o7Sk-geV6Cu5clXFsxl']),
        'authorizeUrl': 'https://accounts.google.com/o/oauth2/v2/auth',
        'tokenUrl': 'https://oauth2.googleapis.com/token',
        'redirectUri': 'http://localhost:1455/auth/callback',
        'scope': 'https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/userinfo.email '
                 'https://www.googleapis.com/auth/userinfo.profile openid',
        'useJson': False,
    },
    'xai': {
        'clientId': 'b1a00492-073a-47ea-816f-4c329264a828',
        'authorizeUrl': 'https://auth.x.ai/oauth/authorize',
        'tokenUrl': 'https://auth.x.ai/oauth2/token',
        'redirectUri': 'http://localhost:1455/auth/callback',
        'scope': 'openid profile email offline_access grok-cli:access api:access',
        'useJson': False,
    },
}

XAI_OAUTH = {
    'clientId': 'b1a00492-073a-47ea-816f-4c329264a828',
    'scope': 'openid profile email offline_access grok-cli:access api:access',
    'issuer': 'https://auth.x.ai',
    'discoveryUrl': 'https://auth.x.ai/.well-known/openid-configuration',
    'deviceGrantType': 'urn:ietf:params:oauth:grant-type:device_code',
}

ANTIGRAVITY_OAUTH = {
    'clientId': '1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com',
    'clientSecret': ''.join(['GOCSPX-K58FWR486L', 'dLJ1mLB8sXC4z6qDAf']),
    'authorizeUrl': 'https://accounts.google.com/o/oauth2/v2/auth',
    'tokenUrl': 'https://oauth2.googleapis.com/token',
    'redirectUri': 'http://localhost:1455/auth/callback',
    'scope': ' '.join([
        'openid',
        'https://www.googleapis.com/auth/cloud-platform',
        'https://www.googleapis.com/auth/userinfo.email',
        'https://www.googleapis.com/auth/userinfo.profile',
        'https://www.googleapis.com/auth/cclog',
        'https://www.googleapis.com/auth/experimentsandconfigs',
    ]),
    'userAgent': 'antigravity/1.19.6 darwin/arm64',
    'discoveryEndpoints': [
        'https://daily-cloudcode-pa.googleapis.com',
        'https://daily-cloudcode-pa.sandbox.googleapis.com',
        'https://cloudcode-pa.googleapis.com',
    ],
}

ANTIGRAVITY_TEXT_CLIENT_VERSION = os.environ.get('ANTIGRAVITY_TEXT_CLIENT_VERSION') or '2.23.1'
ANTIGRAVITY_TEXT_USER_AGENT = os.environ.get('ANTIGRAVITY_TEXT_USER_AGENT') or f'antigravity/hub/{ANTIGRAVITY_TEXT_CLIENT_VERSION} windows/amd64'
ANTIGRAVITY_TEXT_BODY_USER_AGENT = os.environ.get('ANTIGRAVITY_TEXT_BODY_USER_AGENT') or 'antigravity'
ANTIGRAVITY_TEXT_REQUEST_TYPE = os.environ.get('ANTIGRAVITY_TEXT_REQUEST_TYPE') or 'agent'
ANTIGRAVITY_TEXT_CLIENT_METADATA = json.dumps({'ideType': 'ANTIGRAVITY', 'platform': 'WINDOWS', 'pluginType': 'GEMINI'},
                                              separators=(',', ':'))
ANTIGRAVITY_TEXT_MAX_RETRIES = max(1, int(os.environ.get('ANTIGRAVITY_TEXT_MAX_RETRIES') or 5))
ANTIGRAVITY_TEXT_RETRY_DELAY_MS = max(0, int(os.environ.get('ANTIGRAVITY_TEXT_RETRY_DELAY_MS') or 5000))
ANTIGRAVITY_TEXT_FIRST_ANSWER_MS = max(1000, int(os.environ.get('ANTIGRAVITY_TEXT_FIRST_ANSWER_MS') or 120000))

# Connection labels (weboss lib/generationFailureOutcome.js). Qwen has no "Image Models" page, so Antigravity is
# reconnected in Settings like the others.
LABELS = {'openai': 'OpenAI', 'anthropic': 'Claude', 'gemini': 'Gemini', 'xai': 'Grok', 'kimi': 'Kimi',
          'antigravity': 'Antigravity'}
PLACE = 'Settings'

# Inline media per request (the moise limit).
INLINE_MEDIA_LIMIT = 12 * 1024 * 1024


def now_ms() -> int:
    """Milliseconds since the epoch. Tests patch this to move the clock."""
    return int(time.time() * 1000)
