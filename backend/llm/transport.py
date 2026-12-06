"""The one place HTTP clients and waits come from, so tests swap in httpx.MockTransport and a fake sleep."""
from __future__ import annotations
import time
import httpx

TRANSPORT: httpx.BaseTransport | None = None   # tests set an httpx.MockTransport


def client(timeout: float | httpx.Timeout = 30) -> httpx.Client:
    if not isinstance(timeout, httpx.Timeout):
        timeout = httpx.Timeout(timeout, connect=min(30.0, float(timeout)))
    return httpx.Client(transport=TRANSPORT, timeout=timeout)


def sleep(seconds: float) -> None:
    time.sleep(seconds)
