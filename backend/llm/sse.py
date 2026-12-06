"""Server-sent event readers for the provider streams."""
from __future__ import annotations
import json
from typing import Iterator
import httpx


def data_lines(response: httpx.Response) -> Iterator[dict]:
    """One JSON object per `data:` line (the Gemini, chat/completions and Messages streams). Lines that are not JSON
    are skipped, as weboss does."""
    for line in response.iter_lines():
        line = line.strip()
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if not data or data == '[DONE]':
            continue
        try:
            yield json.loads(data)
        except ValueError:
            continue


def events(response: httpx.Response) -> Iterator[dict]:
    """Blank-line separated events with their data lines joined (the Codex Responses stream)."""
    buffer: list[str] = []

    def flush():
        data = '\n'.join(buffer).strip()
        buffer.clear()
        if data and data != '[DONE]':
            try:
                return json.loads(data)
            except ValueError:
                return None
        return None

    for line in response.iter_lines():
        if line.strip() == '':
            event = flush()
            if event is not None:
                yield event
        elif line.startswith('data:'):
            buffer.append(line[5:].strip())
    event = flush()
    if event is not None:
        yield event
