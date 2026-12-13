"""Which conversation does a request belong to?

Turns of one conversation should return to the engine that already holds its prompt
in cache. Hashing the first few hundred characters does not work for that: agents
share a long system prompt, so every session looks the same and they all pile onto
one engine.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

# A raw completion prompt has no message boundaries to go by.
_PROMPT_CHARS = 4096


def affinity_key(body: Dict[str, Any], session_id: Optional[str] = None) -> str:
    """A string that stays the same across the turns of one conversation.

    In order: an explicit session id (header), OpenAI's ``prompt_cache_key``, then
    every message up to and including the first user message. That part of a chat
    does not change between turns and differs between tasks.
    """
    explicit = session_id or body.get("prompt_cache_key")
    if explicit:
        return f"id:{explicit}"
    messages = body.get("messages")
    if not messages:
        return str(body.get("prompt") or "")[:_PROMPT_CHARS]
    head = []
    for message in messages:
        head.append([message.get("role"), message.get("content")])
        if message.get("role") == "user":
            break
    return json.dumps(head, sort_keys=True, default=str)
