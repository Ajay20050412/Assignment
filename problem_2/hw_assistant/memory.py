"""Multi-turn session memory buffer storing conversation turns and cached hardware JSON."""

from dataclasses import dataclass, field
import json
import time
from typing import Any


@dataclass
class SessionMemory:
    """
    Maintains a session memory buffer containing:
      1. Historical conversation context (user & assistant messages)
      2. Previously gathered hardware JSON blobs keyed by tool name & args
    """

    turns: list[dict[str, str]] = field(default_factory=list)
    hardware_cache: dict[str, dict[str, Any]] = field(default_factory=dict)

    @staticmethod
    def _cache_key(tool_name: str, args: dict[str, Any] | None = None) -> str:
        canonical = json.dumps(args or {}, sort_keys=True, separators=(",", ":"))
        return f"{tool_name}:{canonical}"

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})

    def get_cached(self, tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Check cached hardware JSON blob before invoking a system tool."""
        key = self._cache_key(tool_name, args)
        entry = self.hardware_cache.get(key)
        if entry is not None:
            return entry["payload"]
        # Fallback match on tool_name when args is empty
        if not args:
            for k, v in self.hardware_cache.items():
                if k.startswith(f"{tool_name}:"):
                    return v["payload"]
        return None

    def put_cached(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        payload: dict[str, Any],
    ) -> None:
        key = self._cache_key(tool_name, args)
        self.hardware_cache[key] = {
            "tool_name": tool_name,
            "timestamp": time.time(),
            "payload": payload,
        }

    def all_cached_blobs(self) -> dict[str, dict[str, Any]]:
        """Return a mapping of tool_name -> latest cached hardware JSON payload."""
        out: dict[str, dict[str, Any]] = {}
        for entry in self.hardware_cache.values():
            out[entry["tool_name"]] = entry["payload"]
        return out

    def build_cached_context_block(self) -> str:
        blobs = self.all_cached_blobs()
        if not blobs:
            return "Cached hardware JSON context: (empty)"
        return "Cached hardware JSON context:\n" + json.dumps(blobs, indent=2)
