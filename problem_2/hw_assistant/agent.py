"""Hardware Q&A Orchestration Agent combining capability discovery, cache, safety, and anti-hallucination."""

from dataclasses import dataclass, field
import json
from typing import Any

from hw_assistant.capabilities import CapabilityReport, DynamicToolRegistry, discover_capabilities
from hw_assistant.config import Settings
from hw_assistant.executor import CommandRunner, SafeCommandExecutor, SecurityViolationError
from hw_assistant.llm_client import CloudFallbackClient, DeterministicLocalReasoner, OllamaToolClient
from hw_assistant.memory import SessionMemory
from hw_assistant.tools import TOOL_SPECS, ToolDispatcher


ANTI_HALLUCINATION_SYSTEM_PROMPT = """You are a local, privacy-preserving Linux Hardware Q&A Assistant.
STRICT RULES:
1. Base your response solely on the provided JSON tool output and cached hardware JSON context.
2. If the JSON does not contain the answer or a required tool is missing/restricted, state:
   "I cannot determine this hardware detail from system data" and list the missing tools.
3. Never guess, extrapolate, or fabricate hardware capacities, slot counts, or device models.
4. Check cached hardware JSON context before re-invoking any already-collected hardware tool.
5. Never attempt to invoke unavailable tools or construct arbitrary shell commands.
"""


@dataclass
class AgentTurnResult:
    """Structured turn outcome including answer text and execution telemetry."""

    answer: str
    tools_invoked: list[str] = field(default_factory=list)
    cache_hits: list[str] = field(default_factory=list)
    rejected_calls: list[str] = field(default_factory=list)
    provider: str = "deterministic"


class HardwareQAAgent:
    """Stateful multi-turn Linux hardware assistant."""

    def __init__(
        self,
        settings: Settings | None = None,
        capabilities: CapabilityReport | None = None,
        runner: CommandRunner | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.capabilities = capabilities or discover_capabilities()
        self.registry = DynamicToolRegistry(self.capabilities, TOOL_SPECS)
        self.executor = SafeCommandExecutor(self.settings, self.capabilities, runner=runner)
        self.dispatcher = ToolDispatcher(self.registry, self.executor)
        self.memory = SessionMemory()
        self.reasoner = DeterministicLocalReasoner()
        self.ollama = OllamaToolClient(self.settings.ollama_base_url, self.settings.ollama_model)
        self.cloud = CloudFallbackClient(self.settings)

    def build_system_prompt(self) -> str:
        """Assemble strict anti-hallucination prompt with dynamic tool registry & cache."""
        privacy_note = (
            f"Mode: 100% On-Device Private Mode (Ollama {self.settings.ollama_model}; zero hardware data leaves host)."
            if self.settings.offline_only
            else f"Mode: Cloud Fallback Enabled ({self.settings.llm_provider})."
        )
        return (
            f"{ANTI_HALLUCINATION_SYSTEM_PROMPT}\n"
            f"{privacy_note}\n"
            f"{self.registry.build_context_notice()}\n"
            f"{self.memory.build_cached_context_block()}"
        )

    def invoke_tool_safely(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Directly invoke an allow-listed tool with cache check and strict security validation.
        """
        args = dict(arguments or {})
        cached = self.memory.get_cached(tool_name, args)
        if cached is not None:
            return {"from_cache": True, "payload": cached}

        payload = self.dispatcher.execute(tool_name, args)
        self.memory.put_cached(tool_name, args, payload)
        return {"from_cache": False, "payload": payload}

    def ask(self, user_query: str) -> AgentTurnResult:
        """Process a user query with multi-turn memory, safe tool execution, and grounded synthesis."""
        self.memory.add_turn("user", user_query)
        tools_invoked: list[str] = []
        cache_hits: list[str] = []
        rejected_calls: list[str] = []
        provider_used = "deterministic"

        # Try configured LLM provider first (Ollama local offline or Cloud fallback),
        # seamlessly falling back to DeterministicLocalReasoner if Ollama server is not running.
        answer_text: str | None = None
        if self.settings.llm_provider in ("ollama", "openai", "anthropic"):
            try:
                answer_text, provider_used = self._run_llm_loop(
                    user_query, tools_invoked, cache_hits, rejected_calls
                )
            except Exception:
                answer_text = None

        if answer_text is None:
            provider_used = (
                f"offline-deterministic (Ollama {self.settings.ollama_model} standby)"
                if self.settings.offline_only
                else "deterministic"
            )
            available_names = set(self.registry.available_tools.keys())
            cached_blobs = self.memory.all_cached_blobs()

            # Check whether relevant cached blobs already exist for follow-ups
            q = user_query.lower()
            if any(k in q for k in ("ram", "memory", "dimm", "slot", "upgrade")) and "get_memory_topology" in cached_blobs:
                cache_hits.append("get_memory_topology")
            if any(k in q for k in ("gpu", "graphics", "vram", "nvidia", "display")) and "get_gpu_info" in cached_blobs:
                cache_hits.append("get_gpu_info")
            if any(k in q for k in ("cpu", "processor", "core", "thread")) and "get_cpu_info" in cached_blobs:
                cache_hits.append("get_cpu_info")
            if any(k in q for k in ("disk", "storage", "ssd", "hdd", "nvme", "drive")) and "get_block_devices" in cached_blobs:
                cache_hits.append("get_block_devices")
            if any(k in q for k in ("motherboard", "baseboard", "bios")) and "get_system_board_info" in cached_blobs:
                cache_hits.append("get_system_board_info")

            planned = self.reasoner.plan_tools(user_query, available_names, cached_blobs)
            for call in planned:
                try:
                    res = self.invoke_tool_safely(call.name, call.arguments)
                    if res["from_cache"]:
                        cache_hits.append(call.name)
                    else:
                        tools_invoked.append(call.name)
                except SecurityViolationError as exc:
                    rejected_calls.append(str(exc))

            answer_text = self.reasoner.synthesize_answer(
                user_query=user_query,
                cached_hardware=self.memory.all_cached_blobs(),
                missing_binaries=self.capabilities.missing_binaries(),
            )

        self.memory.add_turn("assistant", answer_text)
        return AgentTurnResult(
            answer=answer_text,
            tools_invoked=tools_invoked,
            cache_hits=cache_hits,
            rejected_calls=rejected_calls,
            provider=provider_used,
        )

    def _run_llm_loop(
        self,
        user_query: str,
        tools_invoked: list[str],
        cache_hits: list[str],
        rejected_calls: list[str],
    ) -> tuple[str, str]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.build_system_prompt()},
            *self.memory.turns[-8:],
        ]
        tool_schemas = self.registry.get_schemas()
        client = (
            self.ollama
            if (self.settings.offline_only or self.settings.llm_provider == "ollama")
            else self.cloud
        )
        provider = self.settings.ollama_model

        for _ in range(self.settings.max_tool_iterations):
            res = client.chat(messages=messages, tools=tool_schemas)
            provider = res.provider
            if not res.tool_calls:
                return res.content, provider

            for call in res.tool_calls:
                try:
                    outcome = self.invoke_tool_safely(call.name, call.arguments)
                    if outcome["from_cache"]:
                        cache_hits.append(call.name)
                    else:
                        tools_invoked.append(call.name)
                    tool_output = json.dumps(outcome["payload"])
                except SecurityViolationError as exc:
                    rejected_calls.append(str(exc))
                    tool_output = json.dumps({"error": str(exc), "rejected": True})

                messages.append({"role": "tool", "name": call.name, "content": tool_output})

        final = client.chat(messages=messages, tools=[])
        return final.content, final.provider
