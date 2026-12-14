"""Local Ollama (Qwen2.5-7B / Llama-3.2-3B), optional cloud fallback, and deterministic grounded reasoner."""

from dataclasses import dataclass, field
import json
import re
from typing import Any

import httpx

from hw_assistant.config import Settings


@dataclass
class PlannedToolCall:
    """Structured tool invocation requested by the LLM or deterministic router."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResult:
    """Normalized response from either a tool-calling LLM or grounded local synthesizer."""

    tool_calls: list[PlannedToolCall] = field(default_factory=list)
    content: str = ""
    provider: str = "deterministic"


class OllamaToolClient:
    """
    Completely private local LLM engine via Ollama (`/api/chat`) supporting Qwen2.5-7B-Instruct
    and Llama-3.2-3B-Instruct. Zero hardware data leaves the host machine.
    """

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResult:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=20.0,
        )
        resp.raise_for_status()
        msg = resp.json().get("message", {})
        calls: list[PlannedToolCall] = []
        for raw_call in msg.get("tool_calls") or []:
            fn = raw_call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(PlannedToolCall(name=fn["name"], arguments=args))
        return LLMResult(
            tool_calls=calls,
            content=msg.get("content", ""),
            provider=f"ollama:{self.model}",
        )


class CloudFallbackClient:
    """Optional OpenAI/Anthropic fallback (only active when OFFLINE_ONLY=false)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResult:
        if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": self.settings.openai_model,
                    "messages": messages,
                    "tools": tools,
                    "temperature": 0.0,
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            calls: list[PlannedToolCall] = []
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                args = json.loads(fn.get("arguments") or "{}")
                calls.append(PlannedToolCall(name=fn["name"], arguments=args))
            return LLMResult(
                tool_calls=calls,
                content=msg.get("content") or "",
                provider=f"openai:{self.settings.openai_model}",
            )
        raise RuntimeError("No cloud LLM API key configured")


class DeterministicLocalReasoner:
    """
    Offline deterministic tool planner & JSON-grounded response synthesizer.

    Guarantees:
      - Checks cached hardware context first before requesting tools
      - Never requests unavailable/unregistered tools
      - Never hallucinates hardware specs; explicitly states when data is unavailable
    """

    def plan_tools(
        self,
        user_query: str,
        available_tool_names: set[str],
        cached_hardware: dict[str, dict[str, Any]],
    ) -> list[PlannedToolCall]:
        q = user_query.lower()
        requested: list[PlannedToolCall] = []

        # Detect arbitrary command injection attempts asking to run raw shell strings
        if any(p in q for p in ("rm -rf", "&&", ";", "/etc/shadow", "curl ")):
            return []

        if any(k in q for k in ("ram", "memory", "dimm", "slot", "upgrade")):
            if "get_memory_topology" in available_tool_names and "get_memory_topology" not in cached_hardware:
                requested.append(
                    PlannedToolCall(name="get_memory_topology", arguments={"include_empty_slots": True})
                )

        if any(k in q for k in ("gpu", "graphics", "vram", "nvidia", "display", "video card")):
            if "get_gpu_info" in available_tool_names and "get_gpu_info" not in cached_hardware:
                requested.append(PlannedToolCall(name="get_gpu_info", arguments={}))

        if any(k in q for k in ("cpu", "processor", "core", "cores", "thread", "threads", "clock")):
            if "get_cpu_info" in available_tool_names and "get_cpu_info" not in cached_hardware:
                requested.append(PlannedToolCall(name="get_cpu_info", arguments={}))

        if any(k in q for k in ("disk", "storage", "ssd", "hdd", "nvme", "drive", "partition", "mount")):
            if "get_block_devices" in available_tool_names and "get_block_devices" not in cached_hardware:
                dev_match = re.search(r"\b(nvme\d+n\d+|sd[a-z]+|vd[a-z]+)\b", q)
                args = {"device_name": dev_match.group(1)} if dev_match else {}
                requested.append(PlannedToolCall(name="get_block_devices", arguments=args))

        if any(k in q for k in ("motherboard", "baseboard", "bios", "board")):
            if "get_system_board_info" in available_tool_names and "get_system_board_info" not in cached_hardware:
                requested.append(PlannedToolCall(name="get_system_board_info", arguments={}))

        if any(k in q for k in ("overview", "summary", "full specs", "system info")):
            if "get_hardware_overview" in available_tool_names and "get_hardware_overview" not in cached_hardware:
                requested.append(PlannedToolCall(name="get_hardware_overview", arguments={}))

        return requested

    def synthesize_answer(
        self,
        user_query: str,
        cached_hardware: dict[str, dict[str, Any]],
        missing_binaries: list[str],
    ) -> str:
        q = user_query.lower()
        parts: list[str] = []

        if any(k in q for k in ("ram", "memory", "dimm", "slot", "upgrade")):
            mem = cached_hardware.get("get_memory_topology")
            if mem:
                d = mem.get("data", {})
                if mem.get("partial_data"):
                    installed = d.get("installed_total_gb")
                    avail = d.get("runtime_memory", {}).get("available_gb")
                    missing = ", ".join(mem.get("missing_tools") or ["dmidecode"])
                    parts.append(
                        f"Runtime RAM detected: {installed} GB installed ({avail} GB available). "
                        f"I cannot determine this hardware detail from system data (physical RAM slots "
                        f"and maximum motherboard capacity). Missing/unavailable tool: {missing}."
                    )
                else:
                    parts.append(
                        f"You have {d.get('installed_total_gb')} GB installed in "
                        f"{d.get('used_slots')} of {d.get('total_slots')} slots "
                        f"({d.get('free_slots')} free slot(s)). "
                        f"Maximum supported motherboard capacity is {d.get('maximum_capacity')} "
                        f"(upgrade headroom: {d.get('upgrade_headroom_gb')} GB)."
                    )
            else:
                parts.append(
                    "I cannot determine this hardware detail from system data. "
                    f"Missing tools: {', '.join(missing_binaries) or 'memory tools'}."
                )

        if any(k in q for k in ("gpu", "graphics", "vram", "nvidia", "display", "video card")):
            gpu = cached_hardware.get("get_gpu_info")
            if gpu and gpu.get("data", {}).get("gpu_count", 0) > 0:
                d = gpu["data"]
                desc = []
                for c in d.get("controllers", []):
                    desc.append(f"{c.get('vendor')} {c.get('model')} ({c.get('controller_type')})")
                for nv in d.get("nvidia_telemetry", []):
                    desc.append(
                        f"{nv['name']} (Driver {nv['driver_version']}, "
                        f"VRAM {nv['memory_used_mb']}/{nv['memory_total_mb']} MB, "
                        f"Temp {nv['temperature_c']}°C)"
                    )
                parts.append("GPU detected: " + "; ".join(desc) + ".")
            else:
                missing = ", ".join(
                    (gpu.get("missing_tools") if gpu else []) or ["lspci", "nvidia-smi"]
                )
                parts.append(
                    "I cannot determine this hardware detail from system data (GPU info unavailable). "
                    f"Missing tools: {missing}."
                )

        if any(k in q for k in ("cpu", "processor", "core", "cores", "thread", "threads", "clock")):
            cpu = cached_hardware.get("get_cpu_info")
            if cpu and cpu.get("data"):
                d = cpu["data"]
                parts.append(
                    f"CPU: {d.get('model_name')} ({d.get('architecture')}), "
                    f"{d.get('physical_cores')} physical cores / {d.get('logical_cpus')} threads."
                )
            else:
                parts.append(
                    "I cannot determine this hardware detail from system data (CPU info unavailable). "
                    "Missing tools: lscpu."
                )

        if any(k in q for k in ("disk", "storage", "ssd", "hdd", "nvme", "drive", "partition", "mount")):
            blk = cached_hardware.get("get_block_devices")
            if blk and blk.get("data", {}).get("disks"):
                disks = blk["data"]["disks"]
                lines = [
                    f"{dk['name']} ({dk['size']}, {dk['media_class']}, model={dk.get('model') or 'Unknown'})"
                    for dk in disks
                ]
                parts.append("Storage drives: " + "; ".join(lines) + ".")
            else:
                parts.append(
                    "I cannot determine this hardware detail from system data (storage info unavailable). "
                    "Missing tools: lsblk."
                )

        if any(k in q for k in ("motherboard", "baseboard", "bios", "board")):
            brd = cached_hardware.get("get_system_board_info")
            if brd and brd.get("data"):
                d = brd["data"]
                parts.append(
                    f"Motherboard: {d.get('manufacturer')} {d.get('product_name')}"
                    + (f" (BIOS {d.get('bios_version')})" if d.get("bios_version") else "")
                    + "."
                )
            else:
                parts.append(
                    "I cannot determine this hardware detail from system data. Missing tools: dmidecode."
                )

        if not parts:
            # Unsupported hardware aspect (e.g., battery cycles, webcam specs, etc.) -> anti-hallucination
            missing_str = ", ".join(missing_binaries) if missing_binaries else "no matching inspection tool"
            return (
                "I cannot determine this hardware detail from system data. "
                f"Unavailable/missing tools for this request: {missing_str}."
            )

        return " ".join(parts)
