"""
End-to-end demonstration of Problem 2: Local Linux Hardware Q&A Assistant.

Demonstrates:
  1. Startup system capability discovery via shutil.which() & DynamicToolRegistry
  2. Multi-turn Q&A with SessionMemory caching:
       Turn 1: RAM upgrade capacity (`get_memory_topology`)
       Turn 2: Follow-up on free slots (resolved from cache)
       Turn 3: "and what about the GPU?" (`get_gpu_info`)
       Turn 4: Storage drives (`get_block_devices`)
  3. Allow-list & shell-injection security rejection (`dmidecode; rm -rf /`)
  4. Anti-hallucination fallback when `dmidecode` is missing
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from hw_assistant.agent import HardwareQAAgent
from hw_assistant.capabilities import discover_capabilities
from hw_assistant.config import Settings
from hw_assistant.executor import SecurityViolationError
from conftest import MockLinuxRunner


def main() -> None:
    print("\n=== 1. STARTUP CAPABILITY DISCOVERY & DYNAMIC TOOL REGISTRY ===")
    available = {
        "lsblk": "/usr/bin/lsblk",
        "dmidecode": "/usr/sbin/dmidecode",
        "lscpu": "/usr/bin/lscpu",
        "inxi": "/usr/bin/inxi",
        "lspci": "/usr/bin/lspci",
        "free": "/usr/bin/free",
        "nvidia-smi": "/usr/bin/nvidia-smi",
        "sudo": "/usr/bin/sudo",
        "jc": None,
    }
    caps = discover_capabilities(
        which_fn=lambda name: available.get(name),
        path_exists_fn=lambda p: p in ("/proc/meminfo", "/proc/cpuinfo", "/sys/class/dmi/id", "/sys/block"),
        is_root=False,
    )
    runner = MockLinuxRunner(allow_dmidecode=True, has_nvidia=True)
    agent = HardwareQAAgent(
        settings=Settings(llm_provider="deterministic", ollama_model="qwen2.5:7b", offline_only=True),
        capabilities=caps,
        runner=runner,
    )
    print(agent.registry.build_context_notice())

    print("\n=== 2. MULTI-TURN HARDWARE Q&A WITH CACHED FOLLOW-UP ===")
    queries = [
        "Can I upgrade my RAM, and by how much?",
        "How many free RAM slots did you find?",
        "and what about the GPU?",
        "What SSD/HDD storage drives are installed?",
    ]
    for q in queries:
        res = agent.ask(q)
        print(f"\n[User]: {q}")
        print(f"[Assistant]: {res.answer}")
        print(f"  -> tools_invoked={res.tools_invoked} | cache_hits={res.cache_hits}")

    print("\n=== 3. SECURITY ALLOW-LIST GUARDRAIL TEST ===")
    try:
        agent.invoke_tool_safely("run_command('dmidecode; rm -rf /')", {})
    except SecurityViolationError as exc:
        print(f"  Blocked unsafe tool call: {exc}")

    print("\n=== 4. MISSING DMIDECODE & ANTI-HALLUCINATION FALLBACK ===")
    no_dmi_caps = discover_capabilities(
        which_fn=lambda name: None if name == "dmidecode" else available.get(name),
        path_exists_fn=lambda p: p in ("/proc/meminfo", "/proc/cpuinfo"),
        is_root=False,
    )
    degraded_agent = HardwareQAAgent(
        settings=Settings(llm_provider="deterministic", offline_only=True),
        capabilities=no_dmi_caps,
        runner=MockLinuxRunner(allow_dmidecode=False, has_nvidia=False),
    )
    degraded_res = degraded_agent.ask("Can I upgrade my RAM?")
    print(f"[Missing dmidecode Context]: {degraded_agent.registry.build_context_notice().splitlines()[-1]}")
    print(f"[Assistant]: {degraded_res.answer}")


if __name__ == "__main__":
    main()
