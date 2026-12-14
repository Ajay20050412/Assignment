import httpx

from hw_assistant.agent import HardwareQAAgent
from hw_assistant.capabilities import discover_capabilities
from hw_assistant.config import Settings
from hw_assistant.llm_client import OllamaToolClient
from tests.conftest import MockLinuxRunner


def test_multiturn_conversation_and_cached_followup_resolution(full_capabilities):
    runner = MockLinuxRunner(allow_dmidecode=True, has_nvidia=True)
    settings = Settings(llm_provider="deterministic", offline_only=True)
    agent = HardwareQAAgent(settings=settings, capabilities=full_capabilities, runner=runner)

    # Turn 1: RAM upgrade question -> invokes get_memory_topology
    turn1 = agent.ask("Can I upgrade my RAM, and by how much?")
    assert turn1.tools_invoked == ["get_memory_topology"]
    assert "16.0 GB" in turn1.answer
    assert "1 of 2 slots" in turn1.answer
    assert "64 GB" in turn1.answer
    assert "48.0 GB" in turn1.answer

    # Turn 2: Follow-up on RAM -> resolved from cached hardware JSON without re-running tools
    turn2 = agent.ask("How many free RAM slots did you see?")
    assert turn2.tools_invoked == []
    assert "get_memory_topology" in turn2.cache_hits
    assert "1 free slot" in turn2.answer

    # Turn 3: "and what about the GPU?" -> checks cache, misses GPU, invokes get_gpu_info
    turn3 = agent.ask("and what about the GPU?")
    assert turn3.tools_invoked == ["get_gpu_info"]
    assert "RTX 4060" in turn3.answer
    assert "Iris Xe" in turn3.answer

    # Verify session memory holds both conversation history and cached hardware JSON blobs
    assert len(agent.memory.turns) == 6
    cached = agent.memory.all_cached_blobs()
    assert "get_memory_topology" in cached
    assert "get_gpu_info" in cached


def test_anti_hallucination_when_dmidecode_missing_or_query_unsupported():
    available = {
        "lsblk": "/usr/bin/lsblk",
        "lscpu": "/usr/bin/lscpu",
        "lspci": "/usr/bin/lspci",
        "free": "/usr/bin/free",
        "dmidecode": None,
        "inxi": None,
        "nvidia-smi": None,
        "sudo": None,
        "jc": None,
    }
    caps = discover_capabilities(
        which_fn=lambda n: available.get(n),
        path_exists_fn=lambda p: p in ("/proc/meminfo", "/proc/cpuinfo"),
        is_root=False,
    )
    runner = MockLinuxRunner(allow_dmidecode=False, has_nvidia=False)
    agent = HardwareQAAgent(
        settings=Settings(llm_provider="deterministic", offline_only=True),
        capabilities=caps,
        runner=runner,
    )

    ram_res = agent.ask("Can I upgrade my RAM and what is the max supported capacity?")
    assert "16.0 GB" in ram_res.answer
    assert "I cannot determine this hardware detail from system data" in ram_res.answer
    assert "dmidecode" in ram_res.answer

    # Unsupported hardware aspect (battery cycle count) must NOT be fabricated
    battery_res = agent.ask("What is my laptop battery wear level and cycle count?")
    assert "I cannot determine this hardware detail from system data" in battery_res.answer


def test_ollama_local_tool_calling_integration(monkeypatch, full_capabilities):
    """Verify full Ollama Qwen2.5-7B tool-calling loop with strict offline execution."""
    call_num = 0

    def fake_post(url, json=None, timeout=None):
        nonlocal call_num
        call_num += 1
        assert url == "http://localhost:11434/api/chat"
        assert json["model"] == "qwen2.5:7b"
        if call_num == 1:
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "get_cpu_info", "arguments": {}}}
                        ],
                    }
                },
            )
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "message": {
                    "role": "assistant",
                    "content": "Your CPU is 13th Gen Intel Core i7-13700H with 8 physical cores and 16 threads.",
                }
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    runner = MockLinuxRunner()
    settings = Settings(llm_provider="ollama", ollama_model="qwen2.5:7b", offline_only=True)
    agent = HardwareQAAgent(settings=settings, capabilities=full_capabilities, runner=runner)

    res = agent.ask("What CPU model do I have?")
    assert res.tools_invoked == ["get_cpu_info"]
    assert "i7-13700H" in res.answer
    assert "ollama:qwen2.5:7b" in res.provider
