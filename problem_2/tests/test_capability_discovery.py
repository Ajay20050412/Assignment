from hw_assistant.capabilities import DynamicToolRegistry, discover_capabilities
from hw_assistant.tools import TOOL_SPECS


def test_startup_capability_discovery_and_dynamic_tool_registry():
    # Simulate Linux distro where dmidecode and inxi are NOT installed, and no fallback for inxi
    available = {
        "lsblk": "/usr/bin/lsblk",
        "lscpu": "/usr/bin/lscpu",
        "lspci": "/usr/bin/lspci",
        "free": "/usr/bin/free",
        "dmidecode": None,
        "inxi": None,
        "nvidia-smi": None,
        "sudo": "/usr/bin/sudo",
        "jc": None,
    }
    caps = discover_capabilities(
        which_fn=lambda name: available.get(name),
        path_exists_fn=lambda p: p in ("/proc/meminfo", "/proc/cpuinfo", "/sys/block"),
        is_root=False,
    )

    assert caps.has_binary("lsblk") is True
    assert caps.has_binary("lscpu") is True
    assert caps.has_binary("lspci") is True
    assert caps.has_binary("dmidecode") is False
    assert "dmidecode" in caps.missing_binaries()

    registry = DynamicToolRegistry(caps, TOOL_SPECS)

    # inxi is missing with no fallback -> get_hardware_overview must NOT be registered
    assert registry.is_registered("get_hardware_overview") is False
    schema_names = {s["function"]["name"] for s in registry.get_schemas()}
    assert "get_hardware_overview" not in schema_names
    assert "get_cpu_info" in schema_names
    assert "get_block_devices" in schema_names

    # Context notice explicitly informs the LLM not to invoke dmidecode or unavailable tools
    notice = registry.build_context_notice()
    assert "dmidecode" in notice
    assert "DO NOT invoke" in notice
    assert "get_hardware_overview" in notice
