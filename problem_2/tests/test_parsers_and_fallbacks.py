from hw_assistant.capabilities import DynamicToolRegistry, discover_capabilities
from hw_assistant.config import Settings
from hw_assistant.executor import SafeCommandExecutor
from hw_assistant.parsers import (
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lsblk,
    parse_lscpu,
    parse_lspci_gpu,
    parse_nvidia_smi,
    parse_proc_meminfo,
)
from hw_assistant.tools import TOOL_SPECS, ToolDispatcher
from tests.conftest import (
    MockLinuxRunner,
    SAMPLE_DMIDECODE_MEMORY,
    SAMPLE_FREE_BYTES,
    SAMPLE_LSBLK_JSON,
    SAMPLE_LSCPU,
    SAMPLE_LSPCI,
    SAMPLE_NVIDIA_SMI,
    SAMPLE_PROC_MEMINFO,
)


def test_structured_parsers_normalize_cli_outputs():
    mem = parse_dmidecode_memory(SAMPLE_DMIDECODE_MEMORY, include_empty_slots=True)
    assert mem["maximum_capacity"] == "64 GB"
    assert mem["maximum_capacity_gb"] == 64.0
    assert mem["total_slots"] == 2
    assert mem["used_slots"] == 1
    assert mem["free_slots"] == 1
    assert mem["installed_total_gb"] == 16.0
    assert mem["upgrade_headroom_gb"] == 48.0
    assert mem["installed_modules"] == ["16 GB"]

    cpu = parse_lscpu(SAMPLE_LSCPU)
    assert cpu["architecture"] == "x86_64"
    assert cpu["physical_cores"] == 8
    assert cpu["logical_cpus"] == 16
    assert "i7-13700H" in cpu["model_name"]

    blk = parse_lsblk(SAMPLE_LSBLK_JSON)
    assert blk["disk_count"] == 2
    by_name = {d["name"]: d for d in blk["disks"]}
    assert by_name["nvme0n1"]["media_class"] == "NVMe SSD"
    assert by_name["sda"]["media_class"] == "HDD"

    gpus = parse_lspci_gpu(SAMPLE_LSPCI)
    assert len(gpus) == 2
    assert gpus[0]["vendor"] == "Intel"
    assert gpus[1]["vendor"] == "NVIDIA"

    nv = parse_nvidia_smi(SAMPLE_NVIDIA_SMI)
    assert nv[0]["memory_total_mb"] == 8188
    assert nv[0]["temperature_c"] == 46

    free_mem = parse_free_bytes(SAMPLE_FREE_BYTES)
    assert free_mem["total_gb"] == 16.0

    proc_mem = parse_proc_meminfo(SAMPLE_PROC_MEMINFO)
    assert proc_mem["total_gb"] == 16.0


def test_non_root_fallback_when_dmidecode_unavailable():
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
        path_exists_fn=lambda p: p in ("/proc/meminfo", "/proc/cpuinfo", "/sys/class/dmi/id"),
        is_root=False,
    )
    runner = MockLinuxRunner(allow_dmidecode=False, has_nvidia=False)
    registry = DynamicToolRegistry(caps, TOOL_SPECS)
    executor = SafeCommandExecutor(Settings(), caps, runner=runner)
    dispatcher = ToolDispatcher(registry, executor)

    result = dispatcher.execute("get_memory_topology", {"include_empty_slots": True})
    assert result["partial_data"] is True
    assert "dmidecode" in result["missing_tools"]
    assert result["data"]["installed_total_gb"] == 16.0
    assert result["data"]["maximum_capacity"] is None
    assert result["data"]["total_slots"] is None
