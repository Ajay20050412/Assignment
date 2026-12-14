import json

from hw_assistant.capabilities import DynamicToolRegistry, discover_capabilities
from hw_assistant.tools import TOOL_SPECS
from hw_assistant.windows_backend import (
    parse_windows_board,
    parse_windows_cpu,
    parse_windows_disks,
    parse_windows_gpu,
    parse_windows_memory,
    parse_windows_overview,
)


def test_windows_capability_discovery_registers_all_tools():
    caps = discover_capabilities(
        which_fn=lambda name: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
        if name in ("powershell.exe", "powershell")
        else None,
        path_exists_fn=lambda _p: False,
        platform_name="windows",
    )
    assert caps.windows_cim_available is True
    reg = DynamicToolRegistry(caps, TOOL_SPECS)
    assert reg.is_registered("get_memory_topology") is True
    assert reg.is_registered("get_cpu_info") is True
    assert reg.is_registered("get_block_devices") is True
    assert reg.is_registered("get_gpu_info") is True
    assert reg.is_registered("get_system_board_info") is True
    assert reg.is_registered("get_hardware_overview") is True
    assert "Windows CIM" in reg.build_context_notice()
    assert "DO NOT invoke" not in reg.build_context_notice()


def test_windows_cim_parsers_match_linux_schema():
    mem_raw = json.dumps({
        "array": [{"MaxCapacityEx": 33554432, "MaxCapacity": 33554432, "MemoryDevices": 2}],
        "modules": [{"DeviceLocator": "ChannelA-DIMM0", "Capacity": 8589934592, "Speed": 2133, "ConfiguredClockSpeed": 2133, "SMBIOSMemoryType": 26, "Manufacturer": "Samsung"}],
        "os": {"TotalVisibleMemorySize": 8271868, "FreePhysicalMemory": 1048576},
    })
    mem = parse_windows_memory(mem_raw)
    assert mem["maximum_capacity"] == "32 GB"
    assert mem["installed_total_gb"] == 8.0
    assert mem["total_slots"] == 2
    assert mem["used_slots"] == 1
    assert mem["free_slots"] == 1
    assert mem["upgrade_headroom_gb"] == 24.0
    assert mem["slots"][0]["type"] == "DDR4"

    cpu_raw = json.dumps({
        "cpus": [{"Name": "Intel Core i5", "Manufacturer": "GenuineIntel", "Architecture": 9, "NumberOfCores": 4, "NumberOfLogicalProcessors": 8, "MaxClockSpeed": 2400, "L3CacheSize": 8192, "VirtualizationFirmwareEnabled": True}]
    })
    cpu = parse_windows_cpu(cpu_raw)
    assert cpu["architecture"] == "x86_64"
    assert cpu["physical_cores"] == 4
    assert cpu["logical_cpus"] == 8

    disk_raw = json.dumps({
        "disks": [{"Index": 0, "DeviceID": r"\\.\PHYSICALDRIVE0", "Model": "Samsung NVMe SSD", "Size": 512110190592, "InterfaceType": "SCSI", "MediaType": "Fixed hard disk media"}],
        "physical": [{"FriendlyName": "Samsung NVMe SSD", "MediaType": "SSD", "BusType": "NVMe", "Size": 512110190592}],
    })
    blk = parse_windows_disks(disk_raw)
    assert blk["disk_count"] == 1
    assert blk["disks"][0]["media_class"] == "NVMe SSD"

    gpu_raw = json.dumps({
        "gpus": [{"Name": "Intel(R) UHD Graphics 620", "AdapterCompatibility": "Intel Corporation", "DriverVersion": "31.0.101.2127", "AdapterRAM": 1073741824}]
    })
    gpu = parse_windows_gpu(gpu_raw)
    assert gpu["gpu_count"] == 1
    assert "UHD Graphics 620" in gpu["controllers"][0]["model"]

    board_raw = json.dumps({
        "board": {"Manufacturer": "Dell Inc.", "Product": "0ABC12", "Version": "A00"},
        "bios": {"SMBIOSBIOSVersion": "1.24.0"},
    })
    brd = parse_windows_board(board_raw)
    assert brd["manufacturer"] == "Dell Inc."
    assert brd["bios_version"] == "1.24.0"

    ov_raw = json.dumps({
        "system": {"Manufacturer": "Dell", "Model": "Latitude", "TotalPhysicalMemory": 8589934592},
        "os": {"Caption": "Windows 11", "OSArchitecture": "64-bit"},
    })
    ov = parse_windows_overview(ov_raw)
    assert "Dell Latitude" in ov["sections"]["System"]
