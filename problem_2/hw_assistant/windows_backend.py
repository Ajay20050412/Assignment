"""Allow-listed, read-only Windows CIM hardware inspection backend (shell=False, no user interpolation)."""

import json
import subprocess
from typing import Any

from hw_assistant.executor import CommandResult


_SMBIOS_MEM_TYPES = {
    20: "DDR",
    21: "DDR2",
    24: "DDR3",
    26: "DDR4",
    27: "LPDDR",
    28: "LPDDR2",
    29: "LPDDR3",
    30: "LPDDR4",
    34: "DDR5",
    35: "LPDDR5",
}

_WIN_ARCH = {
    0: "x86",
    5: "ARM",
    9: "x86_64",
    12: "ARM64",
}

# Fixed, static PowerShell read-only CIM queries. User input is never interpolated into these scripts.
WINDOWS_CIM_SCRIPTS: dict[str, str] = {
    "win_memory": (
        "$arr = @(Get-CimInstance Win32_PhysicalMemoryArray | Select-Object MaxCapacityEx,MaxCapacity,MemoryDevices); "
        "$mems = @(Get-CimInstance Win32_PhysicalMemory | Select-Object DeviceLocator,Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType,Manufacturer); "
        "$os = Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory; "
        "@{array=$arr;modules=$mems;os=$os} | ConvertTo-Json -Depth 4 -Compress"
    ),
    "win_cpu": (
        "$cpus = @(Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,Architecture,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L3CacheSize,VirtualizationFirmwareEnabled); "
        "@{cpus=$cpus} | ConvertTo-Json -Depth 4 -Compress"
    ),
    "win_disks": (
        "$disks = @(Get-CimInstance Win32_DiskDrive | Select-Object Index,DeviceID,Model,Size,InterfaceType,MediaType); "
        "@{disks=$disks;physical=@()} | ConvertTo-Json -Depth 4 -Compress"
    ),
    "win_gpu": (
        "$gpus = @(Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,DriverVersion,AdapterRAM,VideoProcessor); "
        "@{gpus=$gpus} | ConvertTo-Json -Depth 4 -Compress"
    ),
    "win_board": (
        "$board = Get-CimInstance Win32_BaseBoard | Select-Object -First 1 Manufacturer,Product,Version,SerialNumber; "
        "$bios = Get-CimInstance Win32_BIOS | Select-Object -First 1 Manufacturer,SMBIOSBIOSVersion; "
        "@{board=$board;bios=$bios} | ConvertTo-Json -Depth 4 -Compress"
    ),
    "win_overview": (
        "$cs = Get-CimInstance Win32_ComputerSystem | Select-Object -First 1 Manufacturer,Model,SystemType,TotalPhysicalMemory; "
        "$os = Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 Caption,Version,OSArchitecture; "
        "@{system=$cs;os=$os} | ConvertTo-Json -Depth 4 -Compress"
    ),
}


def run_windows_cim(query_id: str, powershell_path: str, timeout: float = 10.0) -> CommandResult:
    """Execute one static allow-listed Windows CIM query with shell=False."""
    script = WINDOWS_CIM_SCRIPTS.get(query_id)
    if script is None:
        return CommandResult(ok=False, stderr=f"Unauthorized Windows CIM query: {query_id}", returncode=1)
    try:
        proc = subprocess.run(
            [powershell_path, "-NoProfile", "-NonInteractive", "-Command", script],
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CommandResult(
            ok=(proc.returncode == 0),
            stdout=proc.stdout,
            stderr=proc.stderr,
            returncode=proc.returncode,
            used_privilege_strategy="windows_cim",
        )
    except subprocess.TimeoutExpired:
        return CommandResult(ok=False, stderr=f"Windows CIM query '{query_id}' timed out", returncode=124)
    except OSError as exc:
        return CommandResult(ok=False, stderr=str(exc), returncode=127)


def parse_windows_memory(stdout: str, include_empty_slots: bool = True) -> dict[str, Any]:
    """Normalize Windows CIM memory JSON into the same schema as parse_dmidecode_memory."""
    payload = json.loads(stdout)
    arrays = payload.get("array") or []
    modules = payload.get("modules") or []
    os_info = payload.get("os") or {}

    max_kb = 0
    total_slots = 0
    for arr in arrays:
        cap_val = arr.get("MaxCapacityEx") or arr.get("MaxCapacity") or 0
        max_kb += int(cap_val)
        total_slots += int(arr.get("MemoryDevices") or 0)

    max_cap_gb = round(max_kb / (1024**2), 2) if max_kb > 0 else None
    max_cap_str = f"{int(max_cap_gb)} GB" if max_cap_gb and max_cap_gb.is_integer() else (f"{max_cap_gb} GB" if max_cap_gb else "Unknown")

    installed_bytes = 0
    slots: list[dict[str, Any]] = []
    installed_modules: list[str] = []
    for mod in modules:
        cap_b = int(mod.get("Capacity") or 0)
        installed_bytes += cap_b
        gb = round(cap_b / (1024**3), 2)
        size_str = f"{int(gb)} GB" if gb.is_integer() else f"{gb} GB"
        mem_type = _SMBIOS_MEM_TYPES.get(int(mod.get("SMBIOSMemoryType") or 0), "Unknown")
        speed_mhz = mod.get("ConfiguredClockSpeed") or mod.get("Speed")
        installed_modules.append(size_str)
        slots.append(
            {
                "locator": mod.get("DeviceLocator") or "DIMM",
                "size": size_str,
                "populated": True,
                "type": mem_type,
                "speed": f"{speed_mhz} MT/s" if speed_mhz else None,
                "manufacturer": (mod.get("Manufacturer") or "").strip() or None,
            }
        )

    used_slots = len(modules)
    if total_slots < used_slots:
        total_slots = used_slots
    free_slots = max(0, total_slots - used_slots)
    if include_empty_slots:
        for i in range(free_slots):
            slots.append(
                {
                    "locator": f"Empty Slot #{i + 1}",
                    "size": "No Module Installed",
                    "populated": False,
                    "type": None,
                    "speed": None,
                    "manufacturer": None,
                }
            )

    installed_total_gb = round(installed_bytes / (1024**3), 2)
    upgrade_headroom_gb = round(max(0.0, max_cap_gb - installed_total_gb), 2) if max_cap_gb is not None else None

    vis_kb = int(os_info.get("TotalVisibleMemorySize") or 0)
    free_kb = int(os_info.get("FreePhysicalMemory") or 0)
    runtime_mem = (
        {
            "total_gb": round(vis_kb / (1024**2), 2),
            "available_gb": round(free_kb / (1024**2), 2),
            "used_gb": round(max(0, vis_kb - free_kb) / (1024**2), 2),
        }
        if vis_kb > 0
        else {}
    )

    return {
        "maximum_capacity": max_cap_str,
        "maximum_capacity_gb": max_cap_gb,
        "installed_total_gb": installed_total_gb,
        "upgrade_headroom_gb": upgrade_headroom_gb,
        "total_slots": total_slots,
        "used_slots": used_slots,
        "free_slots": free_slots,
        "installed_modules": installed_modules,
        "slots": slots,
        "runtime_memory": runtime_mem,
    }


def parse_windows_cpu(stdout: str) -> dict[str, Any]:
    """Normalize Windows Win32_Processor JSON into the same schema as parse_lscpu."""
    payload = json.loads(stdout)
    cpus = payload.get("cpus") or []
    if not cpus:
        return {}
    first = cpus[0]
    physical = sum(int(c.get("NumberOfCores") or 0) for c in cpus)
    logical = sum(int(c.get("NumberOfLogicalProcessors") or 0) for c in cpus)
    l3_kb = int(first.get("L3CacheSize") or 0)
    return {
        "architecture": _WIN_ARCH.get(int(first.get("Architecture") or -1), "Unknown"),
        "model_name": (first.get("Name") or "").strip() or None,
        "vendor_id": (first.get("Manufacturer") or "").strip() or None,
        "logical_cpus": logical or None,
        "physical_cores": physical or None,
        "cores_per_socket": int(first.get("NumberOfCores") or 0) or None,
        "sockets": len(cpus),
        "cpu_max_mhz": str(first.get("MaxClockSpeed")) if first.get("MaxClockSpeed") else None,
        "l3_cache": f"{round(l3_kb / 1024, 1)} MiB" if l3_kb > 0 else None,
        "virtualization": "Enabled" if first.get("VirtualizationFirmwareEnabled") else "Disabled",
    }


def parse_windows_disks(stdout: str, device_name: str | None = None) -> dict[str, Any]:
    """Normalize Windows disk CIM JSON into the same schema as parse_lsblk."""
    payload = json.loads(stdout)
    raw_disks = payload.get("disks") or []
    phys_list = payload.get("physical") or []
    phys_by_name = {(p.get("FriendlyName") or "").strip().lower(): p for p in phys_list}

    disks: list[dict[str, Any]] = []
    for d in raw_disks:
        model = (d.get("Model") or "").strip()
        size_b = int(d.get("Size") or 0)
        size_str = f"{round(size_b / (1024**3), 1)}G" if size_b > 0 else "Unknown"
        idx = d.get("Index")
        name = f"disk{idx}" if idx is not None else (d.get("DeviceID") or "disk")
        phys = phys_by_name.get(model.lower(), {})
        media_raw = str(phys.get("MediaType") or d.get("MediaType") or "")
        bus_raw = str(phys.get("BusType") or d.get("InterfaceType") or "").lower()
        if "nvme" in bus_raw or "nvme" in model.lower():
            media_class = "NVMe SSD"
        elif "ssd" in media_raw.lower() or "solid" in media_raw.lower() or "ssd" in model.lower():
            media_class = "SSD"
        elif "hdd" in media_raw.lower():
            media_class = "HDD"
        elif "fixed hard disk" in media_raw.lower():
            media_class = "Fixed Disk"
        else:
            media_class = media_raw or "Disk"

        entry = {
            "name": name,
            "size": size_str,
            "type": "disk",
            "mountpoint": None,
            "model": model or None,
            "transport": bus_raw or None,
            "rotational": media_class == "HDD",
            "media_class": media_class,
        }
        if device_name and device_name.lower() not in name.lower() and device_name.lower() not in model.lower():
            continue
        disks.append(entry)

    return {"disk_count": len(disks), "disks": disks, "all_block_devices": disks}


def parse_windows_gpu(stdout: str) -> dict[str, Any]:
    """Normalize Windows Win32_VideoController JSON into the same schema as get_gpu_info."""
    payload = json.loads(stdout)
    raw_gpus = payload.get("gpus") or []
    controllers: list[dict[str, Any]] = []
    for idx, g in enumerate(raw_gpus):
        name = (g.get("Name") or "Unknown GPU").strip()
        vendor = (g.get("AdapterCompatibility") or "").strip() or (
            "NVIDIA" if "nvidia" in name.lower() else ("AMD" if "amd" in name.lower() or "radeon" in name.lower() else ("Intel" if "intel" in name.lower() else "Unknown"))
        )
        ram_b = int(g.get("AdapterRAM") or 0)
        vram_note = f" [{round(ram_b / (1024**2))} MB VRAM, Driver {g.get('DriverVersion')}]" if ram_b > 0 and g.get("DriverVersion") else ""
        controllers.append(
            {
                "pci_slot": f"win-gpu-{idx}",
                "controller_type": "Display controller",
                "vendor": vendor,
                "model": f"{name}{vram_note}",
                "driver_version": g.get("DriverVersion"),
            }
        )
    return {"gpu_count": len(controllers), "controllers": controllers, "nvidia_telemetry": []}


def parse_windows_board(stdout: str) -> dict[str, Any]:
    """Normalize Windows Win32_BaseBoard + Win32_BIOS JSON."""
    payload = json.loads(stdout)
    board = payload.get("board") or {}
    bios = payload.get("bios") or {}
    return {
        "manufacturer": (board.get("Manufacturer") or "").strip() or None,
        "product_name": (board.get("Product") or "").strip() or None,
        "version": (board.get("Version") or "").strip() or None,
        "bios_version": (bios.get("SMBIOSBIOSVersion") or "").strip() or None,
    }


def parse_windows_overview(stdout: str) -> dict[str, Any]:
    """Normalize Windows ComputerSystem + OperatingSystem JSON."""
    payload = json.loads(stdout)
    cs = payload.get("system") or {}
    os_info = payload.get("os") or {}
    total_b = int(cs.get("TotalPhysicalMemory") or 0)
    sections = {
        "System": f"{cs.get('Manufacturer', '')} {cs.get('Model', '')}".strip(),
        "OS": f"{os_info.get('Caption', '')} ({os_info.get('OSArchitecture', '')})".strip(),
        "Memory": f"{round(total_b / (1024**3), 2)} GiB" if total_b > 0 else "Unknown",
    }
    return {"sections": sections, "raw_lines": [f"{k}: {v}" for k, v in sections.items()]}
