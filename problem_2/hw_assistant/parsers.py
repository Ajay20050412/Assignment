"""Deterministic parsers converting raw Linux CLI stdout into structured JSON."""

import json
import re
from typing import Any


def _try_jc_parse(parser_name: str, stdout: str) -> Any | None:
    """Optionally use `jc` (JSON Convert) library if installed in the environment."""
    try:
        import jc  # type: ignore[import-not-found]

        return jc.parse(parser_name, stdout)
    except Exception:
        return None


def _parse_size_to_gb(size_str: str) -> float | None:
    match = re.search(r"([\d.]+)\s*(TB|TiB|GB|GiB|MB|MiB|KB|KiB|B)?", size_str.strip(), re.I)
    if not match:
        return None
    val = float(match.group(1))
    unit = (match.group(2) or "GB").upper()
    factors = {
        "B": 1 / (1024**3),
        "KB": 1 / (1024**2),
        "KIB": 1 / (1024**2),
        "MB": 1 / 1024,
        "MIB": 1 / 1024,
        "GB": 1.0,
        "GIB": 1.0,
        "TB": 1024.0,
        "TIB": 1024.0,
    }
    return round(val * factors.get(unit, 1.0), 2)


def parse_lscpu(stdout: str) -> dict[str, Any]:
    """Parse `lscpu` output into normalized CPU metadata."""
    raw_fields: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            raw_fields[key.strip()] = val.strip()

    def _int_field(key: str) -> int | None:
        raw = raw_fields.get(key)
        if raw and raw.isdigit():
            return int(raw)
        return None

    cores_per_socket = _int_field("Core(s) per socket")
    sockets = _int_field("Socket(s)") or 1
    physical_cores = (cores_per_socket * sockets) if cores_per_socket else None

    return {
        "architecture": raw_fields.get("Architecture"),
        "model_name": raw_fields.get("Model name"),
        "vendor_id": raw_fields.get("Vendor ID"),
        "logical_cpus": _int_field("CPU(s)"),
        "physical_cores": physical_cores,
        "cores_per_socket": cores_per_socket,
        "threads_per_core": _int_field("Thread(s) per core"),
        "sockets": sockets,
        "cpu_max_mhz": raw_fields.get("CPU max MHz"),
        "l3_cache": raw_fields.get("L3 cache"),
        "virtualization": raw_fields.get("Virtualization"),
        "raw_fields": raw_fields,
    }


def parse_lsblk(stdout: str) -> dict[str, Any]:
    """Parse `lsblk -J` JSON output and classify NVMe/SATA SSD vs HDD drives."""
    data = json.loads(stdout)
    devices: list[dict[str, Any]] = []

    def _walk(nodes: list[dict[str, Any]]) -> None:
        for node in nodes:
            tran = (node.get("tran") or "").lower()
            rota = node.get("rota")
            is_rotational = bool(rota) if isinstance(rota, bool) else str(rota) in ("1", "true", "True")
            dev_type = node.get("type", "")
            media_class = None
            if dev_type == "disk":
                if tran == "nvme":
                    media_class = "NVMe SSD"
                elif is_rotational:
                    media_class = "HDD"
                else:
                    media_class = "SSD"

            devices.append(
                {
                    "name": node.get("name"),
                    "size": node.get("size"),
                    "type": dev_type,
                    "mountpoint": node.get("mountpoint"),
                    "model": (node.get("model") or "").strip() or None,
                    "transport": tran or None,
                    "rotational": is_rotational,
                    "media_class": media_class,
                }
            )
            if node.get("children"):
                _walk(node["children"])

    _walk(data.get("blockdevices", []))
    disks = [d for d in devices if d["type"] == "disk"]
    return {
        "disk_count": len(disks),
        "disks": disks,
        "all_block_devices": devices,
    }


def parse_free_bytes(stdout: str) -> dict[str, Any]:
    """Parse `free -b` memory summary into GB and bytes."""
    for line in stdout.splitlines():
        if line.lower().startswith("mem:"):
            parts = line.split()
            if len(parts) >= 4:
                total_b = int(parts[1])
                used_b = int(parts[2])
                free_b = int(parts[3])
                avail_b = int(parts[6]) if len(parts) >= 7 else free_b
                gib = 1024**3
                return {
                    "total_bytes": total_b,
                    "used_bytes": used_b,
                    "available_bytes": avail_b,
                    "total_gb": round(total_b / gib, 2),
                    "used_gb": round(used_b / gib, 2),
                    "available_gb": round(avail_b / gib, 2),
                }
    return {}


def parse_proc_meminfo(content: str) -> dict[str, Any]:
    """Parse unprivileged `/proc/meminfo` fallback output."""
    values_kb: dict[str, int] = {}
    for line in content.splitlines():
        match = re.match(r"^([A-Za-z0-9_()]+):\s+(\d+)\s*kB", line)
        if match:
            values_kb[match.group(1)] = int(match.group(2))
    total_kb = values_kb.get("MemTotal", 0)
    avail_kb = values_kb.get("MemAvailable", values_kb.get("MemFree", 0))
    swap_kb = values_kb.get("SwapTotal", 0)
    return {
        "total_gb": round(total_kb / (1024**2), 2),
        "available_gb": round(avail_kb / (1024**2), 2),
        "swap_total_gb": round(swap_kb / (1024**2), 2),
    }


def parse_dmidecode_memory(stdout: str, include_empty_slots: bool = True) -> dict[str, Any]:
    """Parse `dmidecode -t memory` SMBIOS blocks into structured RAM topology."""
    jc_parsed = _try_jc_parse("dmidecode", stdout)
    _ = jc_parsed  # Retained as optional helper; SMBIOS handle parser below guarantees schema

    max_cap_match = re.search(r"Maximum Capacity:\s*(.+)", stdout)
    max_cap_str = max_cap_match.group(1).strip() if max_cap_match else "Unknown"
    max_cap_gb = _parse_size_to_gb(max_cap_str) if max_cap_str != "Unknown" else None

    blocks = re.split(r"(?=^Handle\s+0x)", stdout, flags=re.MULTILINE)
    slots: list[dict[str, Any]] = []
    installed_sizes: list[str] = []
    installed_total_gb = 0.0

    for block in blocks:
        if "Memory Device" not in block or "Physical Memory Array" in block:
            continue
        size_m = re.search(r"^\s*Size:\s*(.+)$", block, re.M)
        if not size_m:
            continue
        size_val = size_m.group(1).strip()
        populated = "no module installed" not in size_val.lower()
        locator_m = re.search(r"^\s*Locator:\s*(.+)$", block, re.M)
        type_m = re.search(r"^\s*Type:\s*(.+)$", block, re.M)
        speed_m = re.search(r"^\s*(?:Configured Memory Speed|Speed):\s*(.+)$", block, re.M)
        mfg_m = re.search(r"^\s*Manufacturer:\s*(.+)$", block, re.M)

        slot_info = {
            "locator": locator_m.group(1).strip() if locator_m else "Unknown",
            "size": size_val,
            "populated": populated,
            "type": type_m.group(1).strip() if type_m else None,
            "speed": speed_m.group(1).strip() if speed_m else None,
            "manufacturer": mfg_m.group(1).strip() if mfg_m else None,
        }
        if populated:
            installed_sizes.append(size_val)
            gb = _parse_size_to_gb(size_val)
            if gb is not None:
                installed_total_gb += gb
        if populated or include_empty_slots:
            slots.append(slot_info)

    total_slots = len([b for b in blocks if "Memory Device" in b and "Physical Memory Array" not in b])
    used_slots = len(installed_sizes)
    free_slots = max(0, total_slots - used_slots)
    upgrade_headroom_gb = (
        round(max(0.0, max_cap_gb - installed_total_gb), 2)
        if max_cap_gb is not None
        else None
    )

    return {
        "maximum_capacity": max_cap_str,
        "maximum_capacity_gb": max_cap_gb,
        "installed_total_gb": round(installed_total_gb, 2),
        "upgrade_headroom_gb": upgrade_headroom_gb,
        "total_slots": total_slots,
        "used_slots": used_slots,
        "free_slots": free_slots,
        "installed_modules": installed_sizes,
        "slots": slots,
    }


def parse_dmidecode_baseboard(stdout: str) -> dict[str, Any]:
    """Parse `dmidecode -t baseboard` output."""
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    return {
        "manufacturer": fields.get("Manufacturer"),
        "product_name": fields.get("Product Name"),
        "version": fields.get("Version"),
        "serial_number": fields.get("Serial Number"),
    }


def parse_lspci_gpu(stdout: str) -> list[dict[str, Any]]:
    """Extract GPU / Display controller entries from `lspci`."""
    gpus: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        match = re.match(
            r"^([0-9a-fA-F:.]+)\s+(VGA compatible controller|3D controller|Display controller):\s+(.+)$",
            line.strip(),
        )
        if match:
            desc = match.group(3).strip()
            if re.search(r"\bnvidia\b", desc, re.I):
                vendor = "NVIDIA"
            elif re.search(r"\b(amd|ati|radeon)\b", desc, re.I):
                vendor = "AMD"
            elif re.search(r"\bintel\b", desc, re.I):
                vendor = "Intel"
            else:
                vendor = "Unknown"
            gpus.append(
                {
                    "pci_slot": match.group(1),
                    "controller_type": match.group(2),
                    "vendor": vendor,
                    "model": desc,
                }
            )
    return gpus


def parse_nvidia_smi(stdout: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    devices: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            devices.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total_mb": int(float(parts[2])),
                    "memory_used_mb": int(float(parts[3])),
                    "temperature_c": int(float(parts[4])),
                }
            )
    return devices


def parse_inxi(stdout: str) -> dict[str, Any]:
    """Parse `inxi -b` or `inxi -F` key-value lines into summary sections."""
    sections: dict[str, str] = {}
    for line in stdout.splitlines():
        clean = line.strip()
        if ":" in clean:
            k, v = clean.split(":", 1)
            sections[k.strip()] = v.strip()
    return {"sections": sections, "raw_lines": stdout.splitlines()}
