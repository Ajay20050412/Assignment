"""Allow-listed hardware tool definitions, fallback hierarchies, and safe dispatch."""

from typing import Any

from hw_assistant.capabilities import DynamicToolRegistry, RegisteredTool
from hw_assistant.executor import SafeCommandExecutor, validate_tool_call_safety
from hw_assistant.parsers import (
    parse_dmidecode_baseboard,
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_inxi,
    parse_lsblk,
    parse_lscpu,
    parse_lspci_gpu,
    parse_nvidia_smi,
    parse_proc_meminfo,
)
from hw_assistant.windows_backend import (
    parse_windows_board,
    parse_windows_cpu,
    parse_windows_disks,
    parse_windows_gpu,
    parse_windows_memory,
    parse_windows_overview,
    run_windows_cim,
)


TOOL_SPECS: list[RegisteredTool] = [
    RegisteredTool(
        name="get_memory_topology",
        description=(
            "Retrieves physical RAM details including installed capacity, total slots, "
            "available slots, speed, and maximum supported motherboard capacity."
        ),
        parameters={
            "type": "object",
            "properties": {
                "include_empty_slots": {
                    "type": "boolean",
                    "description": "Set to true to return details on unused memory slots.",
                }
            },
            "required": [],
        },
        required_binaries=("dmidecode",),
        fallback_interfaces=("/proc/meminfo", "free", "windows_cim"),
        requires_privilege_for_full_detail=True,
    ),
    RegisteredTool(
        name="get_cpu_info",
        description="Retrieves CPU architecture, model name, core/thread topology, clocks, and cache.",
        parameters={"type": "object", "properties": {}, "required": []},
        required_binaries=("lscpu",),
        fallback_interfaces=("/proc/cpuinfo", "windows_cim"),
    ),
    RegisteredTool(
        name="get_block_devices",
        description="Lists storage disks and partitions (NVMe/SATA SSD vs HDD, sizes, mountpoints, models).",
        parameters={
            "type": "object",
            "properties": {
                "device_name": {
                    "type": "string",
                    "description": "Optional block device name (e.g. 'nvme0n1' or 'sda').",
                }
            },
            "required": [],
        },
        required_binaries=("lsblk",),
        fallback_interfaces=("/sys/block", "windows_cim"),
    ),
    RegisteredTool(
        name="get_gpu_info",
        description="Retrieves GPU / display controller details via lspci and nvidia-smi (if present).",
        parameters={"type": "object", "properties": {}, "required": []},
        required_binaries=("lspci",),
        fallback_interfaces=("nvidia-smi", "windows_cim"),
    ),
    RegisteredTool(
        name="get_system_board_info",
        description="Retrieves motherboard vendor, model, and BIOS information.",
        parameters={"type": "object", "properties": {}, "required": []},
        required_binaries=("dmidecode",),
        fallback_interfaces=("/sys/class/dmi/id", "windows_cim"),
        requires_privilege_for_full_detail=True,
    ),
    RegisteredTool(
        name="get_hardware_overview",
        description="Retrieves concise overall Linux system summary via inxi.",
        parameters={"type": "object", "properties": {}, "required": []},
        required_binaries=("inxi",),
        fallback_interfaces=("windows_cim",),
    ),
]


class ToolDispatcher:
    """Validates tool calls against DynamicToolRegistry and executes allow-listed commands."""

    def __init__(self, registry: DynamicToolRegistry, executor: SafeCommandExecutor) -> None:
        self.registry = registry
        self.executor = executor

    def execute(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate safety/allow-list and execute the requested hardware inspection tool."""
        args = dict(arguments or {})
        allowed_names = set(self.registry.available_tools.keys())
        validate_tool_call_safety(tool_name, args, allowed_names)

        if tool_name == "get_memory_topology":
            return self._get_memory_topology(include_empty_slots=bool(args.get("include_empty_slots", True)))
        if tool_name == "get_cpu_info":
            return self._get_cpu_info()
        if tool_name == "get_block_devices":
            return self._get_block_devices(device_name=args.get("device_name"))
        if tool_name == "get_gpu_info":
            return self._get_gpu_info()
        if tool_name == "get_system_board_info":
            return self._get_system_board_info()
        if tool_name == "get_hardware_overview":
            return self._get_hardware_overview()

        raise ValueError(f"Unsupported tool: {tool_name}")

    def _run_win_fallback(self, query_id: str) -> str | None:
        caps = self.registry.capabilities
        if not (caps.windows_cim_available and caps.powershell_path):
            return None
        res = run_windows_cim(query_id, caps.powershell_path, timeout=self.executor.settings.command_timeout_seconds)
        return res.stdout if res.ok and res.stdout.strip() else None

    def _get_memory_topology(self, include_empty_slots: bool = True) -> dict[str, Any]:
        caps = self.registry.capabilities
        if not caps.has_binary("dmidecode") and caps.windows_cim_available:
            win_out = self._run_win_fallback("win_memory")
            if win_out:
                return {
                    "tool": "get_memory_topology",
                    "partial_data": False,
                    "privilege_strategy": "windows_cim",
                    "missing_tools": [],
                    "limitations": [],
                    "data": parse_windows_memory(win_out, include_empty_slots=include_empty_slots),
                }

        summary: dict[str, Any] = {}
        missing_tools: list[str] = []
        limitations: list[str] = []

        if caps.has_binary("free"):
            free_res = self.executor.run_allow_listed("free")
            if free_res.ok:
                summary["runtime_memory"] = parse_free_bytes(free_res.stdout)

        if "runtime_memory" not in summary:
            proc_mem = self.executor.read_kernel_interface("/proc/meminfo")
            if proc_mem:
                summary["runtime_memory"] = parse_proc_meminfo(proc_mem)

        dmi_data: dict[str, Any] | None = None
        privilege_strategy = "none"
        if caps.has_binary("dmidecode"):
            dmi_res = self.executor.run_allow_listed("dmidecode_memory")
            privilege_strategy = dmi_res.used_privilege_strategy
            if dmi_res.ok and dmi_res.stdout.strip():
                dmi_data = parse_dmidecode_memory(dmi_res.stdout, include_empty_slots=include_empty_slots)
            else:
                limitations.append(
                    "dmidecode failed or lacked root/sudo privileges; physical DIMM slots and "
                    "maximum motherboard capacity are unavailable."
                )
        else:
            missing_tools.append("dmidecode")
            limitations.append(
                "dmidecode is not installed; physical DIMM slots and maximum supported RAM capacity "
                "cannot be determined from /proc/meminfo alone."
            )

        if dmi_data is not None:
            return {
                "tool": "get_memory_topology",
                "partial_data": False,
                "privilege_strategy": privilege_strategy,
                "missing_tools": missing_tools,
                "limitations": limitations,
                "data": {**dmi_data, **summary},
            }

        return {
            "tool": "get_memory_topology",
            "partial_data": True,
            "privilege_strategy": privilege_strategy,
            "missing_tools": missing_tools,
            "limitations": limitations,
            "data": {
                "maximum_capacity": None,
                "maximum_capacity_gb": None,
                "total_slots": None,
                "used_slots": None,
                "free_slots": None,
                "installed_total_gb": summary.get("runtime_memory", {}).get("total_gb"),
                **summary,
            },
        }

    def _get_cpu_info(self) -> dict[str, Any]:
        if self.registry.capabilities.has_binary("lscpu"):
            res = self.executor.run_allow_listed("lscpu")
            if res.ok:
                return {
                    "tool": "get_cpu_info",
                    "partial_data": False,
                    "missing_tools": [],
                    "data": parse_lscpu(res.stdout),
                }

        win_out = self._run_win_fallback("win_cpu")
        if win_out:
            return {
                "tool": "get_cpu_info",
                "partial_data": False,
                "privilege_strategy": "windows_cim",
                "missing_tools": [],
                "data": parse_windows_cpu(win_out),
            }

        cpuinfo = self.executor.read_kernel_interface("/proc/cpuinfo")
        if cpuinfo:
            models = [l.split(":", 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith("model name")]
            return {
                "tool": "get_cpu_info",
                "partial_data": True,
                "missing_tools": ["lscpu"],
                "data": {
                    "model_name": models[0] if models else None,
                    "logical_cpus": len(models) if models else None,
                },
            }

        return {
            "tool": "get_cpu_info",
            "partial_data": True,
            "missing_tools": ["lscpu"],
            "data": {},
        }

    def _get_block_devices(self, device_name: str | None = None) -> dict[str, Any]:
        if self.registry.capabilities.has_binary("lsblk"):
            res = self.executor.run_allow_listed("lsblk", extra_device=device_name)
            if res.ok:
                return {
                    "tool": "get_block_devices",
                    "partial_data": False,
                    "missing_tools": [],
                    "data": parse_lsblk(res.stdout),
                }

        win_out = self._run_win_fallback("win_disks")
        if win_out:
            return {
                "tool": "get_block_devices",
                "partial_data": False,
                "privilege_strategy": "windows_cim",
                "missing_tools": [],
                "data": parse_windows_disks(win_out, device_name=device_name),
            }
        return {
            "tool": "get_block_devices",
            "partial_data": True,
            "missing_tools": ["lsblk"],
            "data": {},
        }

    def _get_gpu_info(self) -> dict[str, Any]:
        caps = self.registry.capabilities
        controllers: list[dict[str, Any]] = []
        nvidia_details: list[dict[str, Any]] = []
        missing: list[str] = []

        if caps.has_binary("lspci"):
            res = self.executor.run_allow_listed("lspci")
            if res.ok:
                controllers = parse_lspci_gpu(res.stdout)
        else:
            missing.append("lspci")

        if caps.has_binary("nvidia-smi"):
            nv_res = self.executor.run_allow_listed("nvidia_smi")
            if nv_res.ok:
                nvidia_details = parse_nvidia_smi(nv_res.stdout)

        if not controllers and not nvidia_details and caps.windows_cim_available:
            win_out = self._run_win_fallback("win_gpu")
            if win_out:
                return {
                    "tool": "get_gpu_info",
                    "partial_data": False,
                    "privilege_strategy": "windows_cim",
                    "missing_tools": [],
                    "data": parse_windows_gpu(win_out),
                }

        return {
            "tool": "get_gpu_info",
            "partial_data": bool(missing and not nvidia_details),
            "missing_tools": missing,
            "data": {
                "gpu_count": max(len(controllers), len(nvidia_details)),
                "controllers": controllers,
                "nvidia_telemetry": nvidia_details,
            },
        }

    def _get_system_board_info(self) -> dict[str, Any]:
        if self.registry.capabilities.has_binary("dmidecode"):
            res = self.executor.run_allow_listed("dmidecode_baseboard")
            if res.ok and res.stdout.strip():
                return {
                    "tool": "get_system_board_info",
                    "partial_data": False,
                    "missing_tools": [],
                    "data": parse_dmidecode_baseboard(res.stdout),
                }

        win_out = self._run_win_fallback("win_board")
        if win_out:
            return {
                "tool": "get_system_board_info",
                "partial_data": False,
                "privilege_strategy": "windows_cim",
                "missing_tools": [],
                "data": parse_windows_board(win_out),
            }

        # Non-root /sys/class/dmi/id fallback
        vendor = self.executor.read_kernel_interface("/sys/class/dmi/id/board_vendor")
        product = self.executor.read_kernel_interface("/sys/class/dmi/id/board_name")
        bios = self.executor.read_kernel_interface("/sys/class/dmi/id/bios_version")
        if any((vendor, product, bios)):
            return {
                "tool": "get_system_board_info",
                "partial_data": True,
                "missing_tools": ["dmidecode"],
                "data": {
                    "manufacturer": vendor.strip() if vendor else None,
                    "product_name": product.strip() if product else None,
                    "bios_version": bios.strip() if bios else None,
                },
            }

        return {
            "tool": "get_system_board_info",
            "partial_data": True,
            "missing_tools": ["dmidecode"],
            "data": {},
        }

    def _get_hardware_overview(self) -> dict[str, Any]:
        if self.registry.capabilities.has_binary("inxi"):
            res = self.executor.run_allow_listed("inxi")
            if res.ok:
                return {
                    "tool": "get_hardware_overview",
                    "partial_data": False,
                    "missing_tools": [],
                    "data": parse_inxi(res.stdout),
                }

        win_out = self._run_win_fallback("win_overview")
        if win_out:
            return {
                "tool": "get_hardware_overview",
                "partial_data": False,
                "privilege_strategy": "windows_cim",
                "missing_tools": [],
                "data": parse_windows_overview(win_out),
            }
        return {
            "tool": "get_hardware_overview",
            "partial_data": True,
            "missing_tools": ["inxi"],
            "data": {},
        }
