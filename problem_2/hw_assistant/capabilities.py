"""Startup system capability discovery (shutil.which) and dynamic tool registry."""

from dataclasses import dataclass, field
import os
import platform
import shutil
from typing import Any, Callable


DISCOVERED_BINARIES = (
    "lsblk",
    "dmidecode",
    "lscpu",
    "inxi",
    "lspci",
    "free",
    "nvidia-smi",
    "sudo",
    "jc",
)

UNPRIVILEGED_SYSFS_PATHS = (
    "/proc/meminfo",
    "/proc/cpuinfo",
    "/sys/class/dmi/id",
    "/sys/block",
)


@dataclass
class CapabilityReport:
    """Snapshot of available hardware CLI tools and kernel interfaces discovered at startup."""

    binaries: dict[str, str | None] = field(default_factory=dict)
    readable_paths: dict[str, bool] = field(default_factory=dict)
    is_root: bool = False
    os_platform: str = "linux"
    windows_cim_available: bool = False
    powershell_path: str | None = None

    def has_binary(self, name: str) -> bool:
        return bool(self.binaries.get(name))

    def missing_binaries(self) -> list[str]:
        return [name for name, path in self.binaries.items() if not path]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "os_platform": self.os_platform,
            "windows_cim_available": self.windows_cim_available,
            "is_root": self.is_root,
            "available_binaries": {k: v for k, v in self.binaries.items() if v},
            "missing_binaries": self.missing_binaries(),
            "readable_kernel_interfaces": {k: v for k, v in self.readable_paths.items() if v},
        }


def discover_capabilities(
    which_fn: Callable[[str], str | None] = shutil.which,
    path_exists_fn: Callable[[str], bool] = os.path.exists,
    is_root: bool | None = None,
    platform_name: str | None = None,
) -> CapabilityReport:
    """
    Run fast startup capability discovery via `shutil.which()` and sysfs/procfs checks.

    On real Windows hosts (when `which_fn` is the default `shutil.which` or `platform_name='windows'`),
    also enables the read-only allow-listed Windows CIM backend (`Get-CimInstance`) so hardware
    inspection works natively without Linux binaries.
    """
    if is_root is None:
        geteuid = getattr(os, "geteuid", None)
        is_root = bool(geteuid() == 0) if callable(geteuid) else False

    binaries = {name: which_fn(name) for name in DISCOVERED_BINARIES}
    readable_paths = {path: bool(path_exists_fn(path)) for path in UNPRIVILEGED_SYSFS_PATHS}

    detected_platform = (platform_name or platform.system()).lower()
    enable_win_probe = (platform_name == "windows") or (
        platform_name is None and which_fn is shutil.which and detected_platform == "windows"
    )
    ps_path = (which_fn("powershell.exe") or which_fn("powershell")) if enable_win_probe else None
    win_cim = bool(enable_win_probe and ps_path)

    return CapabilityReport(
        binaries=binaries,
        readable_paths=readable_paths,
        is_root=is_root,
        os_platform=detected_platform,
        windows_cim_available=win_cim,
        powershell_path=ps_path,
    )


@dataclass
class RegisteredTool:
    """Metadata and JSON function schema for an active allow-listed hardware tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    required_binaries: tuple[str, ...]
    fallback_interfaces: tuple[str, ...] = ()
    requires_privilege_for_full_detail: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        """Return OpenAI / Ollama tool-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class DynamicToolRegistry:
    """
    Registers only tools supported by the host environment's discovered binaries or
    kernel interfaces, and generates context warnings for missing utilities (e.g., dmidecode).
    """

    def __init__(self, capabilities: CapabilityReport, tool_specs: list[RegisteredTool]) -> None:
        self.capabilities = capabilities
        self.available_tools: dict[str, RegisteredTool] = {}
        self.unavailable_tools: dict[str, list[str]] = {}
        self.degraded_tools: dict[str, str] = {}

        for spec in tool_specs:
            has_primary = all(capabilities.has_binary(b) for b in spec.required_binaries)
            has_win_cim = capabilities.windows_cim_available and "windows_cim" in spec.fallback_interfaces
            has_fallback = any(
                capabilities.readable_paths.get(p, False) or capabilities.has_binary(p)
                for p in spec.fallback_interfaces
                if p != "windows_cim"
            )
            if has_primary or has_win_cim:
                self.available_tools[spec.name] = spec
            elif has_fallback:
                # Register with explicit degradation notice when e.g. dmidecode is absent
                self.available_tools[spec.name] = spec
                missing = [b for b in spec.required_binaries if not capabilities.has_binary(b)]
                self.degraded_tools[spec.name] = (
                    f"Missing primary binary ({', '.join(missing)}); using unprivileged fallback only."
                )
            else:
                missing = [b for b in spec.required_binaries if not capabilities.has_binary(b)]
                self.unavailable_tools[spec.name] = missing

    def is_registered(self, tool_name: str) -> bool:
        return tool_name in self.available_tools

    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self.available_tools.values()]

    def build_context_notice(self) -> str:
        """Build system-prompt capability guidance so the LLM never invokes missing tools."""
        lines = [
            "Available registered tools: "
            + (", ".join(sorted(self.available_tools)) or "none"),
        ]
        if self.capabilities.windows_cim_available:
            lines.append(
                "Backend: Windows CIM (allow-listed read-only Get-CimInstance queries via shell=False)."
            )
        if self.unavailable_tools:
            details = [
                f"{name} (missing: {', '.join(bins)})"
                for name, bins in sorted(self.unavailable_tools.items())
            ]
            lines.append(
                "Unavailable tools (DO NOT invoke): " + "; ".join(details) + "."
            )
        if self.degraded_tools:
            lines.append(
                "Degraded tools: "
                + "; ".join(f"{name}: {msg}" for name, msg in sorted(self.degraded_tools.items()))
            )
        if not self.capabilities.has_binary("dmidecode") and not self.capabilities.windows_cim_available:
            lines.append(
                "Note: `dmidecode` is NOT installed on this system. Do not attempt to invoke dmidecode; "
                "physical RAM slot count and maximum motherboard RAM capacity may be unavailable."
            )
        return "\n".join(lines)
