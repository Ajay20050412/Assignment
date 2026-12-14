"""Safe allow-listed command execution engine (shell=False, fixed args, privilege strategies)."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
from typing import Any, Protocol

from hw_assistant.capabilities import CapabilityReport
from hw_assistant.config import Settings


class SecurityViolationError(ValueError):
    """Raised when a tool call violates allow-list, parameter, or shell safety policies."""


_SHELL_META_RE = re.compile(r"[;&|`$><\n\r]")
_DEVICE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,32}$")

# Strictly allow-listed command mappings. Never construct commands from LLM shell strings.
ALLOW_LISTED_COMMANDS: dict[str, list[str]] = {
    "lscpu": ["lscpu"],
    "lsblk": ["lsblk", "-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN"],
    "free": ["free", "-b"],
    "dmidecode_memory": ["dmidecode", "-t", "memory"],
    "dmidecode_baseboard": ["dmidecode", "-t", "baseboard"],
    "lspci": ["lspci"],
    "nvidia_smi": [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
        "--format=csv,noheader,nounits",
    ],
    "inxi": ["inxi", "-b", "-c", "0"],
}


@dataclass
class CommandResult:
    """Result of executing an allow-listed binary or privileged daemon request."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    used_privilege_strategy: str = "unprivileged"


class CommandRunner(Protocol):
    """Abstraction allowing real OS execution on Linux and deterministic snapshots in tests."""

    def run(self, command_id: str, argv: list[str], timeout: float) -> CommandResult:
        """Execute validated command argv safely."""

    def read_file(self, path: str) -> str | None:
        """Read an allow-listed kernel file under /proc or /sys."""


class SubprocessRunner:
    """Production Linux runner executing fixed binary paths with shell=False."""

    def __init__(self, capabilities: CapabilityReport) -> None:
        self.capabilities = capabilities

    def run(self, command_id: str, argv: list[str], timeout: float) -> CommandResult:
        binary = argv[0]
        resolved = self.capabilities.binaries.get(binary) or binary
        fixed_argv = [resolved, *argv[1:]]
        try:
            proc = subprocess.run(
                fixed_argv,
                shell=False,  # Strict prevention of /bin/sh injection
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return CommandResult(
                ok=(proc.returncode == 0),
                stdout=proc.stdout,
                stderr=proc.stderr,
                returncode=proc.returncode,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                ok=False,
                stderr=f"Command '{command_id}' timed out after {timeout}s",
                returncode=124,
            )
        except OSError as exc:
            return CommandResult(ok=False, stderr=str(exc), returncode=127)

    def read_file(self, path: str) -> str | None:
        if not (path.startswith("/proc/") or path.startswith("/sys/")):
            raise SecurityViolationError(f"File read restricted to /proc and /sys: {path}")
        try:
            return Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None


def validate_tool_call_safety(
    tool_name: str,
    kwargs: dict[str, Any],
    allowed_tool_names: set[str],
) -> None:
    """
    Enforce strict security policies before any system inspection runs:
      - Reject arbitrary shell strings or unknown tool names
      - Reject shell metacharacters in any argument value
      - Validate scalar arguments against strict regexes
    """
    if not isinstance(tool_name, str) or _SHELL_META_RE.search(tool_name):
        raise SecurityViolationError(f"Unsafe or malformed tool name rejected: {tool_name!r}")

    if tool_name not in allowed_tool_names:
        raise SecurityViolationError(
            f"Unauthorized tool '{tool_name}' rejected by allow-list policy"
        )

    if not isinstance(kwargs, dict):
        raise SecurityViolationError("Tool arguments must be a JSON object")

    for key, val in kwargs.items():
        if isinstance(val, str) and _SHELL_META_RE.search(val):
            raise SecurityViolationError(
                f"Shell metacharacter detected in argument '{key}': {val!r}"
            )

    if "device_name" in kwargs and kwargs["device_name"] is not None:
        dev = str(kwargs["device_name"])
        if not _DEVICE_NAME_RE.match(dev):
            raise SecurityViolationError(
                f"Invalid device_name '{dev}': must match ^[a-zA-Z0-9._-]{{1,32}}$"
            )

    if "include_empty_slots" in kwargs and not isinstance(kwargs["include_empty_slots"], bool):
        raise SecurityViolationError("include_empty_slots must be a boolean")


class SafeCommandExecutor:
    """Executes allow-listed Linux commands with privilege-escalation fallback hierarchy."""

    def __init__(
        self,
        settings: Settings,
        capabilities: CapabilityReport,
        runner: CommandRunner | None = None,
    ) -> None:
        self.settings = settings
        self.capabilities = capabilities
        self.runner: CommandRunner = runner or SubprocessRunner(capabilities)

    def run_allow_listed(self, command_id: str, extra_device: str | None = None) -> CommandResult:
        """Execute an allow-listed command ID from ALLOW_LISTED_COMMANDS."""
        if command_id not in ALLOW_LISTED_COMMANDS:
            raise SecurityViolationError(f"Command ID '{command_id}' is not in allow-list")

        argv = list(ALLOW_LISTED_COMMANDS[command_id])
        if extra_device is not None:
            if command_id != "lsblk":
                raise SecurityViolationError(f"Device argument not permitted for '{command_id}'")
            if not _DEVICE_NAME_RE.match(extra_device):
                raise SecurityViolationError(f"Invalid device name: {extra_device!r}")
            argv.append(f"/dev/{extra_device}")

        # Privileged path for dmidecode
        if command_id.startswith("dmidecode_"):
            return self._run_dmidecode(command_id, argv)

        return self.runner.run(command_id, argv, self.settings.command_timeout_seconds)

    def _run_dmidecode(self, command_id: str, argv: list[str]) -> CommandResult:
        mode = self.settings.privilege_mode

        # Strategy B: Background privilege helper daemon over Unix Domain Socket
        if mode in ("auto", "daemon") and hasattr(socket, "AF_UNIX"):
            sock_path = self.settings.daemon_socket_path
            if os.path.exists(sock_path):
                daemon_res = self._query_privilege_daemon(sock_path, argv[-1])
                if daemon_res.ok:
                    return daemon_res

        # Direct root execution if already root
        if self.capabilities.is_root:
            res = self.runner.run(command_id, argv, self.settings.command_timeout_seconds)
            res.used_privilege_strategy = "root"
            return res

        # Strategy A: Scoped non-interactive sudo (`/etc/sudoers.d/hw-assistant`)
        if mode in ("auto", "sudo") and self.capabilities.has_binary("sudo"):
            sudo_argv = ["sudo", "-n", *argv]
            res = self.runner.run(command_id, sudo_argv, self.settings.command_timeout_seconds)
            if res.ok:
                res.used_privilege_strategy = "scoped_sudo"
                return res

        # Attempt unprivileged direct call (useful in tests or permissive environments)
        res = self.runner.run(command_id, argv, self.settings.command_timeout_seconds)
        res.used_privilege_strategy = "direct" if res.ok else "permission_denied"
        return res

    def _query_privilege_daemon(self, sock_path: str, dmi_type: str) -> CommandResult:
        if dmi_type not in ("memory", "baseboard", "bios", "system"):
            raise SecurityViolationError(f"Disallowed DMI type: {dmi_type}")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(self.settings.command_timeout_seconds)
                client.connect(sock_path)
                req = json.dumps({"method": "GetDmiInfo", "dmi_type": dmi_type}).encode("utf-8") + b"\n"
                client.sendall(req)
                chunks: list[bytes] = []
                while True:
                    data = client.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                    if b"\n" in data:
                        break
            payload = json.loads(b"".join(chunks).decode("utf-8"))
            if payload.get("ok"):
                return CommandResult(
                    ok=True,
                    stdout=payload.get("stdout", ""),
                    used_privilege_strategy="privilege_daemon",
                )
            return CommandResult(ok=False, stderr=payload.get("error", "Daemon error"), returncode=1)
        except Exception as exc:
            return CommandResult(ok=False, stderr=str(exc), returncode=1)

    def read_kernel_interface(self, path: str) -> str | None:
        """Safely read an unprivileged /proc or /sys hardware file."""
        return self.runner.read_file(path)
