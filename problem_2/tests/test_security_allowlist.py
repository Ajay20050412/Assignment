import json
import subprocess

import pytest

from hw_assistant.capabilities import DynamicToolRegistry
from hw_assistant.config import Settings
from hw_assistant.executor import SafeCommandExecutor, SecurityViolationError, SubprocessRunner, validate_tool_call_safety
from hw_assistant.privilege_daemon import handle_ipc_request
from hw_assistant.tools import TOOL_SPECS, ToolDispatcher


def test_rejects_shell_injection_unknown_tools_and_invalid_arguments(full_capabilities):
    allowed = {"get_memory_topology", "get_block_devices", "get_cpu_info"}

    # 1. Reject raw shell command string / arbitrary command
    with pytest.raises(SecurityViolationError):
        validate_tool_call_safety("run_command('dmidecode; rm -rf /')", {}, allowed)

    # 2. Reject unknown/unlisted tool name
    with pytest.raises(SecurityViolationError):
        validate_tool_call_safety("execute_arbitrary_bash", {}, allowed)

    # 3. Reject shell metacharacters in arguments
    with pytest.raises(SecurityViolationError):
        validate_tool_call_safety("get_block_devices", {"device_name": "nvme0n1; cat /etc/shadow"}, allowed)

    # 4. Reject path traversal in device_name
    with pytest.raises(SecurityViolationError):
        validate_tool_call_safety("get_block_devices", {"device_name": "../etc/passwd"}, allowed)

    # 5. Accept strict scalar inputs
    validate_tool_call_safety("get_block_devices", {"device_name": "nvme0n1"}, allowed)
    validate_tool_call_safety("get_memory_topology", {"include_empty_slots": False}, allowed)


def test_subprocess_runner_always_sets_shell_false(monkeypatch, full_capabilities):
    captured_calls = []

    def fake_run(argv, **kwargs):
        captured_calls.append((argv, kwargs))
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="Architecture: x86_64\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    runner = SubprocessRunner(full_capabilities)
    executor = SafeCommandExecutor(Settings(), full_capabilities, runner=runner)
    res = executor.run_allow_listed("lscpu")

    assert res.ok is True
    assert len(captured_calls) == 1
    argv, kwargs = captured_calls[0]
    assert argv == ["/usr/bin/lscpu"]
    assert kwargs["shell"] is False


def test_dispatcher_blocks_unregistered_tool(full_capabilities):
    # Remove inxi from capabilities so get_hardware_overview is unregistered
    full_capabilities.binaries["inxi"] = None
    registry = DynamicToolRegistry(full_capabilities, TOOL_SPECS)
    executor = SafeCommandExecutor(Settings(), full_capabilities)
    dispatcher = ToolDispatcher(registry, executor)

    with pytest.raises(SecurityViolationError):
        dispatcher.execute("get_hardware_overview", {})


def test_privilege_daemon_enforces_strict_method_and_dmi_allowlist():
    bad_method = handle_ipc_request(json.dumps({"method": "RunShell", "cmd": "id"}))
    assert bad_method["ok"] is False
    assert "Unsupported method" in bad_method["error"]

    bad_dmi = handle_ipc_request(json.dumps({"method": "GetDmiInfo", "dmi_type": "memory; rm -rf /"}))
    assert bad_dmi["ok"] is False
    assert "not allow-listed" in bad_dmi["error"]
