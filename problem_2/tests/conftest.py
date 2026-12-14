"""Shared realistic Linux hardware snapshot fixtures for Problem 2 tests and demo."""

import pytest

from hw_assistant.capabilities import CapabilityReport, discover_capabilities
from hw_assistant.executor import CommandResult


SAMPLE_LSCPU = """Architecture:                         x86_64
CPU op-mode(s):                       32-bit, 64-bit
Address sizes:                        39 bits physical, 48 bits virtual
Byte Order:                           Little Endian
CPU(s):                               16
On-line CPU(s) list:                  0-15
Vendor ID:                            GenuineIntel
Model name:                           13th Gen Intel(R) Core(TM) i7-13700H
Thread(s) per core:                   2
Core(s) per socket:                   8
Socket(s):                            1
CPU max MHz:                          5000.0000
L3 cache:                             24 MiB
Virtualization:                       VT-x
"""

SAMPLE_LSBLK_JSON = """{
  "blockdevices": [
    {
      "name": "nvme0n1",
      "size": "931.5G",
      "type": "disk",
      "mountpoint": null,
      "model": "Samsung SSD 980 PRO 1TB",
      "rota": false,
      "tran": "nvme",
      "children": [
        {"name": "nvme0n1p1", "size": "512M", "type": "part", "mountpoint": "/boot/efi", "model": null, "rota": false, "tran": "nvme"},
        {"name": "nvme0n1p2", "size": "931G", "type": "part", "mountpoint": "/", "model": null, "rota": false, "tran": "nvme"}
      ]
    },
    {
      "name": "sda",
      "size": "1.8T",
      "type": "disk",
      "mountpoint": null,
      "model": "ST2000LM015",
      "rota": true,
      "tran": "sata"
    }
  ]
}"""

SAMPLE_FREE_BYTES = """               total        used        free      shared  buff/cache   available
Mem:     17179869184  5368709120  6442450944   268435456  5368709120 11274289152
Swap:     8589934592           0  8589934592
"""

SAMPLE_DMIDECODE_MEMORY = """# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.5.0 present.

Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tError Correction Type: None
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tTotal Width: 64 bits
\tData Width: 64 bits
\tSize: 16 GB
\tForm Factor: SODIMM
\tLocator: DIMM A
\tType: DDR5
\tSpeed: 5200 MT/s
\tManufacturer: Crucial

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tTotal Width: Unknown
\tData Width: Unknown
\tSize: No Module Installed
\tForm Factor: Unknown
\tLocator: DIMM B
\tType: Unknown
\tSpeed: Unknown
"""

SAMPLE_DMIDECODE_BASEBOARD = """Handle 0x0002, DMI type 2, 15 bytes
Base Board Information
\tManufacturer: LENOVO
\tProduct Name: LNVNB161216
\tVersion: SDK0T76461 WIN
\tSerial Number: PF4DEMO99
"""

SAMPLE_LSPCI = """00:00.0 Host bridge: Intel Corporation Raptor Lake Host Bridge
00:02.0 VGA compatible controller: Intel Corporation Raptor Lake-P [Iris Xe Graphics] (rev 04)
01:00.0 3D controller: NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile] (rev a1)
00:14.3 Network controller: Intel Corporation Raptor Lake PCH CNVi WiFi
"""

SAMPLE_NVIDIA_SMI = """NVIDIA GeForce RTX 4060 Laptop GPU, 550.90.07, 8188, 742, 46"""

SAMPLE_INXI = """System: Host: thinkbook-linux Kernel: 6.8.0-45-generic arch: x86_64
CPU: 14-core (6-P/8-E) model: 13th Gen Intel Core i7-13700H
Memory: System RAM: total: 16 GiB available: 10.5 GiB
Graphics: Device-1: Intel Iris Xe Device-2: NVIDIA AD107M [GeForce RTX 4060]
"""

SAMPLE_PROC_MEMINFO = """MemTotal:       16777216 kB
MemFree:         6291456 kB
MemAvailable:   11010048 kB
SwapTotal:       8388608 kB
"""


class MockLinuxRunner:
    """Simulated Linux laptop command runner for deterministic tests and cross-platform demos."""

    def __init__(self, allow_dmidecode: bool = True, has_nvidia: bool = True) -> None:
        self.allow_dmidecode = allow_dmidecode
        self.has_nvidia = has_nvidia
        self.commands_executed: list[list[str]] = []

    def run(self, command_id: str, argv: list[str], timeout: float) -> CommandResult:
        self.commands_executed.append(list(argv))
        if command_id == "lscpu":
            return CommandResult(ok=True, stdout=SAMPLE_LSCPU)
        if command_id == "lsblk":
            return CommandResult(ok=True, stdout=SAMPLE_LSBLK_JSON)
        if command_id == "free":
            return CommandResult(ok=True, stdout=SAMPLE_FREE_BYTES)
        if command_id == "dmidecode_memory":
            if not self.allow_dmidecode:
                return CommandResult(ok=False, stderr="dmidecode: permission denied", returncode=1)
            return CommandResult(ok=True, stdout=SAMPLE_DMIDECODE_MEMORY)
        if command_id == "dmidecode_baseboard":
            if not self.allow_dmidecode:
                return CommandResult(ok=False, stderr="dmidecode: permission denied", returncode=1)
            return CommandResult(ok=True, stdout=SAMPLE_DMIDECODE_BASEBOARD)
        if command_id == "lspci":
            return CommandResult(ok=True, stdout=SAMPLE_LSPCI)
        if command_id == "nvidia_smi":
            if not self.has_nvidia:
                return CommandResult(ok=False, stderr="nvidia-smi not found", returncode=127)
            return CommandResult(ok=True, stdout=SAMPLE_NVIDIA_SMI)
        if command_id == "inxi":
            return CommandResult(ok=True, stdout=SAMPLE_INXI)
        return CommandResult(ok=False, stderr=f"Unknown command_id: {command_id}", returncode=1)

    def read_file(self, path: str) -> str | None:
        files = {
            "/proc/meminfo": SAMPLE_PROC_MEMINFO,
            "/proc/cpuinfo": "model name\t: 13th Gen Intel(R) Core(TM) i7-13700H\n" * 16,
            "/sys/class/dmi/id/board_vendor": "LENOVO\n",
            "/sys/class/dmi/id/board_name": "LNVNB161216\n",
            "/sys/class/dmi/id/bios_version": "KWCN44WW\n",
        }
        return files.get(path)


@pytest.fixture()
def full_capabilities() -> CapabilityReport:
    mapping = {
        "lsblk": "/usr/bin/lsblk",
        "dmidecode": "/usr/sbin/dmidecode",
        "lscpu": "/usr/bin/lscpu",
        "inxi": "/usr/bin/inxi",
        "lspci": "/usr/bin/lspci",
        "free": "/usr/bin/free",
        "nvidia-smi": "/usr/bin/nvidia-smi",
        "sudo": "/usr/bin/sudo",
        "jc": None,
    }
    return discover_capabilities(
        which_fn=lambda name: mapping.get(name),
        path_exists_fn=lambda path: path in ("/proc/meminfo", "/proc/cpuinfo", "/sys/class/dmi/id", "/sys/block"),
        is_root=False,
    )
