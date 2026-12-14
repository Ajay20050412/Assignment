"""Strategy B: Scoped root IPC helper daemon exposing allow-listed read-only DMI endpoints."""

import argparse
import json
import os
import shutil
import socket
import subprocess
from typing import Any


ALLOWED_DMI_TYPES = frozenset({"memory", "baseboard", "bios", "system"})


def handle_ipc_request(raw_line: str) -> dict[str, Any]:
    """
    Dispatch a single IPC JSON request strictly enforcing method & DMI type allow-lists.
    """
    try:
        req = json.loads(raw_line)
    except json.JSONDecodeError:
        return {"ok": False, "error": "Invalid JSON request"}

    if req.get("method") != "GetDmiInfo":
        return {"ok": False, "error": f"Unsupported method: {req.get('method')!r}"}

    dmi_type = req.get("dmi_type")
    if dmi_type not in ALLOWED_DMI_TYPES:
        return {"ok": False, "error": f"DMI type not allow-listed: {dmi_type!r}"}

    dmidecode_bin = shutil.which("dmidecode") or "/usr/sbin/dmidecode"
    try:
        proc = subprocess.run(
            [dmidecode_bin, "-t", dmi_type],
            shell=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": proc.stderr.strip() or "dmidecode failed"}
        return {"ok": True, "stdout": proc.stdout}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def serve_unix_socket(socket_path: str) -> None:
    """Run local Unix Domain Socket server for Strategy B privileged DMI queries."""
    if not hasattr(socket, "AF_UNIX"):
        raise RuntimeError("Unix Domain Sockets are supported only on Unix/Linux hosts")

    os.makedirs(os.path.dirname(socket_path), exist_ok=True)
    if os.path.exists(socket_path):
        os.unlink(socket_path)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(socket_path)
        os.chmod(socket_path, 0o660)
        server.listen(16)
        while True:
            conn, _ = server.accept()
            with conn:
                data = conn.recv(4096).decode("utf-8", errors="replace").strip()
                response = handle_ipc_request(data)
                conn.sendall((json.dumps(response) + "\n").encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HW Assistant Privileged DMI Helper Daemon")
    parser.add_argument("--socket", default="/run/hw-assistant/daemon.sock")
    args = parser.parse_args()
    serve_unix_socket(args.socket)
