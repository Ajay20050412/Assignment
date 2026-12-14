# Asama.ai — Local Linux Hardware Q&A Assistant (Problem 2)

A privacy-first, deterministic tool-calling conversational assistant (CLI + multi-turn agent engine) that inspects a host Linux laptop's hardware specifications via allow-listed OS utilities (`lscpu`, `lsblk`, `dmidecode`, `lspci`, `nvidia-smi`, `free`, `inxi`, `/proc`, `/sys`) and answers natural-language hardware questions without hallucination.

---

## Architecture Overview

```
1. STARTUP CAPABILITY DISCOVERY
   └─► `shutil.which()` + `/proc`/`/sys` checks ─► DynamicToolRegistry (omits missing tools)
                                                              │
2. CONVERSATION STATE & MULTI-TURN CONTEXT                    ▼
   └─► `SessionMemory` (conversation history + cached hardware JSON blobs)
                                                              │
3. LLM ORCHESTRATION ENGINE (Offline-First)                   ▼
   └─► Ollama (`Qwen2.5-7B` / `Llama-3.2-3B`) or Cloud Fallback / Deterministic Local Reasoner
   └─► Checks cached hardware JSON first before invoking missing tools
                                                              │
4. SAFE ALLOW-LISTED EXECUTION & PRIVILEGE ISOLATION          ▼
   ├─► Rejects unknown tools, shell metacharacters, & arbitrary bash (`shell=False`)
   ├─► Strategy A: Scoped `/etc/sudoers.d/hw-assistant` (`NOPASSWD` read-only `dmidecode`)
   ├─► Strategy B: Root Unix Domain Socket helper daemon (`GetDmiInfo`)
   └─► Strategy C: Non-root fallback (`/proc/meminfo`, `/proc/cpuinfo`, `/sys/class/dmi/id`)
                                                              │
5. STRUCTURED PARSING & ANTI-HALLUCINATION SYNTHESIS          ▼
   └─► Normalizes CLI stdout to validated JSON (custom parsers + optional `jc`)
   └─► Strictly grounded response ("I cannot determine this hardware detail from system data")
```

---

## Project Structure

- `hw_assistant/config.py` — Pydantic Settings (Ollama `qwen2.5:7b` offline mode, optional OpenAI/Anthropic fallback, privilege mode, timeout).
- `hw_assistant/capabilities.py` — `discover_capabilities()` using `shutil.which()` and `DynamicToolRegistry` (informs agent context when tools like `dmidecode` are missing).
- `hw_assistant/executor.py` — Allow-list verification (`ALLOW_LISTED_COMMANDS`), strict regex/schema parameter validation, `shell=False` OS execution, and privilege escalation hierarchy.
- `hw_assistant/privilege_daemon.py` — Strategy B Unix Domain Socket privileged helper daemon exposing read-only `GetDmiInfo`.
- `hw_assistant/parsers.py` — Deterministic JSON parsers for `dmidecode -t memory`, `dmidecode -t baseboard`, `lscpu`, `lsblk -J`, `free -b`, `lspci`, `nvidia-smi`, `inxi`, `/proc/meminfo`, plus optional `jc` integration.
- `hw_assistant/tools.py` — OpenAI/Ollama tool schemas and non-root fallback logic.
- `hw_assistant/memory.py` — `SessionMemory` storing multi-turn history and cached hardware JSON blobs.
- `hw_assistant/llm_client.py` — `OllamaToolClient` (100% on-device), `CloudFallbackClient`, and `DeterministicLocalReasoner`.
- `hw_assistant/agent.py` — `HardwareQAAgent` orchestration loop with strict anti-hallucination system prompt.
- `hw_assistant/cli.py` — Typer + Rich CLI (`capabilities`, `ask`, `chat`).
- `config/hw-assistant.sudoers` & `config/hw-assistant-daemon.service` — Linux deployment configs for Strategy A (`sudoers.d`) and Strategy B (`systemd` IPC daemon).
- `scripts/run_demo.py` — End-to-end runnable demo showcasing capability discovery, multi-turn RAM/GPU caching, shell-injection blocking, and missing-`dmidecode` anti-hallucination behavior.
- `tests/` — Pytest suite covering capability discovery, allow-list & `shell=False` enforcement, parsers & fallbacks, multi-turn caching, anti-hallucination, and mocked Ollama tool calling.

---

## Quickstart

### 1. Run the automated test suite
```powershell
cd problem_2
..\.venv\Scripts\python.exe -m pytest -v
```

### 2. Run the end-to-end demonstration
```powershell
cd problem_2
..\.venv\Scripts\python.exe scripts\run_demo.py
```

### 3. Use the interactive CLI (Linux / Local Ollama)
```bash
# Inspect discovered host tools
python -m hw_assistant.cli capabilities

# Single question using local Qwen2.5-7B via Ollama (zero data leaves the laptop)
python -m hw_assistant.cli ask "Can I upgrade my RAM, and by how much?" --model qwen2.5:7b --offline

# Multi-turn interactive chat
python -m hw_assistant.cli chat --model qwen2.5:7b --offline
```
