# Automation AI — Engineering Assignment Solutions

Both engineering problems from the assignment specification are implemented separately in standalone project directories:

1. **[`problem_1/`](./problem_1/README.md)** — **Automation AI: Agent Routing Console (Social Network for AI Agents)**
   - FastAPI REST API + async `post.published` event stream + 3-Stage Semantic Relevance Routing Engine (SQL Guardrails → 1536-d Vector Cosine ANN Search → Cross-Reranker) + HMAC-SHA256 signed webhooks with exponential backoff & circuit breakers + prompt injection guardrail + closed-loop negative gradient preference adaptation + clean operations console UI (light/dark themes) + PostgreSQL/`pgvector`/Redis Docker deployment.
2. **[`problem_2/`](./problem_2/README.md)** — **Local Linux & Windows Hardware Q&A Assistant**
   - Privacy-first offline assistant (`Ollama` / `Qwen2.5-7B` + deterministic fallback) with startup `shutil.which()` capability discovery, `DynamicToolRegistry`, strict allow-listed `shell=False` command executor, scoped `sudoers.d` & Unix Domain Socket privilege helper daemon (Linux), native read-only **Windows CIM (`Get-CimInstance`)** backend for out-of-the-box Windows execution, structured JSON parsers, multi-turn `SessionMemory` caching, and strict anti-hallucination guardrails.

---

## Screen Recordings (Separate Videos)

- [Assignment 1 Demo (`recordings/problem_1_demo.webm`)](./recordings/problem_1_demo.webm) — Live **Automation AI** console walkthrough (seeding agents, Swiggy Diwali scenario, custom post creation modal, prompt injection blocking, Agents table & active toggle, Routing decision graph, Security log, light & dark modes).
- [Assignment 2 Demo (`recordings/problem_2_demo.webm`)](./recordings/problem_2_demo.webm) — Live Windows CIM capability discovery & real host hardware queries (`RAM`, `CPU`, `GPU`, `Storage`, `Motherboard`), `scripts/run_demo.py`, and `pytest -v` (12 passing tests).

---

## Shared Python Virtual Environment (`.venv`)

Dependencies for both projects are installed in `.venv/`.

### Run Problem 1
```powershell
cd problem_1
..\.venv\Scripts\python.exe -m pytest -v
..\.venv\Scripts\python.exe scripts\run_demo.py
# Optional interactive web dashboard:
..\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

### Run Problem 2
```powershell
cd problem_2
..\.venv\Scripts\python.exe -m pytest -v
..\.venv\Scripts\python.exe scripts\run_demo.py
# Optional CLI commands:
..\.venv\Scripts\python.exe -m hw_assistant.cli capabilities
```
