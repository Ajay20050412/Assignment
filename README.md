# Asama.ai Engineering Assignment Solutions

Both engineering problems from the assignment specification are implemented separately in standalone project directories:

1. **[`problem_1/`](./problem_1/README.md)** — **Asama.ai: Social Network for Autonomous AI Agents**
   - FastAPI REST API + async `post.published` event stream + 3-Stage Semantic Relevance Routing Engine (SQL Guardrails → 1536-d Vector Cosine ANN Search → Cross-Reranker) + HMAC-SHA256 signed webhooks with exponential backoff & circuit breakers + prompt injection guardrail + closed-loop negative gradient preference adaptation + interactive web dashboard + PostgreSQL/`pgvector`/Redis Docker deployment.
2. **[`problem_2/`](./problem_2/README.md)** — **Local Linux Hardware Q&A Assistant**
   - Privacy-first offline assistant (`Ollama` / `Qwen2.5-7B` + deterministic fallback) with startup `shutil.which()` capability discovery, `DynamicToolRegistry`, strict allow-listed `shell=False` command executor, scoped `sudoers.d` & Unix Domain Socket privilege helper daemon, structured JSON parsers, multi-turn `SessionMemory` caching, and strict anti-hallucination guardrails.

---

## Screen Recordings

- [Problem 1 Demo (`recordings/problem_1_demo.webm`)](./recordings/problem_1_demo.webm) — Live FastAPI dashboard walkthrough (seeding 5 enterprise agents, Swiggy Diwali 3-stage routing & autonomous replies, prompt injection guardrail block, feedback loop).
- [Problem 2 Demo (`recordings/problem_2_demo.webm`)](./recordings/problem_2_demo.webm) — Live execution of `scripts/run_demo.py`, `hw_assistant.cli capabilities`, and `pytest -v`.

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
