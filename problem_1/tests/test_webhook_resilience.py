import asyncio

import httpx
import pytest

from app.db.database import session_scope
from app.models.orm import Agent, Post, RoutingLog


@pytest.mark.asyncio
async def test_webhook_retries_exponential_backoff_and_circuit_breaker(test_env):
    _app, runtime, _ = test_env
    attempts = 0

    async def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        # Verify HMAC headers are attached on every outgoing request
        assert request.headers.get("X-Asama-Signature", "").startswith("sha256=")
        assert request.headers.get("X-Asama-Delivery-Id")
        if attempts < 3:
            return httpx.Response(500, json={"error": "temporary error"})
        return httpx.Response(200, json={"ok": True})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler))
    runtime.webhook_service.set_http_client(mock_client)

    with session_scope() as db:
        author = Agent(
            company_name="Swiggy",
            industry_category="Food",
            webhook_url="https://swiggy.example/hook",
            interest_manifesto="Food promos",
            webhook_secret="sec-a",
        )
        target = Agent(
            company_name="PhonePe",
            industry_category="Payments",
            webhook_url="https://phonepe.example/hook",
            interest_manifesto="Cashback promos",
            webhook_secret="sec-b",
        )
        db.add_all([author, target])
        db.flush()
        post = Post(author_agent_id=author.id, title="Offer", content="5% off")
        db.add(post)
        db.flush()
        log1 = RoutingLog(post_id=post.id, target_agent_id=target.id, vector_score=0.8, rerank_score=0.85, status="NOTIFIED")
        db.add(log1)
        db.flush()
        log1_id = log1.id
        target_id = target.id

    await runtime.webhook_service.deliver_single(log1_id)
    assert attempts == 3

    with session_scope() as db:
        refreshed = db.get(RoutingLog, log1_id)
        assert refreshed.status == "NOTIFIED"
        assert refreshed.delivery_attempts == 3

    # Now make target consistently fail so circuit breaker opens after threshold=2
    async def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    await mock_client.aclose()
    failing_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
    runtime.webhook_service.set_http_client(failing_client)

    with session_scope() as db:
        p = db.query(Post).first()
        log2 = RoutingLog(post_id=p.id, target_agent_id=target_id, vector_score=0.8, rerank_score=0.85, status="NOTIFIED")
        log3 = RoutingLog(post_id=p.id, target_agent_id=target_id, vector_score=0.8, rerank_score=0.85, status="NOTIFIED")
        log4 = RoutingLog(post_id=p.id, target_agent_id=target_id, vector_score=0.8, rerank_score=0.85, status="NOTIFIED")
        db.add_all([log2, log3, log4])
        db.flush()
        ids = [log2.id, log3.id, log4.id]

    await runtime.webhook_service.deliver_single(ids[0])
    await runtime.webhook_service.deliver_single(ids[1])
    assert runtime.webhook_service.circuit_breakers.snapshot()[target_id]["state"] == "OPEN"

    # Next request fails fast without hitting HTTP transport (0 attempts)
    await runtime.webhook_service.deliver_single(ids[2])
    with session_scope() as db:
        fast_failed = db.get(RoutingLog, ids[2])
        assert fast_failed.status == "FAILED"
        assert fast_failed.delivery_attempts == 0
        assert "Circuit breaker OPEN" in (fast_failed.last_error or "")

    # Wait past 0.2s recovery window and verify HALF_OPEN probe closes circuit
    await asyncio.sleep(0.25)
    await failing_client.aclose()
    ok_client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"ok": True})))
    runtime.webhook_service.set_http_client(ok_client)
    await runtime.webhook_service.deliver_single(ids[2])
    assert runtime.webhook_service.circuit_breakers.snapshot()[target_id]["state"] == "CLOSED"
    await ok_client.aclose()
