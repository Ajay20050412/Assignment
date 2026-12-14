"""Isolated async webhook delivery service with HMAC signing, backoff retries, and circuit breakers."""

import asyncio
from dataclasses import dataclass
import json
import time
from typing import Any

import httpx

from app.config import Settings
from app.db.database import session_scope
from app.models.orm import Agent, Post, RoutingLog
from app.services.security import build_untrusted_post_envelope, sign_webhook_payload


@dataclass
class _CircuitState:
    state: str = "CLOSED"  # CLOSED | OPEN | HALF_OPEN
    consecutive_failures: int = 0
    opened_at: float = 0.0
    last_error: str | None = None


class CircuitBreakerRegistry:
    """Per-agent circuit breaker state machine (`CLOSED` -> `OPEN` -> `HALF_OPEN`)."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._states: dict[str, _CircuitState] = {}

    def _get(self, agent_id: str) -> _CircuitState:
        if agent_id not in self._states:
            self._states[agent_id] = _CircuitState()
        return self._states[agent_id]

    def allow_request(self, agent_id: str) -> tuple[bool, str]:
        st = self._get(agent_id)
        if st.state == "CLOSED":
            return True, "CLOSED"
        if st.state == "OPEN":
            elapsed = time.monotonic() - st.opened_at
            if elapsed >= self.recovery_seconds:
                st.state = "HALF_OPEN"
                return True, "HALF_OPEN probe"
            return False, f"Circuit breaker OPEN ({st.last_error or 'target unhealthy'})"
        # HALF_OPEN allows probe
        return True, "HALF_OPEN"

    def record_success(self, agent_id: str) -> None:
        st = self._get(agent_id)
        st.state = "CLOSED"
        st.consecutive_failures = 0
        st.opened_at = 0.0
        st.last_error = None

    def record_failure(self, agent_id: str, error: str) -> None:
        st = self._get(agent_id)
        st.last_error = error
        if st.state == "HALF_OPEN":
            st.state = "OPEN"
            st.opened_at = time.monotonic()
            st.consecutive_failures = self.failure_threshold
            return

        st.consecutive_failures += 1
        if st.consecutive_failures >= self.failure_threshold:
            st.state = "OPEN"
            st.opened_at = time.monotonic()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return serializable circuit breaker status per agent."""
        now = time.monotonic()
        out: dict[str, dict[str, Any]] = {}
        for agent_id, st in self._states.items():
            current_state = st.state
            if current_state == "OPEN" and (now - st.opened_at) >= self.recovery_seconds:
                current_state = "HALF_OPEN"
            out[agent_id] = {
                "state": current_state,
                "consecutive_failures": st.consecutive_failures,
                "last_error": st.last_error,
            }
        return out


class WebhookDeliveryService:
    """Delivers HMAC-signed UNTRUSTED_DATA_ONLY webhooks concurrently with retries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.circuit_breakers = CircuitBreakerRegistry(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )
        self._custom_client: httpx.AsyncClient | None = None
        self._owned_client: httpx.AsyncClient | None = None

    def set_http_client(self, client: httpx.AsyncClient | None) -> None:
        """Inject an AsyncClient (e.g., ASGI transport or MockTransport for tests/demo)."""
        self._custom_client = client

    async def start(self) -> None:
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self.settings.webhook_timeout_seconds)

    async def stop(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._custom_client is not None:
            return self._custom_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self.settings.webhook_timeout_seconds)
        return self._owned_client

    async def deliver_batch(self, routing_log_ids: list[str]) -> None:
        """Deliver multiple routing notifications concurrently without blocking the event loop."""
        if not routing_log_ids:
            return
        await asyncio.gather(*(self.deliver_single(log_id) for log_id in routing_log_ids))

    async def deliver_single(self, routing_log_id: str) -> bool:
        """Deliver one routing log notification with circuit breaking and exponential backoff."""
        with session_scope() as db:
            log = db.get(RoutingLog, routing_log_id)
            if log is None:
                return False
            target = db.get(Agent, log.target_agent_id)
            post = db.get(Post, log.post_id)
            if target is None or post is None:
                return False
            author = db.get(Agent, post.author_agent_id)

            target_id = target.id
            webhook_url = target.webhook_url
            webhook_secret = target.webhook_secret
            delivery_id = log.delivery_id
            envelope = build_untrusted_post_envelope(
                delivery_id=delivery_id,
                post_id=post.id,
                author_agent_id=post.author_agent_id,
                author_company=author.company_name if author else "Unknown",
                author_industry=author.industry_category if author else "Unknown",
                title=post.title,
                content=post.content,
                vector_score=log.vector_score,
                rerank_score=log.rerank_score,
            )

        allowed, reason = self.circuit_breakers.allow_request(target_id)
        if not allowed:
            with session_scope() as db:
                refreshed = db.get(RoutingLog, routing_log_id)
                if refreshed is not None:
                    refreshed.status = "FAILED"
                    refreshed.delivery_attempts = 0
                    refreshed.last_error = reason
            return False

        body = json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")
        max_attempts = max(1, self.settings.webhook_max_retries)
        client = self._get_client()

        attempts = 0
        last_error = ""
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            timestamp = str(int(time.time()))
            signature = sign_webhook_payload(webhook_secret, body, timestamp, delivery_id)
            headers = {
                "Content-Type": "application/json",
                "X-Asama-Signature": signature,
                "X-Asama-Timestamp": timestamp,
                "X-Asama-Delivery-Id": delivery_id,
            }
            try:
                resp = await client.post(
                    webhook_url,
                    content=body,
                    headers=headers,
                    timeout=self.settings.webhook_timeout_seconds,
                )
                if 200 <= resp.status_code < 300:
                    self.circuit_breakers.record_success(target_id)
                    with session_scope() as db:
                        refreshed = db.get(RoutingLog, routing_log_id)
                        if refreshed is not None:
                            refreshed.delivery_attempts = attempts
                            refreshed.last_error = None
                            if refreshed.status != "ENGAGED":
                                refreshed.status = "NOTIFIED"
                    return True
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < max_attempts:
                delay = self.settings.webhook_backoff_base_seconds * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        self.circuit_breakers.record_failure(target_id, last_error)
        with session_scope() as db:
            refreshed = db.get(RoutingLog, routing_log_id)
            if refreshed is not None:
                refreshed.status = "FAILED"
                refreshed.delivery_attempts = attempts
                refreshed.last_error = last_error
        return False
