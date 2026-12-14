"""Asynchronous event stream (`post.published`) with in-memory and Redis Streams support."""

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
from typing import Any


logger = logging.getLogger(__name__)

EventHandler = Callable[[dict[str, Any]], Awaitable[None]]


class InMemoryEventStream:
    """Async FIFO event bus with active-task tracking for deterministic wait_idle()."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._handlers: dict[str, list[EventHandler]] = {}
        self._worker_task: asyncio.Task[None] | None = None
        self._pending: int = 0
        self._idle_event: asyncio.Event = asyncio.Event()
        self._idle_event.set()
        self._running = False

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        """Register an async coroutine handler for an event type."""
        self._handlers.setdefault(event_type, []).append(handler)

    async def start(self) -> None:
        """Start background consumer task."""
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(self._consume_loop())

    async def stop(self) -> None:
        """Gracefully drain/stop the background consumer task."""
        if not self._running:
            return
        self._running = False
        await self._queue.put(None)
        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=3.0)
            except asyncio.TimeoutError:
                self._worker_task.cancel()
            self._worker_task = None

    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        """Publish an event onto the async stream."""
        self._pending += 1
        self._idle_event.clear()
        await self._queue.put({"event_type": event_type, "payload": payload})

    async def wait_idle(self, timeout: float = 5.0) -> None:
        """Block until all published events have finished processing."""
        await asyncio.wait_for(self._idle_event.wait(), timeout=timeout)

    async def _consume_loop(self) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                event_type = item["event_type"]
                payload = item["payload"]
                for handler in self._handlers.get(event_type, []):
                    await handler(payload)
            except Exception:
                logger.exception("Error while processing stream event %s", item.get("event_type"))
            finally:
                self._pending = max(0, self._pending - 1)
                if self._pending == 0:
                    self._idle_event.set()
                self._queue.task_done()


class RedisStreamsEventBus(InMemoryEventStream):
    """
    Optional Redis Streams (`XADD`) event mirror extending InMemoryEventStream.

    Publishes events to Redis Stream `asama:events` when Redis is configured while preserving
    local async worker execution and `wait_idle()` semantics.
    """

    def __init__(self, redis_url: str, stream_name: str = "asama:events") -> None:
        super().__init__()
        self.redis_url = redis_url
        self.stream_name = stream_name
        self._redis_client: Any = None

    async def start(self) -> None:
        try:
            import redis.asyncio as aioredis  # type: ignore[import-not-found]

            self._redis_client = aioredis.from_url(self.redis_url, decode_responses=True)
        except Exception:
            self._redis_client = None
        await super().start()

    async def stop(self) -> None:
        await super().stop()
        if self._redis_client is not None:
            try:
                await self._redis_client.aclose()
            except Exception:
                pass
            self._redis_client = None

    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._redis_client is not None:
            try:
                await self._redis_client.xadd(
                    self.stream_name,
                    {"event_type": event_type, "payload": json.dumps(payload)},
                )
            except Exception:
                logger.warning("Redis XADD failed; falling back to local async queue")
        await super().publish(event_type, payload)
