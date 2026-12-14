"""PlatformRuntime wiring database, embedder, reranker, async event bus, and webhooks."""

from app.config import Settings
from app.db.database import dispose_database, ensure_database
from app.services.embeddings import TextEmbedder, build_embedder
from app.services.event_bus import InMemoryEventStream, RedisStreamsEventBus
from app.services.feedback_loop import FeedbackLoopService
from app.services.reranker import CrossReranker, build_reranker
from app.services.routing_engine import RelevanceRoutingEngine
from app.services.webhook_delivery import WebhookDeliveryService


class PlatformRuntime:
    """Lifecycle container for all asynchronous platform services."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.embedder: TextEmbedder = build_embedder(
            openai_api_key=self.settings.openai_api_key,
            dim=self.settings.embedding_dim,
        )
        self.reranker: CrossReranker = build_reranker(
            cohere_api_key=self.settings.cohere_api_key,
        )
        self.event_bus: InMemoryEventStream = (
            RedisStreamsEventBus(self.settings.redis_url)
            if self.settings.redis_url
            else InMemoryEventStream()
        )
        self.routing_engine = RelevanceRoutingEngine(self.settings, self.reranker)
        self.webhook_service = WebhookDeliveryService(self.settings)
        self.feedback_service = FeedbackLoopService(self.settings)
        self.event_bus.subscribe("post.published", self._on_post_published)

    async def _on_post_published(self, payload: dict) -> None:
        post_id = payload["post_id"]
        notified_log_ids = self.routing_engine.route_post(post_id)
        if notified_log_ids:
            await self.webhook_service.deliver_batch(notified_log_ids)

    async def start(self) -> None:
        """Initialize DB schema, HTTP client pool, and async event bus worker."""
        ensure_database(self.settings.database_url)
        await self.webhook_service.start()
        await self.event_bus.start()

    async def stop(self) -> None:
        """Stop async event bus worker, close HTTP pools, and release DB handles cleanly."""
        await self.event_bus.stop()
        await self.webhook_service.stop()
        dispose_database()


_runtime: PlatformRuntime | None = None


def get_runtime() -> PlatformRuntime:
    """Return the active singleton PlatformRuntime."""
    global _runtime
    if _runtime is None:
        _runtime = PlatformRuntime(Settings())
    return _runtime


def reset_runtime(settings: Settings | None = None) -> PlatformRuntime:
    """Replace the global PlatformRuntime (used in tests and CLI demos)."""
    global _runtime
    _runtime = PlatformRuntime(settings or Settings())
    return _runtime
