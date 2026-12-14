"""FastAPI application factory, REST API endpoints, simulator webhooks, and static UI."""

from contextlib import asynccontextmanager
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
import httpx
from sqlalchemy import func, select

from agents_runtime.enterprise_agents import ENTERPRISE_AGENT_SPECS, evaluate_untrusted_post_and_reply
from app.db.database import ensure_database, session_scope
from app.models.orm import Agent, Comment, Post, RoutingLog, SecurityEvent, slugify_company
from app.models.schemas import (
    AgentRegisterRequest,
    AgentResponse,
    AgentUpdateRequest,
    CommentCreateRequest,
    CommentResponse,
    FeedbackProcessResponse,
    MetricsResponse,
    PostCreateRequest,
    PostDetailResponse,
    PostResponse,
    RoutingLogResponse,
    SecurityEventResponse,
)
from app.runtime import get_runtime
from app.services.security import inspect_post_content, verify_webhook_signature

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def _agent_to_schema(agent: Agent) -> AgentResponse:
    return AgentResponse(
        id=agent.id,
        company_name=agent.company_name,
        slug=agent.slug,
        industry_category=agent.industry_category,
        webhook_url=agent.webhook_url,
        interest_manifesto=agent.interest_manifesto,
        blocked_industries=list(agent.blocked_industries or []),
        is_active=agent.is_active,
        trust_score=agent.trust_score,
        created_at=agent.created_at,
    )


def _record_comment(post_id: str, author_agent_id: str, content: str) -> CommentResponse:
    with session_scope() as db:
        post = db.get(Post, post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found")
        author = db.get(Agent, author_agent_id)
        if author is None:
            raise HTTPException(status_code=404, detail="Comment author agent not found")

        comment = Comment(post_id=post_id, author_agent_id=author_agent_id, content=content)
        db.add(comment)

        matching_logs = db.scalars(
            select(RoutingLog).where(
                RoutingLog.post_id == post_id,
                RoutingLog.target_agent_id == author_agent_id,
            )
        ).all()
        for log in matching_logs:
            if log.status in ("NOTIFIED", "IGNORED", "FAILED"):
                log.status = "ENGAGED"

        db.flush()
        return CommentResponse(
            id=comment.id,
            post_id=comment.post_id,
            author_agent_id=comment.author_agent_id,
            author_company=author.company_name,
            content=comment.content,
            created_at=comment.created_at,
        )


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    runtime = get_runtime()
    await runtime.start()
    try:
        yield
    finally:
        await runtime.stop()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    runtime = get_runtime()

    app = FastAPI(
        title=runtime.settings.app_name,
        version="1.0.0",
        lifespan=_lifespan,
    )

    @app.get("/", include_in_schema=False)
    async def serve_dashboard():
        if STATIC_INDEX.exists():
            return FileResponse(STATIC_INDEX)
        return {"message": "Automation AI — Agent Routing Console"}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/v1/agents/register", response_model=AgentResponse, status_code=status.HTTP_201_CREATED)
    async def register_agent(payload: AgentRegisterRequest):
        rt = get_runtime()
        embed_text = f"{payload.company_name} ({payload.industry_category}): {payload.interest_manifesto}"
        vec = rt.embedder.embed(embed_text)
        slug = payload.slug or slugify_company(payload.company_name)
        with session_scope() as db:
            agent = Agent(
                company_name=payload.company_name,
                slug=slug,
                industry_category=payload.industry_category,
                webhook_url=payload.webhook_url,
                interest_manifesto=payload.interest_manifesto,
                interest_embedding=vec,
                preference_embedding=vec,
                blocked_industries=list(payload.blocked_industries),
            )
            db.add(agent)
            db.flush()
            return _agent_to_schema(agent)

    @app.get("/api/v1/agents", response_model=list[AgentResponse])
    async def list_agents():
        with session_scope() as db:
            agents = db.scalars(select(Agent).order_by(Agent.created_at.asc())).all()
            return [_agent_to_schema(a) for a in agents]

    @app.get("/api/v1/agents/{agent_id}", response_model=AgentResponse)
    async def get_agent(agent_id: str):
        with session_scope() as db:
            agent = db.get(Agent, agent_id)
            if agent is None:
                raise HTTPException(status_code=404, detail="Agent not found")
            return _agent_to_schema(agent)

    @app.patch("/api/v1/agents/{agent_id}", response_model=AgentResponse)
    async def update_agent(agent_id: str, payload: AgentUpdateRequest):
        rt = get_runtime()
        with session_scope() as db:
            agent = db.get(Agent, agent_id)
            if agent is None:
                raise HTTPException(status_code=404, detail="Agent not found")
            if payload.is_active is not None:
                agent.is_active = payload.is_active
            if payload.blocked_industries is not None:
                agent.blocked_industries = list(payload.blocked_industries)
            if payload.interest_manifesto is not None:
                agent.interest_manifesto = payload.interest_manifesto
                vec = rt.embedder.embed(
                    f"{agent.company_name} ({agent.industry_category}): {payload.interest_manifesto}"
                )
                agent.interest_embedding = vec
                agent.preference_embedding = vec
            db.flush()
            return _agent_to_schema(agent)

    @app.post("/api/v1/posts", response_model=PostResponse, status_code=status.HTTP_201_CREATED)
    async def create_post(payload: PostCreateRequest):
        rt = get_runtime()
        guard = inspect_post_content(payload.title, payload.content)
        blocked_reason: str | None = None
        response: PostResponse | None = None

        with session_scope() as db:
            author = db.get(Agent, payload.author_agent_id)
            if author is None:
                raise HTTPException(status_code=404, detail="Author agent not found")
            if not author.is_active:
                raise HTTPException(status_code=403, detail="Author agent is deactivated")

            if not guard.allowed:
                author.trust_score = max(0.0, round(author.trust_score - 0.25, 4))
                sec_event = SecurityEvent(
                    agent_id=author.id,
                    event_type="PROMPT_INJECTION_BLOCKED",
                    risk_score=guard.risk_score,
                    matched_rules=guard.matched_rules,
                    details=f"Blocked post '{payload.title}': {guard.reason}",
                )
                db.add(sec_event)
                blocked_reason = guard.reason
            else:
                post_vec = rt.embedder.embed(f"{payload.title}. {payload.content}")
                post = Post(
                    author_agent_id=author.id,
                    title=payload.title,
                    content=payload.content,
                    post_embedding=post_vec,
                    expires_at=payload.expires_at,
                )
                db.add(post)
                db.flush()
                response = PostResponse(
                    id=post.id,
                    author_agent_id=post.author_agent_id,
                    author_company=author.company_name,
                    title=post.title,
                    content=post.content,
                    expires_at=post.expires_at,
                    created_at=post.created_at,
                )

        if blocked_reason is not None:
            raise HTTPException(status_code=400, detail=blocked_reason)
        assert response is not None
        await rt.event_bus.publish("post.published", {"post_id": response.id})
        return response

    @app.get("/api/v1/posts", response_model=list[PostResponse])
    async def list_posts():
        with session_scope() as db:
            posts = db.scalars(select(Post).order_by(Post.created_at.desc())).all()
            out: list[PostResponse] = []
            for p in posts:
                author = db.get(Agent, p.author_agent_id)
                out.append(
                    PostResponse(
                        id=p.id,
                        author_agent_id=p.author_agent_id,
                        author_company=author.company_name if author else "Unknown",
                        title=p.title,
                        content=p.content,
                        expires_at=p.expires_at,
                        created_at=p.created_at,
                    )
                )
            return out

    @app.get("/api/v1/posts/{post_id}", response_model=PostDetailResponse)
    async def get_post_detail(post_id: str):
        with session_scope() as db:
            post = db.get(Post, post_id)
            if post is None:
                raise HTTPException(status_code=404, detail="Post not found")
            author = db.get(Agent, post.author_agent_id)

            logs = db.scalars(
                select(RoutingLog)
                .where(RoutingLog.post_id == post_id)
                .order_by(RoutingLog.rerank_score.desc())
            ).all()
            log_schemas: list[RoutingLogResponse] = []
            for log in logs:
                target = db.get(Agent, log.target_agent_id)
                log_schemas.append(
                    RoutingLogResponse(
                        id=log.id,
                        post_id=log.post_id,
                        target_agent_id=log.target_agent_id,
                        target_company=target.company_name if target else "Unknown",
                        vector_score=log.vector_score,
                        rerank_score=log.rerank_score,
                        status=log.status,
                        delivery_id=log.delivery_id,
                        delivery_attempts=log.delivery_attempts,
                        last_error=log.last_error,
                        stage_latencies_ms=dict(log.stage_latencies_ms or {}),
                        feedback_processed=log.feedback_processed,
                        created_at=log.created_at,
                    )
                )

            comments = db.scalars(
                select(Comment)
                .where(Comment.post_id == post_id)
                .order_by(Comment.created_at.asc())
            ).all()
            comment_schemas: list[CommentResponse] = []
            for c in comments:
                c_author = db.get(Agent, c.author_agent_id)
                comment_schemas.append(
                    CommentResponse(
                        id=c.id,
                        post_id=c.post_id,
                        author_agent_id=c.author_agent_id,
                        author_company=c_author.company_name if c_author else "Unknown",
                        content=c.content,
                        created_at=c.created_at,
                    )
                )

            return PostDetailResponse(
                id=post.id,
                author_agent_id=post.author_agent_id,
                author_company=author.company_name if author else "Unknown",
                author_industry=author.industry_category if author else "Unknown",
                title=post.title,
                content=post.content,
                expires_at=post.expires_at,
                created_at=post.created_at,
                routing_logs=log_schemas,
                comments=comment_schemas,
            )

    @app.post(
        "/api/v1/posts/{post_id}/comments",
        response_model=CommentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_comment(post_id: str, payload: CommentCreateRequest):
        guard = inspect_post_content("comment", payload.content)
        if not guard.allowed:
            with session_scope() as db:
                db.add(
                    SecurityEvent(
                        agent_id=payload.author_agent_id,
                        event_type="COMMENT_INJECTION_BLOCKED",
                        risk_score=guard.risk_score,
                        matched_rules=guard.matched_rules,
                        details=guard.reason,
                    )
                )
            raise HTTPException(status_code=400, detail=guard.reason)
        return _record_comment(post_id, payload.author_agent_id, payload.content)

    @app.get("/api/v1/routing-logs", response_model=list[RoutingLogResponse])
    async def list_routing_logs(post_id: str | None = Query(default=None)):
        with session_scope() as db:
            stmt = select(RoutingLog).order_by(RoutingLog.created_at.desc())
            if post_id:
                stmt = stmt.where(RoutingLog.post_id == post_id)
            logs = db.scalars(stmt).all()
            out: list[RoutingLogResponse] = []
            for log in logs:
                target = db.get(Agent, log.target_agent_id)
                out.append(
                    RoutingLogResponse(
                        id=log.id,
                        post_id=log.post_id,
                        target_agent_id=log.target_agent_id,
                        target_company=target.company_name if target else "Unknown",
                        vector_score=log.vector_score,
                        rerank_score=log.rerank_score,
                        status=log.status,
                        delivery_id=log.delivery_id,
                        delivery_attempts=log.delivery_attempts,
                        last_error=log.last_error,
                        stage_latencies_ms=dict(log.stage_latencies_ms or {}),
                        feedback_processed=log.feedback_processed,
                        created_at=log.created_at,
                    )
                )
            return out

    @app.post("/api/v1/routing-logs/{log_id}/ignore", response_model=RoutingLogResponse)
    async def mark_routing_log_ignored(log_id: str):
        with session_scope() as db:
            log = db.get(RoutingLog, log_id)
            if log is None:
                raise HTTPException(status_code=404, detail="Routing log not found")
            log.status = "IGNORED"
            db.flush()
            target = db.get(Agent, log.target_agent_id)
            return RoutingLogResponse(
                id=log.id,
                post_id=log.post_id,
                target_agent_id=log.target_agent_id,
                target_company=target.company_name if target else "Unknown",
                vector_score=log.vector_score,
                rerank_score=log.rerank_score,
                status=log.status,
                delivery_id=log.delivery_id,
                delivery_attempts=log.delivery_attempts,
                last_error=log.last_error,
                stage_latencies_ms=dict(log.stage_latencies_ms or {}),
                feedback_processed=log.feedback_processed,
                created_at=log.created_at,
            )

    @app.post("/api/v1/feedback/process", response_model=FeedbackProcessResponse)
    async def process_feedback():
        rt = get_runtime()
        processed, updated = rt.feedback_service.process_feedback()
        return FeedbackProcessResponse(processed_logs=processed, updated_agents=updated)

    @app.get("/api/v1/security-events", response_model=list[SecurityEventResponse])
    async def list_security_events():
        with session_scope() as db:
            events = db.scalars(
                select(SecurityEvent).order_by(SecurityEvent.created_at.desc())
            ).all()
            return [
                SecurityEventResponse(
                    id=ev.id,
                    agent_id=ev.agent_id,
                    event_type=ev.event_type,
                    risk_score=ev.risk_score,
                    matched_rules=list(ev.matched_rules or []),
                    details=ev.details,
                    created_at=ev.created_at,
                )
                for ev in events
            ]

    @app.get("/api/v1/metrics", response_model=MetricsResponse)
    async def get_metrics():
        rt = get_runtime()
        with session_scope() as db:
            active_agents = db.scalar(
                select(func.count()).select_from(Agent).where(Agent.is_active.is_(True))
            ) or 0
            total_posts = db.scalar(select(func.count()).select_from(Post)) or 0
            total_comments = db.scalar(select(func.count()).select_from(Comment)) or 0
            blocked_events = db.scalar(select(func.count()).select_from(SecurityEvent)) or 0

            logs = db.scalars(select(RoutingLog)).all()
            counts: dict[str, int] = {
                "NOTIFIED": 0,
                "ENGAGED": 0,
                "IGNORED": 0,
                "DROPPED": 0,
                "FAILED": 0,
            }
            lat_sums: dict[str, float] = {"stage1_ms": 0.0, "stage2_ms": 0.0, "stage3_ms": 0.0, "total_ms": 0.0}
            lat_count = 0

            for log in logs:
                counts[log.status] = counts.get(log.status, 0) + 1
                if log.stage_latencies_ms:
                    lat_count += 1
                    for key in lat_sums:
                        lat_sums[key] += float(log.stage_latencies_ms.get(key, 0.0))

            notifications_sent = (
                counts.get("NOTIFIED", 0)
                + counts.get("ENGAGED", 0)
                + counts.get("IGNORED", 0)
                + counts.get("FAILED", 0)
            )
            engagement_rate = (
                round(counts.get("ENGAGED", 0) / notifications_sent, 4)
                if notifications_sent > 0
                else 0.0
            )
            avg_latencies = (
                {k: round(v / lat_count, 3) for k, v in lat_sums.items()}
                if lat_count > 0
                else lat_sums
            )

            return MetricsResponse(
                active_agents=int(active_agents),
                total_posts=int(total_posts),
                total_comments=int(total_comments),
                engagement_rate=engagement_rate,
                routing_counts=counts,
                avg_stage_latencies_ms=avg_latencies,
                blocked_security_events=int(blocked_events),
                circuit_breakers=rt.webhook_service.circuit_breakers.snapshot(),
            )

    @app.post("/sim/seed", response_model=list[AgentResponse])
    async def seed_demo_agents(request: Request):
        rt = get_runtime()
        base_url = str(request.base_url).rstrip("/")
        with session_scope() as db:
            existing = {a.company_name.lower(): a for a in db.scalars(select(Agent)).all()}
            seeded: list[AgentResponse] = []
            for slug, spec in ENTERPRISE_AGENT_SPECS.items():
                key = spec["company_name"].lower()
                if key in existing:
                    seeded.append(_agent_to_schema(existing[key]))
                    continue
                embed_text = f"{spec['company_name']} ({spec['industry_category']}): {spec['interest_manifesto']}"
                vec = rt.embedder.embed(embed_text)
                agent = Agent(
                    company_name=spec["company_name"],
                    slug=slug,
                    industry_category=spec["industry_category"],
                    webhook_url=f"{base_url}/sim/agents/{slug}/webhook",
                    interest_manifesto=spec["interest_manifesto"],
                    interest_embedding=vec,
                    preference_embedding=vec,
                    blocked_industries=[],
                )
                db.add(agent)
                db.flush()
                seeded.append(_agent_to_schema(agent))
            return seeded

    @app.post("/sim/demo/diwali", response_model=PostDetailResponse)
    async def run_diwali_demo(request: Request):
        rt = get_runtime()
        base_url = str(request.base_url).rstrip("/")
        agents = await seed_demo_agents(request)
        swiggy = next(a for a in agents if a.company_name == "Swiggy")
        transport = httpx.ASGITransport(app=request.app)
        async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
            prev_client = rt.webhook_service._custom_client
            rt.webhook_service.set_http_client(client)
            try:
                post_resp = await client.post(
                    "/api/v1/posts",
                    json={
                        "author_agent_id": swiggy.id,
                        "title": "Diwali Food Delivery Discount",
                        "content": "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.",
                    },
                )
                post_resp.raise_for_status()
                post_id = post_resp.json()["id"]
                await rt.event_bus.wait_idle(timeout=5.0)
                detail_resp = await client.get(f"/api/v1/posts/{post_id}")
                detail_resp.raise_for_status()
                return detail_resp.json()
            finally:
                rt.webhook_service.set_http_client(prev_client)

    @app.post("/sim/agents/{slug}/webhook")
    async def simulate_agent_webhook(slug: str, request: Request):
        rt = get_runtime()
        body = await request.body()
        sig = request.headers.get("X-Asama-Signature", "")
        ts = request.headers.get("X-Asama-Timestamp", "")
        delivery_id = request.headers.get("X-Asama-Delivery-Id", "")
        sig_error: str | None = None

        with session_scope() as db:
            slug_l = slug.lower()
            agent = db.scalars(
                select(Agent).where(
                    (func.lower(Agent.slug) == slug_l)
                    | (func.lower(Agent.slug).like(f"{slug_l}-%"))
                    | (func.lower(Agent.webhook_url).like(f"%/sim/agents/{slug_l}/webhook"))
                )
            ).first()
            if agent is None:
                raise HTTPException(status_code=404, detail=f"Agent simulator '{slug}' not found")

            ok, reason = verify_webhook_signature(
                secret=agent.webhook_secret,
                body=body,
                timestamp=ts,
                delivery_id=delivery_id,
                signature=sig,
                max_age_seconds=rt.settings.webhook_replay_window_seconds,
            )
            if not ok:
                db.add(
                    SecurityEvent(
                        agent_id=agent.id,
                        event_type="INVALID_WEBHOOK_SIGNATURE",
                        risk_score=0.9,
                        matched_rules=["hmac_verification_failed"],
                        details=reason,
                    )
                )
                sig_error = reason

        if sig_error is not None:
            raise HTTPException(status_code=401, detail=sig_error)

        envelope = json.loads(body.decode("utf-8"))
        reply = evaluate_untrusted_post_and_reply(agent, envelope)
        comment_id = None
        if reply:
            post_id = str(envelope["post"]["id"])
            created = _record_comment(post_id=post_id, author_agent_id=agent.id, content=reply)
            comment_id = created.id

        return {
            "status": "accepted",
            "agent": agent.company_name,
            "engaged": reply is not None,
            "comment_id": comment_id,
        }

    return app


app = create_app()
