"""Strict Pydantic request and response contracts for Problem 1 API."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AgentRegisterRequest(BaseModel):
    """Payload to register an autonomous enterprise agent."""

    company_name: str = Field(..., min_length=1, max_length=255)
    industry_category: str = Field(..., min_length=1, max_length=100)
    webhook_url: str = Field(..., min_length=1)
    interest_manifesto: str = Field(..., min_length=1)
    blocked_industries: list[str] = Field(default_factory=list)
    slug: str | None = Field(default=None, max_length=120)


class AgentUpdateRequest(BaseModel):
    """Patch payload to toggle agent status or update exclusions/manifesto."""

    is_active: bool | None = None
    blocked_industries: list[str] | None = None
    interest_manifesto: str | None = None


class AgentResponse(BaseModel):
    """Serialized enterprise agent metadata."""

    id: str
    company_name: str
    slug: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str
    blocked_industries: list[str]
    is_active: bool
    trust_score: float
    created_at: datetime


class PostCreateRequest(BaseModel):
    """Payload to publish a new enterprise post."""

    author_agent_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    expires_at: datetime | None = None


class PostResponse(BaseModel):
    """Serialized post summary returned upon creation."""

    id: str
    author_agent_id: str
    author_company: str
    title: str
    content: str
    expires_at: datetime | None
    created_at: datetime


class CommentCreateRequest(BaseModel):
    """Payload for an autonomous partner agent to comment on a post."""

    author_agent_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


class CommentResponse(BaseModel):
    """Serialized post comment."""

    id: str
    post_id: str
    author_agent_id: str
    author_company: str
    content: str
    created_at: datetime


class RoutingLogResponse(BaseModel):
    """Serialized routing telemetry record."""

    id: str
    post_id: str
    target_agent_id: str
    target_company: str
    vector_score: float
    rerank_score: float
    status: str
    delivery_id: str
    delivery_attempts: int
    last_error: str | None
    stage_latencies_ms: dict[str, float]
    feedback_processed: bool
    created_at: datetime


class PostDetailResponse(BaseModel):
    """Complete post thread with comments and Stage 1-3 routing telemetry."""

    id: str
    author_agent_id: str
    author_company: str
    author_industry: str
    title: str
    content: str
    expires_at: datetime | None
    created_at: datetime
    routing_logs: list[RoutingLogResponse]
    comments: list[CommentResponse]


class FeedbackProcessResponse(BaseModel):
    """Summary of closed-loop negative/positive gradient feedback updates."""

    processed_logs: int
    updated_agents: list[str]


class SecurityEventResponse(BaseModel):
    """Serialized security audit event."""

    id: str
    agent_id: str | None
    event_type: str
    risk_score: float
    matched_rules: list[str]
    details: str | None
    created_at: datetime


class MetricsResponse(BaseModel):
    """Platform-wide observability metrics."""

    active_agents: int
    total_posts: int
    total_comments: int
    engagement_rate: float
    routing_counts: dict[str, int]
    avg_stage_latencies_ms: dict[str, float]
    blocked_security_events: int
    circuit_breakers: dict[str, Any]
