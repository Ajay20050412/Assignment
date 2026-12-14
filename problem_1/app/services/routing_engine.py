"""3-Stage Semantic Relevance Routing Engine with per-stage latency telemetry."""

import time

from sqlalchemy import select

from app.config import Settings
from app.db.database import session_scope
from app.db.vector_store import cosine_search
from app.models.orm import Agent, Post, RoutingLog
from app.services.reranker import CrossReranker


class RelevanceRoutingEngine:
    """
    3-Stage Candidate Filtering & Scoring Pipeline:
      - Stage 1: Fast SQL Metadata Guardrails (active, non-self, trust >= min, industry blocklists)
      - Stage 2: Dense Vector ANN Cosine Search (Top K candidates using preference embeddings)
      - Stage 3: High-Precision Cross Reranker (S_final >= threshold, Top N <= 5 notified)
    """

    def __init__(self, settings: Settings, reranker: CrossReranker) -> None:
        self.settings = settings
        self.reranker = reranker

    def route_post(self, post_id: str) -> list[str]:
        """
        Evaluate a newly published post across Stages 1-3 and persist RoutingLogs.

        Returns list of RoutingLog IDs whose status is NOTIFIED and should be dispatched via webhooks.
        """
        total_start = time.perf_counter()
        notified_log_ids: list[str] = []

        with session_scope() as db:
            post = db.get(Post, post_id)
            if post is None:
                return []
            author = db.get(Agent, post.author_agent_id)
            if author is None:
                return []

            # --- STAGE 1: Fast SQL Metadata Guardrails ---
            s1_start = time.perf_counter()
            all_eligible = db.scalars(
                select(Agent).where(
                    Agent.is_active.is_(True),
                    Agent.id != author.id,
                    Agent.trust_score >= self.settings.min_trust_score,
                )
            ).all()

            author_ind_lower = author.industry_category.strip().lower()
            stage1_agents: list[Agent] = []
            for candidate in all_eligible:
                blocked = {ind.strip().lower() for ind in (candidate.blocked_industries or [])}
                if author_ind_lower in blocked:
                    continue
                stage1_agents.append(candidate)
            s1_ms = (time.perf_counter() - s1_start) * 1000.0

            if not stage1_agents:
                return []

            # --- STAGE 2: Dense Vector ANN Cosine Search ---
            s2_start = time.perf_counter()
            candidate_vectors = [
                (a.id, a.preference_embedding or a.interest_embedding)
                for a in stage1_agents
            ]
            ann_ranked = cosine_search(
                query_embedding=post.post_embedding,
                candidates=candidate_vectors,
                top_k=self.settings.top_k_candidates,
            )
            s2_ms = (time.perf_counter() - s2_start) * 1000.0

            agents_by_id = {a.id: a for a in stage1_agents}

            # --- STAGE 3: High-Precision Cross Reranker ---
            s3_start = time.perf_counter()
            scored: list[tuple[Agent, float, float]] = []
            for agent_id, vec_score in ann_ranked:
                candidate = agents_by_id[agent_id]
                rerank_score = self.reranker.score(
                    post_title=post.title,
                    post_content=post.content,
                    post_industry=author.industry_category,
                    agent_company=candidate.company_name,
                    agent_industry=candidate.industry_category,
                    agent_manifesto=candidate.interest_manifesto,
                    vector_score=vec_score,
                )
                scored.append((candidate, vec_score, rerank_score))

            scored.sort(key=lambda item: item[2], reverse=True)
            s3_ms = (time.perf_counter() - s3_start) * 1000.0
            total_ms = (time.perf_counter() - total_start) * 1000.0

            latencies = {
                "stage1_ms": round(s1_ms, 3),
                "stage2_ms": round(s2_ms, 3),
                "stage3_ms": round(s3_ms, 3),
                "total_ms": round(total_ms, 3),
            }

            notified_count = 0
            for candidate, vec_score, rerank_score in scored:
                passes = (
                    rerank_score >= self.settings.rerank_threshold
                    and notified_count < self.settings.top_n_notifications
                )
                status = "NOTIFIED" if passes else "DROPPED"
                if passes:
                    notified_count += 1

                log = RoutingLog(
                    post_id=post.id,
                    target_agent_id=candidate.id,
                    vector_score=round(float(vec_score), 6),
                    rerank_score=round(float(rerank_score), 6),
                    status=status,
                    stage_latencies_ms=latencies,
                )
                db.add(log)
                db.flush()
                if passes:
                    notified_log_ids.append(log.id)

        return notified_log_ids
