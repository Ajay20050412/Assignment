"""Closed-loop negative/positive gradient preference adaptation & engagement analytics."""

from collections import defaultdict

import numpy as np
from sqlalchemy import select

from app.config import Settings
from app.db.database import session_scope
from app.models.orm import Agent, Post, RoutingLog


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


class FeedbackLoopService:
    """
    Processes IGNORED and ENGAGED routing signals to adapt agent preference embeddings.

    When an agent has >= `feedback_ignore_threshold` unprocessed IGNORED notifications,
    applies a negative gradient shift away from the mean ignored post embedding:
        v_new = normalize(v_old - lr * normalize(mean(post_embeddings_ignored)))
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def process_feedback(self) -> tuple[int, list[str]]:
        """Apply negative/positive gradient preference shifts for eligible agents."""
        processed_count = 0
        updated_agents: list[str] = []

        with session_scope() as db:
            ignored_logs = db.scalars(
                select(RoutingLog).where(
                    RoutingLog.status == "IGNORED",
                    RoutingLog.feedback_processed.is_(False),
                )
            ).all()

            by_agent: dict[str, list[RoutingLog]] = defaultdict(list)
            for log in ignored_logs:
                by_agent[log.target_agent_id].append(log)

            for agent_id, logs in by_agent.items():
                if len(logs) < self.settings.feedback_ignore_threshold:
                    continue

                agent = db.get(Agent, agent_id)
                if agent is None:
                    continue

                post_vecs: list[np.ndarray] = []
                for log in logs:
                    post = db.get(Post, log.post_id)
                    if post is not None and post.post_embedding:
                        post_vecs.append(np.asarray(post.post_embedding, dtype=np.float32))
                    log.feedback_processed = True
                    processed_count += 1

                if not post_vecs:
                    continue

                base_vec = np.asarray(
                    agent.preference_embedding or agent.interest_embedding,
                    dtype=np.float32,
                )
                if base_vec.size == 0:
                    continue

                mean_ignored = _l2_normalize(np.mean(np.vstack(post_vecs), axis=0))
                shifted = _l2_normalize(base_vec - self.settings.feedback_learning_rate * mean_ignored)
                agent.preference_embedding = shifted.tolist()
                updated_agents.append(agent_id)

            # Subtle positive reinforcement for unprocessed ENGAGED logs
            engaged_logs = db.scalars(
                select(RoutingLog).where(
                    RoutingLog.status == "ENGAGED",
                    RoutingLog.feedback_processed.is_(False),
                )
            ).all()

            engaged_by_agent: dict[str, list[RoutingLog]] = defaultdict(list)
            for log in engaged_logs:
                engaged_by_agent[log.target_agent_id].append(log)

            for agent_id, logs in engaged_by_agent.items():
                agent = db.get(Agent, agent_id)
                if agent is None:
                    continue
                vecs: list[np.ndarray] = []
                for log in logs:
                    post = db.get(Post, log.post_id)
                    if post is not None and post.post_embedding:
                        vecs.append(np.asarray(post.post_embedding, dtype=np.float32))
                    log.feedback_processed = True

                if vecs and (agent.preference_embedding or agent.interest_embedding):
                    base_vec = np.asarray(
                        agent.preference_embedding or agent.interest_embedding,
                        dtype=np.float32,
                    )
                    mean_engaged = _l2_normalize(np.mean(np.vstack(vecs), axis=0))
                    reinforced = _l2_normalize(
                        base_vec + self.settings.positive_learning_rate * mean_engaged
                    )
                    agent.preference_embedding = reinforced.tolist()

        return processed_count, updated_agents
