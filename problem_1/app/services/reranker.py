"""Stage 3 cross-reranker / LLM judge with optional Cohere / OpenAI integrations."""

from dataclasses import dataclass
from typing import Protocol

import httpx

from app.services.embeddings import extract_concept_weights, tokenize_text


_SYNERGY_PAIRS: set[tuple[str, str]] = {
    ("food_dining_delivery", "payments_upi_fintech"),
    ("food_dining_delivery", "banking_cards_credit"),
    ("food_dining_delivery", "ecommerce_retail_marketplace"),
    ("ecommerce_retail_marketplace", "payments_upi_fintech"),
    ("ecommerce_retail_marketplace", "banking_cards_credit"),
    ("discounts_cashback_offers", "payments_upi_fintech"),
    ("discounts_cashback_offers", "banking_cards_credit"),
    ("festive_seasonal_promo", "payments_upi_fintech"),
    ("festive_seasonal_promo", "banking_cards_credit"),
    ("festive_seasonal_promo", "ecommerce_retail_marketplace"),
    ("b2b_partnerships_cobranding", "discounts_cashback_offers"),
}


def _has_synergy(post_axes: set[str], agent_axes: set[str]) -> float:
    if not post_axes or not agent_axes:
        return 0.0
    hits = 0
    for p_ax in post_axes:
        for a_ax in agent_axes:
            if (p_ax, a_ax) in _SYNERGY_PAIRS or (a_ax, p_ax) in _SYNERGY_PAIRS:
                hits += 1
    return min(1.0, hits / max(1, len(post_axes)))


class CrossReranker(Protocol):
    """Protocol for Stage 3 high-precision joint relevance scoring."""

    def score(
        self,
        post_title: str,
        post_content: str,
        post_industry: str,
        agent_company: str,
        agent_industry: str,
        agent_manifesto: str,
        vector_score: float,
    ) -> float:
        """Return calibrated joint relevance score S_final in [0, 1]."""


@dataclass
class LocalCrossReranker:
    """
    Deterministic Stage 3 Cross-Reranker combining B2B semantic synergy,
    concept coverage, token overlap, and dynamic Stage 2 preference alignment.
    """

    def score(
        self,
        post_title: str,
        post_content: str,
        post_industry: str,
        agent_company: str,
        agent_industry: str,
        agent_manifesto: str,
        vector_score: float,
    ) -> float:
        post_text = f"{post_title}. {post_content} ({post_industry})"
        agent_text = f"{agent_industry}. {agent_manifesto}"

        post_concepts = set(extract_concept_weights(post_text).keys())
        agent_concepts = set(extract_concept_weights(agent_text).keys())

        if post_concepts:
            concept_coverage = len(post_concepts & agent_concepts) / len(post_concepts)
        else:
            concept_coverage = 0.0

        synergy = _has_synergy(post_concepts, agent_concepts)

        post_tokens = set(tokenize_text(f"{post_title} {post_content}"))
        agent_tokens = set(tokenize_text(agent_manifesto))
        # Stopwords excluded for cleaner lexical overlap
        stop = {"and", "the", "for", "with", "all", "on", "in", "of", "to", "is", "by", "during"}
        p_sig = post_tokens - stop
        a_sig = agent_tokens - stop
        lexical = (len(p_sig & a_sig) / max(1, min(len(p_sig), 8))) if p_sig and a_sig else 0.0
        lexical = min(1.0, lexical)

        # Cross-encoder semantic interaction score
        cross_score = min(1.0, 0.50 * concept_coverage + 0.40 * synergy + 0.10 * lexical)

        # Combine cross-encoder score with dynamic preference alignment (`vector_score`),
        # scaling dense vector similarity so multi-interest manifestos aren't diluted while
        # preserving closed-loop negative gradient suppression.
        dense_alignment = min(1.0, max(0.0, float(vector_score)) * 1.25)
        final = 0.60 * cross_score + 0.40 * dense_alignment
        return round(max(0.0, min(1.0, final)), 4)


class CohereReranker:
    """Cohere Rerank API wrapper with strict fallback to LocalCrossReranker."""

    def __init__(self, api_key: str, model: str = "rerank-v3.5") -> None:
        self.api_key = api_key
        self.model = model
        self._local = LocalCrossReranker()

    def score(
        self,
        post_title: str,
        post_content: str,
        post_industry: str,
        agent_company: str,
        agent_industry: str,
        agent_manifesto: str,
        vector_score: float,
    ) -> float:
        try:
            query = f"{post_title}: {post_content}"
            doc = f"{agent_company} ({agent_industry}) — {agent_manifesto}"
            resp = httpx.post(
                "https://api.cohere.com/v2/rerank",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "query": query, "documents": [doc], "top_n": 1},
                timeout=8.0,
            )
            resp.raise_for_status()
            rel = float(resp.json()["results"][0]["relevance_score"])
            # Preserve closed-loop vector preference alignment
            return round(max(0.0, min(1.0, 0.65 * rel + 0.35 * float(vector_score))), 4)
        except Exception:
            return self._local.score(
                post_title, post_content, post_industry,
                agent_company, agent_industry, agent_manifesto, vector_score,
            )


def build_reranker(cohere_api_key: str | None = None) -> CrossReranker:
    """Instantiate configured Stage 3 reranker."""
    if cohere_api_key:
        return CohereReranker(api_key=cohere_api_key)
    return LocalCrossReranker()
