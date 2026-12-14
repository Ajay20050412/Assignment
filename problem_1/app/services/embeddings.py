"""Pluggable 1536-d semantic embedder (LocalSemanticEmbedder + optional OpenAIEmbedder)."""

from dataclasses import dataclass
import hashlib
import re
from typing import Protocol

import httpx
import numpy as np


CONCEPT_AXES: dict[str, set[str]] = {
    "food_dining_delivery": {
        "food", "delivery", "restaurant", "restaurants", "dining", "meal", "meals",
        "swiggy", "zomato", "grocery", "groceries", "kitchen", "order", "orders",
        "takeaway", "biryani", "cafe", "snacks",
    },
    "payments_upi_fintech": {
        "payment", "payments", "upi", "wallet", "fintech", "checkout", "transaction",
        "transactions", "merchant", "merchants", "qr", "phonepe", "paytm", "gpay",
        "pay", "billing", "settlement",
    },
    "banking_cards_credit": {
        "bank", "banking", "credit", "debit", "card", "cards", "hdfc", "icici",
        "axis", "sbi", "loan", "loans", "emi", "financial", "rewards", "points",
    },
    "festive_seasonal_promo": {
        "diwali", "festive", "festival", "holi", "navratri", "holiday", "seasonal",
        "celebration", "week", "special", "occasion",
    },
    "discounts_cashback_offers": {
        "discount", "discounts", "off", "offer", "offers", "cashback", "promo",
        "promos", "promotion", "promotions", "deal", "deals", "coupon", "coupons",
        "voucher", "flat", "save", "savings",
    },
    "ecommerce_retail_marketplace": {
        "ecommerce", "marketplace", "online", "shopping", "retail", "flipkart",
        "amazon", "cart", "storefront", "merchandise", "consumer", "shoppers",
    },
    "automotive_mobility_ev": {
        "auto", "automotive", "motorcycle", "motorcycles", "bike", "bikes",
        "scooter", "scooters", "vehicle", "vehicles", "bajaj", "pulsar",
        "dealership", "dealerships", "fleet", "fleets", "mobility", "ev",
        "electric", "chassis", "engine", "spare", "two-wheeler",
    },
    "b2b_partnerships_cobranding": {
        "partner", "partners", "partnership", "partnerships", "co-branded",
        "alliance", "cross-promotion", "campaign", "campaigns", "opportunity",
        "opportunities", "collaboration",
    },
    "logistics_supply_chain": {
        "logistics", "supply", "chain", "shipping", "warehouse", "courier",
        "freight", "dispatch", "manufacturing", "parts",
    },
    "saas_cloud_enterprise": {
        "saas", "cloud", "software", "api", "enterprise", "devops", "crm", "erp",
        "automation", "platform",
    },
}

_AXIS_NAMES = list(CONCEPT_AXES.keys())
_DIMS_PER_AXIS = 32  # 10 * 32 = 320 concept dimensions; remaining 1216 dims for lexical/subword hashing


def tokenize_text(text: str) -> list[str]:
    """Extract normalized alphanumeric/hyphenated tokens from text."""
    normalized = text.lower().replace("e-commerce", "ecommerce")
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", normalized)


def extract_concept_weights(text: str) -> dict[str, float]:
    """Compute normalized concept-axis activation strengths for a text."""
    tokens = tokenize_text(text)
    if not tokens:
        return {}
    counts: dict[str, float] = {}
    for tok in tokens:
        for axis, vocab in CONCEPT_AXES.items():
            if tok in vocab:
                counts[axis] = counts.get(axis, 0.0) + 1.0
    if not counts:
        return {}
    # Sublinear TF scaling prevents long manifestos from saturating a single axis
    return {axis: float(np.sqrt(val)) for axis, val in counts.items()}


class TextEmbedder(Protocol):
    """Protocol for 1536-d text embedding providers."""

    def embed(self, text: str) -> list[float]:
        """Return an L2-normalized embedding vector."""


@dataclass
class LocalSemanticEmbedder:
    """
    Zero-config 1536-d B2B semantic embedder.

    Combines a structured B2B semantic concept-axis subspace (first 320 dims)
    with deterministic signed word and character n-gram feature hashing (1216 dims),
    L2-normalized for cosine ANN search.
    """

    dim: int = 1536

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)

        # 1. Concept-axis subspace
        concept_vec = np.zeros(_DIMS_PER_AXIS * len(_AXIS_NAMES), dtype=np.float32)
        concept_weights = extract_concept_weights(text)
        for idx, axis in enumerate(_AXIS_NAMES):
            weight = concept_weights.get(axis, 0.0)
            if weight > 0.0:
                start = idx * _DIMS_PER_AXIS
                concept_vec[start : start + _DIMS_PER_AXIS] = weight / np.sqrt(_DIMS_PER_AXIS)

        c_norm = float(np.linalg.norm(concept_vec))
        if c_norm > 0.0:
            concept_vec = concept_vec / c_norm

        # 2. Word + character trigram/4-gram hashing subspace
        hash_start = len(_AXIS_NAMES) * _DIMS_PER_AXIS
        hash_dim = self.dim - hash_start
        hash_vec = np.zeros(hash_dim, dtype=np.float32)

        tokens = tokenize_text(text)
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.0))
            if len(tok) >= 4:
                for n in (3, 4):
                    for pos in range(len(tok) - n + 1):
                        features.append((f"ng:{tok[pos : pos + n]}", 0.35))

        for feat, w in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % hash_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            hash_vec[idx] += sign * w

        h_norm = float(np.linalg.norm(hash_vec))
        if h_norm > 0.0:
            hash_vec = hash_vec / h_norm

        # Blend subspaces: 78% concept axes when present, 22% subword lexical hash
        if c_norm > 0.0 and h_norm > 0.0:
            vec[:hash_start] = 0.78 * concept_vec
            vec[hash_start:] = 0.22 * hash_vec
        elif c_norm > 0.0:
            vec[:hash_start] = concept_vec
        elif h_norm > 0.0:
            vec[hash_start:] = hash_vec

        total_norm = float(np.linalg.norm(vec))
        if total_norm > 0.0:
            vec = vec / total_norm
        return vec.tolist()


class OpenAIEmbedder:
    """OpenAI `text-embedding-3-small` embedder with automatic local fallback."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 1536) -> None:
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self._fallback = LocalSemanticEmbedder(dim=dim)

    def embed(self, text: str) -> list[float]:
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": text},
                timeout=8.0,
            )
            resp.raise_for_status()
            data = resp.json()["data"][0]["embedding"]
            arr = np.asarray(data, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr = arr / norm
            return arr.tolist()
        except Exception:
            return self._fallback.embed(text)


def build_embedder(openai_api_key: str | None = None, dim: int = 1536) -> TextEmbedder:
    """Instantiate configured embedder (OpenAI when key provided, otherwise local semantic)."""
    if openai_api_key:
        return OpenAIEmbedder(api_key=openai_api_key, dim=dim)
    return LocalSemanticEmbedder(dim=dim)
