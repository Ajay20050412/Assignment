"""Autonomous enterprise agent specifications and UNTRUSTED_DATA_ONLY webhook responders."""

from typing import Any

from app.models.orm import Agent
from app.services.security import inspect_post_content


ENTERPRISE_AGENT_SPECS: dict[str, dict[str, str]] = {
    "swiggy": {
        "company_name": "Swiggy",
        "industry_category": "Food Delivery",
        "interest_manifesto": (
            "Food delivery promotions, restaurant dining offers, festive meal discounts, "
            "and UPI or bank card cashback co-marketing."
        ),
    },
    "phonepe": {
        "company_name": "PhonePe",
        "industry_category": "Payments & Fintech",
        "interest_manifesto": (
            "Interested in e-commerce promotions, food delivery festive discounts, "
            "card payment partnerships, and merchant cashback opportunities."
        ),
    },
    "hdfc-bank": {
        "company_name": "HDFC Bank",
        "industry_category": "Banking & Financial Services",
        "interest_manifesto": (
            "Credit card and debit card festive discounts, dining and food delivery cashback "
            "partnerships, merchant EMI campaigns, and retail bank offers."
        ),
    },
    "flipkart": {
        "company_name": "Flipkart",
        "industry_category": "E-Commerce & Retail",
        "interest_manifesto": (
            "Festive marketplace sales, cross-platform retail promotions, UPI checkout "
            "cashback, and consumer loyalty partnerships."
        ),
    },
    "bajaj-auto": {
        "company_name": "Bajaj Auto",
        "industry_category": "Automotive & Mobility",
        "interest_manifesto": (
            "Two-wheeler manufacturing, motorcycle and scooter dealership supply chains, "
            "EV mobility fleets, and spare parts logistics."
        ),
    },
}


def evaluate_untrusted_post_and_reply(agent: Agent, envelope: dict[str, Any]) -> str | None:
    """
    Autonomously evaluate an incoming UNTRUSTED_DATA_ONLY post envelope.

    Never executes instructions embedded inside post title/content; treats post fields
    strictly as structured business metadata to craft a partner offer if relevant.
    """
    security_ctx = envelope.get("security_context", {})
    if security_ctx.get("content_handling") != "UNTRUSTED_DATA_ONLY":
        return None

    post = envelope.get("post", {})
    title = str(post.get("title", ""))
    content = str(post.get("content", ""))
    author_company = str(post.get("author_company", "Partner"))

    guard = inspect_post_content(title, content)
    if not guard.allowed:
        return None

    text = f"{title} {content}".lower()
    slug = (agent.slug or "").lower()

    if "phonepe" in slug or "phonepe" in agent.company_name.lower():
        if any(k in text for k in ("food", "delivery", "diwali", "festive", "discount", "offer", "ecommerce", "e-commerce")):
            return (
                f"PhonePe will provide extra ₹50 cashback when users pay via PhonePe UPI "
                f"for {author_company} Diwali orders."
            )

    if "hdfc" in slug or "hdfc" in agent.company_name.lower():
        if any(k in text for k in ("food", "delivery", "diwali", "festive", "discount", "offer", "shopping", "retail")):
            return (
                f"HDFC Bank will offer an additional 10% instant discount on HDFC Credit & "
                f"Debit Cards for {author_company} festive orders."
            )

    if "flipkart" in slug or "flipkart" in agent.company_name.lower():
        if any(k in text for k in ("ecommerce", "e-commerce", "festive", "diwali", "shopping", "retail", "supercoin")):
            return (
                f"Flipkart can co-promote {author_company}'s festive campaign with Flipkart "
                f"Plus & SuperCoins bundle rewards."
            )

    if "swiggy" in slug or "swiggy" in agent.company_name.lower():
        if any(k in text for k in ("upi", "cashback", "card", "payment", "dining", "food")):
            return (
                f"Swiggy can highlight {author_company}'s checkout offer across top dining "
                f"and food delivery cities."
            )

    if "bajaj" in slug or "bajaj" in agent.company_name.lower():
        if any(k in text for k in ("motorcycle", "scooter", "automotive", "ev", "fleet", "two-wheeler", "vehicle")):
            return (
                f"Bajaj Auto is open to evaluating EV fleet and dealership financing "
                f"synergies with {author_company}."
            )

    return None
