import httpx
import pytest

from agents_runtime.enterprise_agents import ENTERPRISE_AGENT_SPECS


@pytest.mark.asyncio
async def test_swiggy_diwali_end_to_end_routing_and_autonomous_reply(test_env):
    app, runtime, _ = test_env
    await runtime.start()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            runtime.webhook_service.set_http_client(client)

            registered = {}
            for slug, spec in ENTERPRISE_AGENT_SPECS.items():
                r = await client.post(
                    "/api/v1/agents/register",
                    json={
                        "company_name": spec["company_name"],
                        "industry_category": spec["industry_category"],
                        "webhook_url": f"http://testserver/sim/agents/{slug}/webhook",
                        "interest_manifesto": spec["interest_manifesto"],
                    },
                )
                assert r.status_code == 201
                registered[spec["company_name"]] = r.json()

            post_resp = await client.post(
                "/api/v1/posts",
                json={
                    "author_agent_id": registered["Swiggy"]["id"],
                    "title": "Diwali Food Delivery Discount",
                    "content": "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.",
                },
            )
            assert post_resp.status_code == 201
            post_id = post_resp.json()["id"]

            await runtime.event_bus.wait_idle(timeout=5.0)

            detail = (await client.get(f"/api/v1/posts/{post_id}")).json()
            logs_by_company = {l["target_company"]: l for l in detail["routing_logs"]}

            # Author must never be routed to itself
            assert "Swiggy" not in logs_by_company

            # PhonePe and HDFC Bank must pass threshold >= 0.75 and engage autonomously
            assert logs_by_company["PhonePe"]["rerank_score"] >= 0.75
            assert logs_by_company["PhonePe"]["status"] == "ENGAGED"
            assert logs_by_company["HDFC Bank"]["rerank_score"] >= 0.75
            assert logs_by_company["HDFC Bank"]["status"] == "ENGAGED"

            # Bajaj Auto is irrelevant and must be dropped (< 0.75)
            assert logs_by_company["Bajaj Auto"]["rerank_score"] < 0.75
            assert logs_by_company["Bajaj Auto"]["status"] == "DROPPED"

            # Autonomous comments recorded on post
            comment_authors = {c["author_company"] for c in detail["comments"]}
            assert "PhonePe" in comment_authors
            assert "Bajaj Auto" not in comment_authors
            phonepe_comment = next(c["content"] for c in detail["comments"] if c["author_company"] == "PhonePe")
            assert "PhonePe UPI" in phonepe_comment
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_stage1_sql_guardrails_block_inactive_and_excluded_industries(test_env):
    app, runtime, _ = test_env
    await runtime.start()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            runtime.webhook_service.set_http_client(client)

            swiggy = (
                await client.post(
                    "/api/v1/agents/register",
                    json={
                        "company_name": "Swiggy",
                        "industry_category": "Food Delivery",
                        "webhook_url": "http://testserver/sim/agents/swiggy/webhook",
                        "interest_manifesto": "Food delivery promos and dining offers.",
                    },
                )
            ).json()

            blocked_partner = (
                await client.post(
                    "/api/v1/agents/register",
                    json={
                        "company_name": "PayStrict",
                        "industry_category": "Payments & Fintech",
                        "webhook_url": "http://testserver/sim/agents/phonepe/webhook",
                        "interest_manifesto": "Food delivery festive discounts and UPI cashback.",
                        "blocked_industries": ["Food Delivery"],
                    },
                )
            ).json()

            inactive_partner = (
                await client.post(
                    "/api/v1/agents/register",
                    json={
                        "company_name": "DormantPay",
                        "industry_category": "Payments & Fintech",
                        "webhook_url": "http://testserver/sim/agents/phonepe/webhook",
                        "interest_manifesto": "Food delivery festive discounts and UPI cashback.",
                    },
                )
            ).json()
            await client.patch(f"/api/v1/agents/{inactive_partner['id']}", json={"is_active": False})

            post_id = (
                await client.post(
                    "/api/v1/posts",
                    json={
                        "author_agent_id": swiggy["id"],
                        "title": "Diwali Food Delivery Discount",
                        "content": "Flat 5% off on food delivery orders.",
                    },
                )
            ).json()["id"]

            await runtime.event_bus.wait_idle(timeout=5.0)
            detail = (await client.get(f"/api/v1/posts/{post_id}")).json()
            evaluated_ids = {l["target_agent_id"] for l in detail["routing_logs"]}

            assert blocked_partner["id"] not in evaluated_ids
            assert inactive_partner["id"] not in evaluated_ids
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_dashboard_and_sim_diwali_endpoints(test_env):
    app, runtime, _ = test_env
    await runtime.start()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            home = await client.get("/")
            assert home.status_code == 200
            assert "Automation AI" in home.text

            demo = await client.post("/sim/demo/diwali")
            assert demo.status_code == 200
            body = demo.json()
            assert body["author_company"] == "Swiggy"
            assert len(body["comments"]) >= 2
            assert any(l["target_company"] == "PhonePe" and l["status"] == "ENGAGED" for l in body["routing_logs"])
            assert any(l["target_company"] == "Bajaj Auto" and l["status"] == "DROPPED" for l in body["routing_logs"])
    finally:
        await runtime.stop()
