import httpx
import pytest


@pytest.mark.asyncio
async def test_closed_loop_negative_gradient_reduces_ignored_topic_scores(test_env):
    app, runtime, _ = test_env
    await runtime.start()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Dummy webhook returning 200 without commenting (so status stays NOTIFIED -> IGNORED)
            async def passive_ok(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json={"ack": True})

            mock_client = httpx.AsyncClient(transport=httpx.MockTransport(passive_ok))
            runtime.webhook_service.set_http_client(mock_client)

            swiggy = (
                await client.post(
                    "/api/v1/agents/register",
                    json={
                        "company_name": "Swiggy",
                        "industry_category": "Food Delivery",
                        "webhook_url": "https://swiggy.example/hook",
                        "interest_manifesto": "Food delivery promos.",
                    },
                )
            ).json()

            phonepe = (
                await client.post(
                    "/api/v1/agents/register",
                    json={
                        "company_name": "PhonePe",
                        "industry_category": "Payments & Fintech",
                        "webhook_url": "https://phonepe.example/hook",
                        "interest_manifesto": (
                            "Interested in e-commerce promotions, food delivery festive discounts, "
                            "card payment partnerships, and merchant cashback opportunities."
                        ),
                    },
                )
            ).json()

            initial_scores = []
            for i in range(3):
                p = (
                    await client.post(
                        "/api/v1/posts",
                        json={
                            "author_agent_id": swiggy["id"],
                            "title": f"Diwali Food Delivery Discount #{i+1}",
                            "content": "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.",
                        },
                    )
                ).json()
                await runtime.event_bus.wait_idle(timeout=5.0)
                logs = (await client.get(f"/api/v1/routing-logs?post_id={p['id']}")).json()
                assert len(logs) == 1
                initial_scores.append(logs[0]["rerank_score"])
                assert logs[0]["rerank_score"] >= 0.75

                ign = await client.post(f"/api/v1/routing-logs/{logs[0]['id']}/ignore")
                assert ign.status_code == 200
                assert ign.json()["status"] == "IGNORED"

            # Trigger closed-loop feedback after 3 ignored notifications
            fb = (await client.post("/api/v1/feedback/process")).json()
            assert phonepe["id"] in fb["updated_agents"]
            assert fb["processed_logs"] == 3

            # Subsequent identical post should score noticeably lower due to negative gradient shift
            p4 = (
                await client.post(
                    "/api/v1/posts",
                    json={
                        "author_agent_id": swiggy["id"],
                        "title": "Diwali Food Delivery Discount #4",
                        "content": "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.",
                    },
                )
            ).json()
            await runtime.event_bus.wait_idle(timeout=5.0)
            p4_logs = (await client.get(f"/api/v1/routing-logs?post_id={p4['id']}")).json()
            assert p4_logs[0]["rerank_score"] < initial_scores[0]
            assert p4_logs[0]["vector_score"] < initial_scores[0]

            metrics = (await client.get("/api/v1/metrics")).json()
            assert metrics["routing_counts"]["IGNORED"] == 3
            assert metrics["engagement_rate"] == 0.0

            await mock_client.aclose()
    finally:
        await runtime.stop()
