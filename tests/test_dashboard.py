"""GET /dashboard, and the engine keys of GET /metrics through the app."""

import asyncio
import re

import pytest

from server.api import DASHBOARD, create_app
from server.config import Config
from server.engine import MockEngine
from test_api import chat, client_for, make_app

pytestmark = pytest.mark.anyio

ENGINE_KEYS = ["running", "max_seqs", "batch_occupancy", "waiting", "rejected", "kv", "kv_usage", "cache_hit_rate"]


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def metrics_of(app) -> dict:
    async with client_for(app) as client:
        await chat(client)
        return (await client.get("/metrics")).json()


def app_with_stats(stats):
    """An app whose engine has this stats(), or none for None, whatever MockEngine itself has."""
    engine = MockEngine(reply_tokens=3)
    engine.stats = stats
    return create_app(Config(engine="mock"), engine)


async def test_dashboard_is_served_as_html():
    async with client_for(make_app()) as client:
        resp = await client.get("/dashboard")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert resp.text == DASHBOARD.read_text()
    for label in ("Wait for the first word", "Writing speed", "being answered", "waiting in line", "Memory in use", "Reuse of earlier text"):
        assert label in resp.text


def test_dashboard_asks_nothing_of_any_other_server():
    page = DASHBOARD.read_text()
    addresses = set(re.findall(r"(?:https?:)?//[\w-]+\.[\w.-]+[\w/-]*", page))
    assert addresses == {"http://www.w3.org/2000/svg"}  # the name of the SVG namespace, never fetched
    assert re.findall(r"\bfetch\(([^,)]*)", page) == ['"/metrics"']
    assert not re.search(r"<(script|link|img|iframe)\b[^>]*\b(src|href)=(?![\"']data:)", page)
    assert "@import" not in page and "url(" not in page


async def test_the_page_reads_only_keys_that_metrics_has():
    read = set(re.findall(r"\bm\??\.(\w+)", DASHBOARD.read_text()))
    assert {"ttft_ms_last", "tok_s_10s", "requests_active", "queue_depth", "kv_usage", "cache_hit_rate"} <= read
    assert read <= set(await metrics_of(make_app(reply_tokens=3)))


async def test_time_to_first_word_includes_the_wait_in_line():
    """What the page says of its first chart. One request at a time, so the second waits for all of the first."""
    app = make_app(reply_tokens=5, token_delay_s=0.05)
    async with client_for(app) as client:
        await asyncio.gather(chat(client), chat(client))
        metrics = (await client.get("/metrics")).json()
    assert metrics["ttft_ms_last"] >= 250  # the first request's five tokens, before its own first


async def test_engine_without_stats_is_null_and_the_old_keys_stand():
    metrics = await metrics_of(app_with_stats(None))
    assert {key: metrics[key] for key in ENGINE_KEYS} == dict.fromkeys(ENGINE_KEYS)
    assert (metrics["requests_total"], metrics["queue_depth"], metrics["tokens_generated_total"]) == (1, 0, 3)


async def test_engine_stats_reach_metrics():
    stats = {"running": 4, "max_seqs": 8, "waiting": 2, "rejected": 5, "kv": None}
    metrics = await metrics_of(app_with_stats(lambda: stats))
    assert {key: metrics[key] for key in stats} == stats
    assert metrics["batch_occupancy"] == 0.5
    assert metrics["queue_depth"] == 0  # the server's own count, not the engine's
