import asyncio
import json
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from eco_router.application.circuit_breaker import CircuitBreaker
from eco_router.application.inference_models import (
    AttemptAccountingError,
    AttemptFinalization,
    AttemptIntent,
    ExecutionContext,
    ExecutionLimits,
    ExecutionStatus,
    InferenceRequest,
    ModelBinding,
    ProviderCall,
    ProviderOutcome,
    ProviderOutcomeKind,
)
from eco_router.application.use_cases.route_inference import RouteInference
from eco_router.domain.models import (
    CatalogSnapshot,
    Currency,
    ModelSnapshot,
    Money,
    PricingSnapshot,
    QualityRating,
    TokenUsage,
)
from eco_router.domain.services.accounting import (
    AttemptStatus,
    AttemptUsage,
    Baseline,
    ExecutionMode,
    UsageSource,
)
from eco_router.domain.services.routing import (
    CandidateTokenBounds,
    RankedCandidate,
    RoutingConstraints,
    RoutingPolicy,
)
from eco_router.infrastructure.adapters.mock_provider import MockInferenceProvider
from eco_router.infrastructure.persistence.postgres import (
    PostgresAttemptLedger,
    postgres_pool,
)
from eco_router.interfaces.api.app import create_demo_app

pytestmark = pytest.mark.integration


@pytest.fixture
def database_url(monkeypatch):
    dsn = os.getenv("ECOROUTER_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip(
            "ECOROUTER_TEST_DATABASE_URL is required for PostgreSQL integration"
        )

    schema = f"test_{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        create_schema = sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
        admin.execute(create_schema)
        try:
            isolated = make_conninfo(dsn, options=f"-c search_path={schema}")
            monkeypatch.setenv("ECOROUTER_DATABASE_URL", isolated)
            command.upgrade(
                Config(str(Path(__file__).resolve().parents[2] / "alembic.ini")), "head"
            )
            yield isolated
        finally:
            admin.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


def test_ledger_survives_reconnection_and_preserves_tenant_and_mode(database_url):
    async def exercise():
        start = datetime.now(UTC) - timedelta(minutes=1)
        end = start + timedelta(minutes=2)
        context = ExecutionContext("tenant-a", "execution-a", ExecutionMode.SIMULATED)
        other_tenant = replace(context, tenant_id="tenant-b")
        live = replace(context, execution_id="live", mode=ExecutionMode.LIVE)
        intent = build_intent(context)
        pricing = intent.pricing
        attempt = AttemptUsage(
            intent.attempt_id,
            pricing,
            AttemptStatus.SUCCEEDED,
            UsageSource.SIMULATED,
            TokenUsage(2, 1),
        )
        finalization = AttemptFinalization(
            context, attempt, ProviderOutcomeKind.SUCCEEDED, True
        )

        async with postgres_pool(database_url, max_size=1) as pool:
            ledger = PostgresAttemptLedger(pool)
            await ledger.record_intent(intent)
            with pytest.raises(AttemptAccountingError, match="duplicate"):
                await ledger.record_intent(intent)
            await ledger.record_intent(replace(intent, context=other_tenant))
            await ledger.record_intent(replace(intent, context=live))
            await ledger.finalize(finalization)
            await ledger.finalize(finalization)
            changed = replace(attempt, usage=TokenUsage(2, 2))
            with pytest.raises(AttemptAccountingError, match="conflicting"):
                await ledger.finalize(replace(finalization, attempt=changed))

        async with postgres_pool(database_url, max_size=1) as pool:
            ledger = PostgresAttemptLedger(pool)
            summary = await ledger.summarize(
                context, mode=context.mode, start_utc=start, end_utc=end
            )
            assert summary.attempts == 1
            assert summary.known_input_tokens == 2
            assert summary.known_output_tokens == 1
            assert summary.known_cost == Money(Decimal("0.000008"), Currency.USD)
            assert summary.unresolved_attempts == 0
            other = await ledger.summarize(
                other_tenant, mode=context.mode, start_utc=start, end_utc=end
            )
            assert other.attempts == other.unresolved_attempts == 1
            assert other.known_cost == Money(Decimal(0), Currency.USD)
            live_summary = await ledger.summarize(
                context, mode=live.mode, start_utc=start, end_utc=end
            )
            assert live_summary.attempts == live_summary.unresolved_attempts == 1
            outside = await ledger.summarize(
                context,
                mode=context.mode,
                start_utc=end,
                end_utc=end + timedelta(minutes=1),
            )
            assert outside.attempts == 0

    asyncio.run(exercise())


def build_intent(context: ExecutionContext) -> AttemptIntent:
    price = PricingSnapshot(
        "price", "primary", Currency.USD, Decimal("2"), Decimal("4")
    )
    candidate = RankedCandidate(
        "primary",
        price.snapshot_id,
        95,
        TokenUsage(2, 2),
        Money(Decimal("0.000012"), Currency.USD),
        20,
        9_500,
    )
    return AttemptIntent(
        context, "attempt", ModelBinding("primary", "mock"), candidate, price
    )


def test_concurrent_duplicate_intents_persist_one_row(database_url: str) -> None:
    async def exercise() -> None:
        context = ExecutionContext("tenant-a", "concurrent", ExecutionMode.SIMULATED)
        intent = build_intent(context)
        async with postgres_pool(database_url, min_size=2, max_size=2) as pool:
            ledger = PostgresAttemptLedger(pool)
            results = await asyncio.gather(
                ledger.record_intent(intent),
                ledger.record_intent(intent),
                return_exceptions=True,
            )
            assert sum(result is None for result in results) == 1
            (error,) = [result for result in results if result is not None]
            assert isinstance(error, AttemptAccountingError)
            assert "duplicate" in str(error)

            async with pool.connection() as connection:
                cursor = await connection.execute(
                    "SELECT status, dispatched FROM inference_attempt"
                )
                assert await cursor.fetchall() == [("pending", None)]

    asyncio.run(exercise())


def test_conflicting_concurrent_finalizations_keep_one_outcome(
    database_url: str,
) -> None:
    async def exercise() -> None:
        context = ExecutionContext("tenant-a", "concurrent", ExecutionMode.SIMULATED)
        intent = build_intent(context)
        finalizations = tuple(
            AttemptFinalization(
                context,
                AttemptUsage(
                    intent.attempt_id,
                    intent.pricing,
                    AttemptStatus.SUCCEEDED,
                    UsageSource.SIMULATED,
                    TokenUsage(2, output_tokens),
                ),
                ProviderOutcomeKind.SUCCEEDED,
                True,
            )
            for output_tokens in (1, 2)
        )
        async with postgres_pool(database_url, min_size=2, max_size=2) as pool:
            ledger = PostgresAttemptLedger(pool)
            await ledger.record_intent(intent)
            results = await asyncio.gather(
                *(ledger.finalize(item) for item in finalizations),
                return_exceptions=True,
            )
            (winner,) = [i for i, result in enumerate(results) if result is None]
            loser = results[1 - winner]
            assert isinstance(loser, AttemptAccountingError)
            assert "conflicting" in str(loser)
            await ledger.finalize(finalizations[winner])

            async with pool.connection() as connection:
                cursor = await connection.execute(
                    "SELECT status, output_tokens, cost FROM inference_attempt"
                )
                expected = (Decimal("0.000008"), Decimal("0.000012"))
                assert await cursor.fetchall() == [
                    ("succeeded", winner + 1, expected[winner])
                ]

    asyncio.run(exercise())


def test_summary_includes_exact_start_and_excludes_exact_end(
    database_url: str,
) -> None:
    async def exercise() -> None:
        context = ExecutionContext("tenant-a", "boundary", ExecutionMode.SIMULATED)
        boundary = datetime(2026, 1, 1, 12, tzinfo=UTC)
        minute = timedelta(minutes=1)
        async with postgres_pool(database_url, max_size=1) as pool:
            ledger = PostgresAttemptLedger(pool)
            await ledger.record_intent(build_intent(context))
            async with pool.connection() as connection:
                await connection.execute(
                    "UPDATE inference_attempt SET created_at = %s", (boundary,)
                )

            previous = await ledger.summarize(
                context,
                mode=context.mode,
                start_utc=boundary - minute,
                end_utc=boundary,
            )
            current = await ledger.summarize(
                context,
                mode=context.mode,
                start_utc=boundary,
                end_utc=boundary + minute,
            )

        assert previous.attempts == previous.unresolved_attempts == 0
        assert current.attempts == current.unresolved_attempts == 1

    asyncio.run(exercise())


def test_mock_rejection_routes_to_fallback_and_persists_cost(
    database_url: str,
) -> None:
    async def exercise() -> None:
        context = ExecutionContext("tenant-a", "fallback", ExecutionMode.SIMULATED)
        primary = build_intent(context).pricing
        fallback = replace(primary, model_id="fallback", snapshot_id="fallback-price")
        models = tuple(
            ModelSnapshot(
                model_id=price.model_id,
                capabilities=frozenset({"text"}),
                quality_ratings=(QualityRating("summary", quality, "fixture"),),
                available=True,
                pricing=price,
                estimated_latency_ms=20,
                context_window_tokens=4,
                max_output_tokens=2,
            )
            for price, quality in ((primary, 95), (fallback, 85))
        )
        cap = Money(Decimal("0.000012"), Currency.USD)
        dispatched: list[str] = []

        class RecordingMockProvider(MockInferenceProvider):
            async def generate(self, call: ProviderCall) -> ProviderOutcome:
                dispatched.append(call.binding.model_id)
                return await super().generate(call)

        provider = RecordingMockProvider(rejected_model_ids=frozenset({"primary"}))
        async with postgres_pool(database_url, max_size=1) as pool:
            ledger = PostgresAttemptLedger(pool)
            request = InferenceRequest(
                context=context,
                prompt="Summarize this",
                constraints=RoutingConstraints(
                    "summary", 80, frozenset({"text"}), cap, 50
                ),
                catalog=CatalogSnapshot("demo", models),
                token_bounds=tuple(
                    CandidateTokenBounds(model.model_id, TokenUsage(2, 2))
                    for model in models
                ),
                bindings=tuple(
                    ModelBinding(model.model_id, "mock") for model in models
                ),
                policy=RoutingPolicy("demo", 1, 0, 0, Decimal("1"), 100),
                baseline=Baseline("summary", fallback, 2),
                limits=ExecutionLimits(
                    4, cap, asyncio.get_running_loop().time() + 15, 5
                ),
            )
            route = RouteInference(provider, ledger, CircuitBreaker())
            result = await route.execute(request)
            assert dispatched == ["primary", "fallback"]
            primary_attempt, fallback_attempt = result.attempts
            assert primary_attempt.status is AttemptStatus.FAILED
            assert primary_attempt.cost == Money(Decimal(0), Currency.USD)
            assert fallback_attempt.status is AttemptStatus.SUCCEEDED
            assert fallback_attempt.cost == result.accounting.known_routed_cost
            assert [attempt.pricing.model_id for attempt in result.attempts] == [
                "primary",
                "fallback",
            ]
            assert result.status is ExecutionStatus.SUCCEEDED
            assert result.model_id == "fallback"
            assert result.accounting.known_routed_cost == cap

            async with pool.connection() as connection:
                cursor = await connection.execute(
                    "SELECT model_id, status, dispatched, cost "
                    "FROM inference_attempt ORDER BY model_id"
                )
                assert await cursor.fetchall() == [
                    ("fallback", "succeeded", True, Decimal("0.000012")),
                    ("primary", "failed", True, Decimal("0")),
                ]

    asyncio.run(exercise())


def test_http_inference_and_usage_are_isolated_by_tenant(
    database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ECOROUTER_DATABASE_URL", database_url)
    secrets = {"alpha": "a" * 43, "beta": "b" * 43}
    monkeypatch.setenv(
        "ECOROUTER_API_KEY_VERIFIERS",
        json.dumps(
            {
                key_id: {
                    "tenant_id": key_id,
                    "sha256": sha256(secret.encode()).hexdigest(),
                    "scopes": ["inference:write", "usage:read"],
                }
                for key_id, secret in secrets.items()
            }
        ),
    )
    alpha_key = {"X-API-Key": f"alpha.{secrets['alpha']}"}
    beta_key = {"X-API-Key": f"beta.{secrets['beta']}"}
    start = datetime.now(UTC) - timedelta(minutes=1)
    window = {
        "start": start.isoformat(),
        "end": (start + timedelta(minutes=2)).isoformat(),
    }

    with TestClient(create_demo_app()) as client:
        inference = client.post(
            "/v1/inference", json={"prompt": "test request"}, headers=alpha_key
        )
        assert inference.status_code == 200
        assert inference.json()["model_id"] == "fallback"

        alpha_usage = client.get("/v1/usage", params=window, headers=alpha_key)
        beta_usage = client.get("/v1/usage", params=window, headers=beta_key)

    assert alpha_usage.status_code == beta_usage.status_code == 200
    assert alpha_usage.json()["attempts"] == 2
    assert Decimal(alpha_usage.json()["known_cost_usd"]) == Decimal(
        inference.json()["known_cost_usd"]
    )
    assert beta_usage.json()["attempts"] == 0
    assert Decimal(beta_usage.json()["known_cost_usd"]) == Decimal(0)
