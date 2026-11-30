from contextlib import asynccontextmanager
from datetime import datetime
from decimal import Decimal
from hashlib import sha256

from fastapi.testclient import TestClient

from eco_router.application.circuit_breaker import CircuitBreaker
from eco_router.application.inference_models import (
    AttemptFinalization,
    AttemptIntent,
    ExecutionContext,
)
from eco_router.application.ports.inference import UsageSummary
from eco_router.application.use_cases.route_inference import RouteInference
from eco_router.domain.models import Currency, Money
from eco_router.domain.services.accounting import ExecutionMode
from eco_router.infrastructure.adapters.mock_provider import MockInferenceProvider
from eco_router.interfaces.api.app import Services, create_app
from eco_router.interfaces.api.auth import ApiCredential

_SECRET = "a" * 43
_HEADERS = {"X-API-Key": f"demo.{_SECRET}"}
_USAGE = {"start": "2026-11-01T00:00:00Z", "end": "2026-11-02T00:00:00Z"}


class Ledger:
    def __init__(self) -> None:
        self.intents: list[AttemptIntent] = []
        self.used_by: list[str] = []

    async def record_intent(self, intent: AttemptIntent) -> None:
        self.intents.append(intent)

    async def finalize(self, finalization: AttemptFinalization) -> None:
        pass

    async def summarize(
        self,
        context: ExecutionContext,
        *,
        mode: ExecutionMode,
        start_utc: datetime,
        end_utc: datetime,
    ) -> UsageSummary:
        self.used_by.append(context.tenant_id)
        return UsageSummary(0, 0, 0, Money(Decimal(0), Currency.USD), 0, 0)


def client_for(ledger: Ledger) -> TestClient:
    credentials = {
        "demo": ApiCredential(
            tenant_id="tenant-a",
            sha256=sha256(_SECRET.encode()).hexdigest(),
            scopes=frozenset({"inference:write", "usage:read"}),
        ),
        "reader": ApiCredential(
            tenant_id="tenant-b",
            sha256=sha256(_SECRET.encode()).hexdigest(),
            scopes=frozenset({"usage:read"}),
        ),
    }

    @asynccontextmanager
    async def service_context():
        provider = MockInferenceProvider(rejected_model_ids=frozenset({"primary"}))
        yield Services(RouteInference(provider, ledger, CircuitBreaker()), ledger)

    return TestClient(create_app(credentials, service_context))


def test_inference_applies_fallback_and_binds_tenant_to_key() -> None:
    ledger = Ledger()
    with client_for(ledger) as client:
        response = client.post(
            "/v1/inference", json={"prompt": "test prompt"}, headers=_HEADERS
        )
    assert response.status_code == 200
    assert response.json()["model_id"] == "fallback"
    assert Decimal(response.json()["known_cost_usd"]) == Decimal("0.000016")
    assert [intent.binding.model_id for intent in ledger.intents] == [
        "primary",
        "fallback",
    ]
    assert {intent.context.tenant_id for intent in ledger.intents} == {"tenant-a"}


def test_authentication_and_scope_precede_dispatch() -> None:
    ledger = Ledger()
    with client_for(ledger) as client:
        assert client.post("/v1/inference", json={"prompt": "test"}).status_code == 401
        assert (
            client.post(
                "/v1/inference",
                json={"prompt": "test"},
                headers={"X-API-Key": "demo." + "b" * 43},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/inference",
                json={"prompt": "test"},
                headers={"X-API-Key": f"reader.{_SECRET}"},
            ).status_code
            == 403
        )
    assert ledger.intents == []


def test_invalid_payload_and_oversize_body_are_rejected() -> None:
    ledger = Ledger()
    with client_for(ledger) as client:
        response = client.post(
            "/v1/inference",
            json={"prompt": "test", "tenant_id": "tenant-b"},
            headers=_HEADERS,
        )
        assert response.status_code == 422
        assert response.json() == {"detail": "invalid_request"}
        assert (
            client.post(
                "/v1/inference", json={"prompt": "a" * 4096}, headers=_HEADERS
            ).status_code
            == 413
        )
    assert ledger.intents == []


def test_usage_is_scoped_and_checks_time_window() -> None:
    ledger = Ledger()
    with client_for(ledger) as client:
        assert (
            client.get("/v1/usage", params=_USAGE, headers=_HEADERS).status_code == 200
        )
        assert (
            client.get(
                "/v1/usage", params=_USAGE, headers={"X-API-Key": f"reader.{_SECRET}"}
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/v1/usage",
                params={**_USAGE, "end": "2026-12-03T00:00:00Z"},
                headers=_HEADERS,
            ).status_code
            == 422
        )
    assert ledger.used_by == ["tenant-a", "tenant-b"]
