import asyncio
import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, timedelta
from decimal import Decimal
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from psycopg import OperationalError
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)

from eco_router.application.circuit_breaker import CircuitBreaker
from eco_router.application.inference_models import (
    AttemptAccountingError,
    ExecutionContext,
    ExecutionLimits,
    ExecutionStatus,
    InferenceRequest,
    ModelBinding,
    ProviderContractError,
)
from eco_router.application.ports.inference import UsageAnalytics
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
from eco_router.domain.services.accounting import Baseline, ExecutionMode
from eco_router.domain.services.routing import (
    CandidateTokenBounds,
    RoutingConstraints,
    RoutingPolicy,
)
from eco_router.infrastructure.adapters.mock_provider import MockInferenceProvider
from eco_router.infrastructure.persistence.postgres import (
    PostgresAttemptLedger,
    postgres_pool,
)
from eco_router.interfaces.api.auth import (
    ApiCredential,
    Identifier,
    Scope,
    authenticate,
)

_MAX_BODY_BYTES = 4096
_MAX_USAGE_WINDOW = timedelta(days=31)
_API_KEY = APIKeyHeader(name="X-API-Key", auto_error=False)
_MODE = ExecutionMode.SIMULATED
_STATUS_CODES = {
    ExecutionStatus.NO_ELIGIBLE_MODEL: 422,
    ExecutionStatus.NO_ADMISSIBLE_ATTEMPT: 503,
    ExecutionStatus.ATTEMPTS_EXHAUSTED: 502,
    ExecutionStatus.DEADLINE_EXCEEDED: 504,
    ExecutionStatus.BUDGET_EXCEEDED: 422,
}
_TASK = "summary"
_TEXT = frozenset({"text"})
_ATTEMPT_COST = Money(Decimal("0.01"), Currency.USD)
_POLICY = RoutingPolicy("demo-v1", 1, 0, 0, Decimal("0.01"), 100)


class InferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: Annotated[str, Field(min_length=1, max_length=4096)]
    max_output_tokens: Annotated[int, Field(strict=True, ge=1, le=128)] = 32


class InferenceResponse(BaseModel):
    execution_id: str
    model_id: str
    output: str
    known_cost_usd: Decimal
    unresolved_attempts: int


class UsageResponse(BaseModel):
    attempts: int
    known_input_tokens: int
    known_output_tokens: int
    known_cost_usd: Decimal
    estimated_attempts: int
    unresolved_attempts: int


@dataclass(frozen=True, slots=True)
class Services:
    inference: RouteInference
    analytics: UsageAnalytics


def _demo_catalog() -> CatalogSnapshot:
    models = tuple(
        ModelSnapshot(
            model_id,
            _TEXT,
            (QualityRating(_TASK, quality, "demo-fixture-v1"),),
            True,
            PricingSnapshot(
                f"{model_id}-v1", model_id, Currency.USD, Decimal(2), Decimal(4)
            ),
            20,
            4096,
            128,
        )
        for model_id, quality in (("primary", 95), ("fallback", 85))
    )
    return CatalogSnapshot("demo-v1", models)


_CATALOG = _demo_catalog()
_BINDINGS = tuple(ModelBinding(model.model_id, "mock") for model in _CATALOG.models)
_BASELINE = PricingSnapshot(
    "baseline-v1", "baseline", Currency.USD, Decimal(2), Decimal(4)
)


async def _read_inference_input(request: Request) -> InferenceInput:
    media_type = request.headers.get("content-type", "").partition(";")[0]
    if media_type.strip().lower() != "application/json":
        raise HTTPException(415, "unsupported_media_type")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_BODY_BYTES:
            raise HTTPException(413, "request_too_large")
        body.extend(chunk)
    try:
        return InferenceInput.model_validate_json(body)
    except ValidationError:
        raise HTTPException(422, "invalid_request") from None


def _require_scope(credential: ApiCredential, scope: Scope) -> None:
    if scope not in credential.scopes:
        raise HTTPException(403, "insufficient_scope")


def create_app(
    credentials: Mapping[str, ApiCredential],
    service_context: Callable[[], AbstractAsyncContextManager[Services]],
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        async with service_context() as services:
            application.state.services = services
            yield

    app = FastAPI(title="EcoRouter", version="0.1.0", lifespan=lifespan)
    configured_keys = dict(credentials)

    async def principal(
        key: Annotated[str | None, Security(_API_KEY)],
    ) -> ApiCredential:
        credential = authenticate(key, configured_keys)
        if credential is None:
            raise HTTPException(
                401, "invalid_api_key", headers={"WWW-Authenticate": "APIKey"}
            )
        return credential

    def services(request: Request) -> Services:
        result: Services = request.app.state.services
        return result

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "invalid_request"}, status_code=422)

    @app.get("/health/live", include_in_schema=False)
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/v1/inference",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {"schema": InferenceInput.model_json_schema()}
                },
            }
        },
    )
    async def inference(
        request: Request,
        credential: Annotated[ApiCredential, Depends(principal)],
        backend: Annotated[Services, Depends(services)],
    ) -> InferenceResponse:
        _require_scope(credential, "inference:write")
        payload = await _read_inference_input(request)
        context = ExecutionContext(credential.tenant_id, uuid4().hex, _MODE)
        maximum = TokenUsage(len(payload.prompt.split()), payload.max_output_tokens)
        plan = InferenceRequest(
            context,
            payload.prompt,
            RoutingConstraints(_TASK, 80, _TEXT, _ATTEMPT_COST, 100),
            _CATALOG,
            tuple(
                CandidateTokenBounds(model.model_id, maximum)
                for model in _CATALOG.models
            ),
            _BINDINGS,
            _POLICY,
            Baseline(_TASK, _BASELINE, maximum.input_tokens),
            ExecutionLimits(
                8192,
                Money(Decimal("0.02"), Currency.USD),
                asyncio.get_running_loop().time() + 5,
                2,
            ),
        )
        try:
            result = await backend.inference.execute(plan)
        except AttemptAccountingError:
            raise HTTPException(503, "accounting_unavailable") from None
        except ProviderContractError:
            raise HTTPException(502, "provider_contract_error") from None
        if result.status is not ExecutionStatus.SUCCEEDED:
            raise HTTPException(_STATUS_CODES[result.status], result.status.value)
        assert result.model_id is not None
        assert result.output is not None
        return InferenceResponse(
            execution_id=context.execution_id,
            model_id=result.model_id,
            output=result.output,
            known_cost_usd=result.accounting.known_routed_cost.amount,
            unresolved_attempts=len(result.accounting.unresolved_attempt_ids),
        )

    @app.get("/v1/usage")
    async def usage(
        start: AwareDatetime,
        end: AwareDatetime,
        credential: Annotated[ApiCredential, Depends(principal)],
        backend: Annotated[Services, Depends(services)],
    ) -> UsageResponse:
        _require_scope(credential, "usage:read")
        start_utc, end_utc = start.astimezone(UTC), end.astimezone(UTC)
        if not timedelta(0) < end_utc - start_utc <= _MAX_USAGE_WINDOW:
            raise HTTPException(422, "invalid_usage_window")
        try:
            summary = await backend.analytics.summarize(
                ExecutionContext(credential.tenant_id, uuid4().hex, _MODE),
                mode=_MODE,
                start_utc=start_utc,
                end_utc=end_utc,
            )
        except OperationalError:
            raise HTTPException(503, "accounting_unavailable") from None
        return UsageResponse(
            attempts=summary.attempts,
            known_input_tokens=summary.known_input_tokens,
            known_output_tokens=summary.known_output_tokens,
            known_cost_usd=summary.known_cost.amount,
            estimated_attempts=summary.estimated_attempts,
            unresolved_attempts=summary.unresolved_attempts,
        )

    return app


def create_demo_app() -> FastAPI:
    database_url = os.environ["ECOROUTER_DATABASE_URL"]
    credentials = TypeAdapter(dict[Identifier, ApiCredential]).validate_json(
        os.environ["ECOROUTER_API_KEY_VERIFIERS"]
    )
    if not credentials:
        raise ValueError("configure at least one API credential")

    @asynccontextmanager
    async def service_context() -> AsyncIterator[Services]:
        async with postgres_pool(database_url) as pool:
            ledger = PostgresAttemptLedger(pool)
            provider = MockInferenceProvider(rejected_model_ids=frozenset({"primary"}))
            yield Services(RouteInference(provider, ledger, CircuitBreaker()), ledger)

    return create_app(credentials, service_context)
