# EcoRouter HTTP demo

| Method and path | API key scope | Result |
| --- | --- | --- |
| `POST /v1/inference` | `inference:write` | Run simulated inference and return output, model, execution ID and cost. |
| `GET /v1/usage?start=…&end=…` | `usage:read` | Summarize the authenticated tenant over a half-open time interval of up to 31 days. |
| `GET /health/live` | Public | Check that the HTTP process is serving requests. |

The demo primary produces a repeatable transient rejection. The fallback returns
a synthetic response. The server sets routing policy, mode, deadline, budget and
tenant. Inference accepts a JSON body up to 4096 bytes containing `prompt` and
an optional `max_output_tokens` between 1 and 128. Usage timestamps require a
timezone. Monetary values are decimal strings in USD.

## Run locally

Install with `make install`. Point `ECOROUTER_DATABASE_URL` at an accessible
development PostgreSQL database, then run `.venv/bin/alembic upgrade head`.

In Bash, generate a demo key and export only its verifier to the server:

```bash
mapfile -t demo_credentials < <(.venv/bin/python - <<'PY'
import hashlib
import json
import secrets

secret = secrets.token_urlsafe(32)
print(f"demo.{secret}")
print(json.dumps({"demo": {
    "tenant_id": "demo-tenant",
    "sha256": hashlib.sha256(secret.encode()).hexdigest(),
    "scopes": ["inference:write", "usage:read"],
}}))
PY
)
demo_api_key="${demo_credentials[0]}"
export ECOROUTER_API_KEY_VERIFIERS="${demo_credentials[1]}"
unset demo_credentials
.venv/bin/uvicorn eco_router.interfaces.api.app:create_demo_app \
  --factory --host 127.0.0.1 --port 8000 &
demo_server_pid=$!
```

Once startup completes, try a request in the same shell:

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/inference \
  -H "X-API-Key: $demo_api_key" -H 'Content-Type: application/json' \
  --data '{"prompt":"Summarize this example","max_output_tokens":16}'
```

OpenAPI is available at `http://127.0.0.1:8000/docs`. Stop the demo with
`kill "$demo_server_pid"`. For network exposure, terminate TLS at the ingress and
apply request timeouts and rate limits there. Keep keys in the client secret
store and configure only key identifiers, verifiers, tenants and scopes on the server.
