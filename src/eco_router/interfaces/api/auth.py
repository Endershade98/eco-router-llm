import hashlib
import re
from collections.abc import Mapping
from hmac import compare_digest
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

type Scope = Literal["inference:write", "usage:read"]
type Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]

_KEY = re.compile(r"([A-Za-z0-9_-]{1,64})\.([A-Za-z0-9_-]{43})")


class ApiCredential(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: Identifier
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    scopes: frozenset[Scope] = Field(min_length=1)


def authenticate(
    raw_key: str | None, credentials: Mapping[str, ApiCredential]
) -> ApiCredential | None:
    if raw_key is None or len(raw_key) > 108:
        return None
    match = _KEY.fullmatch(raw_key)
    if match is None:
        return None
    key_id, secret = match.groups()
    credential = credentials.get(key_id)
    expected = credential.sha256 if credential is not None else "0" * 64
    digest = hashlib.sha256(secret.encode("ascii")).hexdigest()
    return credential if compare_digest(digest, expected) else None
