"""Signed, session-bound source-disclosure grants for ordinary serving.

This module is deliberately not wired into the serving API. Callers must obtain
trusted issuer keys and a live revocation lookup from their trusted runtime
configuration before using the verifier.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_DIGEST_PATTERN = r"^sha256:[0-9a-f]{64}$"
_LIMIT_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_.-]{0,99}$")
_VERIFIED_DECISION_SEAL = object()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _digest(value: object) -> str:
    return "sha256:" + hashlib.sha256(_canonical_json(value)).hexdigest()


class ServingDisclosureLimit(BaseModel):
    """One named upper bound granted for a serving disclosure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=100)
    value: int = Field(ge=0, le=1_000_000_000_000, strict=True)

    @field_validator("name")
    @classmethod
    def _name_is_stable(cls, value: str) -> str:
        if not _LIMIT_NAME_PATTERN.fullmatch(value):
            raise ValueError("disclosure limit name is not canonical")
        return value


class ServingDisclosureBinding(BaseModel):
    """The exact live serving context covered by an operator grant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str = Field(min_length=1, max_length=300)
    session_nonce_digest: str = Field(pattern=_DIGEST_PATTERN)
    active_generation_id: str = Field(min_length=1, max_length=300)
    active_generation_digest: str = Field(pattern=_DIGEST_PATTERN)
    application_id: str = Field(min_length=1, max_length=300)
    application_digest: str = Field(pattern=_DIGEST_PATTERN)
    application_body_digest: str = Field(pattern=_DIGEST_PATTERN)
    feature_id: str = Field(min_length=1, max_length=300)
    feature_digest: str = Field(pattern=_DIGEST_PATTERN)
    semantic_profile_id: str = Field(min_length=1, max_length=300)
    semantic_profile_digest: str = Field(pattern=_DIGEST_PATTERN)
    retrieval_profile_id: str = Field(min_length=1, max_length=300)
    retrieval_profile_digest: str = Field(pattern=_DIGEST_PATTERN)
    provider_id: str = Field(min_length=1, max_length=300)
    model_id: str = Field(min_length=1, max_length=300)
    source_class: str = Field(min_length=1, max_length=200)
    corpus_digest: str = Field(pattern=_DIGEST_PATTERN)
    access_scope_digest: str = Field(pattern=_DIGEST_PATTERN)
    purpose: str = Field(min_length=1, max_length=500)
    limits: tuple[ServingDisclosureLimit, ...] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _limits_are_unique_and_sorted(self) -> ServingDisclosureBinding:
        names = tuple(item.name for item in self.limits)
        if names != tuple(sorted(names)) or len(names) != len(set(names)):
            raise ValueError("disclosure limits must have unique sorted names")
        return self

    @classmethod
    def with_limits(
        cls,
        *,
        limits: Mapping[str, int],
        **bindings: object,
    ) -> ServingDisclosureBinding:
        """Build a canonical binding from named integer limits."""

        payload = dict(bindings)
        payload["limits"] = tuple(
            ServingDisclosureLimit(name=name, value=value)
            for name, value in sorted(limits.items())
        )
        return cls.model_validate(payload)

    @property
    def binding_digest(self) -> str:
        return _digest(self.model_dump(mode="json"))


class ServingDisclosureGrantPayload(BaseModel):
    """Signed grant claims, including explicit allow or deny decisions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["ragi-serving-disclosure-grant.v1"] = (
        "ragi-serving-disclosure-grant.v1"
    )
    issuer_id: str = Field(min_length=1, max_length=300)
    grant_id: str = Field(min_length=1, max_length=300)
    decision: Literal["allow", "deny"]
    issued_at: datetime
    expires_at: datetime
    binding: ServingDisclosureBinding

    @field_validator("issued_at", "expires_at")
    @classmethod
    def _timestamps_are_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("serving disclosure grant timestamps must include a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _expiry_follows_issue(self) -> ServingDisclosureGrantPayload:
        if self.expires_at <= self.issued_at:
            raise ValueError("serving disclosure grant expiry must follow issue time")
        return self


class ServingDisclosureGrant(BaseModel):
    """A grant envelope whose payload is signed by a trusted Ed25519 issuer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    payload: ServingDisclosureGrantPayload
    signature: str = Field(min_length=80, max_length=100)

    @property
    def grant_digest(self) -> str:
        return _digest(self.model_dump(mode="json"))


class ServingDisclosureGrantIssuer:
    """Issue grants using a private key held by an explicitly trusted issuer."""

    def __init__(self, *, issuer_id: str, private_key: Ed25519PrivateKey) -> None:
        if not issuer_id.strip():
            raise ValueError("serving disclosure issuer ID must not be empty")
        if not isinstance(private_key, Ed25519PrivateKey):
            raise TypeError("serving disclosure issuer requires an Ed25519 private key")
        self._issuer_id = issuer_id
        self._private_key = private_key

    @property
    def issuer_id(self) -> str:
        return self._issuer_id

    def issue(
        self,
        *,
        grant_id: str,
        binding: ServingDisclosureBinding,
        expires_at: datetime,
        decision: Literal["allow", "deny"] = "allow",
        issued_at: datetime | None = None,
    ) -> ServingDisclosureGrant:
        payload = ServingDisclosureGrantPayload(
            issuer_id=self._issuer_id,
            grant_id=grant_id,
            decision=decision,
            issued_at=issued_at or datetime.now(UTC),
            expires_at=expires_at,
            binding=binding,
        )
        signature = self._private_key.sign(
            _canonical_json(payload.model_dump(mode="json"))
        )
        encoded = base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
        return ServingDisclosureGrant(payload=payload, signature=encoded)


RevocationLookup = Callable[[str, str], bool]


def _receipt_digest(
    *,
    issuer_id: str,
    grant_id: str,
    grant_digest: str,
    binding_digest: str,
    verified_at: datetime,
) -> str:
    return _digest(
        {
            "schema_version": "ragi-serving-disclosure-decision.v1",
            "status": "authorized",
            "issuer_id": issuer_id,
            "grant_id": grant_id,
            "grant_digest": grant_digest,
            "binding_digest": binding_digest,
            "verified_at": verified_at.isoformat(),
        }
    )


@dataclass(frozen=True, slots=True, init=False)
class ServingDisclosureDecision:
    """Opaque in-process receipt returned only after successful verification."""

    status: Literal["authorized"]
    issuer_id: str
    grant_id: str
    grant_digest: str
    binding: ServingDisclosureBinding
    binding_digest: str
    verified_at: datetime
    decision_digest: str
    _seal: object

    def __init__(
        self,
        *,
        issuer_id: str,
        grant_id: str,
        grant_digest: str,
        binding: ServingDisclosureBinding,
        verified_at: datetime,
        _seal: object,
    ) -> None:
        if _seal is not _VERIFIED_DECISION_SEAL:
            raise TypeError("serving disclosure decisions must come from a verifier")
        binding_digest = binding.binding_digest
        values = {
            "status": "authorized",
            "issuer_id": issuer_id,
            "grant_id": grant_id,
            "grant_digest": grant_digest,
            "binding": binding,
            "binding_digest": binding_digest,
            "verified_at": verified_at,
            "decision_digest": _receipt_digest(
                issuer_id=issuer_id,
                grant_id=grant_id,
                grant_digest=grant_digest,
                binding_digest=binding_digest,
                verified_at=verified_at,
            ),
            "_seal": _seal,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @property
    def authorized(self) -> bool:
        return self.status == "authorized"


def is_verified_serving_disclosure_decision(value: object) -> bool:
    """Check that a receipt was created by this module's verifier path."""

    return (
        isinstance(value, ServingDisclosureDecision)
        and value._seal is _VERIFIED_DECISION_SEAL
        and value.authorized
        and value.binding_digest == value.binding.binding_digest
        and value.decision_digest
        == _receipt_digest(
            issuer_id=value.issuer_id,
            grant_id=value.grant_id,
            grant_digest=value.grant_digest,
            binding_digest=value.binding_digest,
            verified_at=value.verified_at,
        )
    )


class ServingDisclosureVerifier:
    """Verify signed grants against trusted keys, current scope and revocation."""

    def __init__(
        self,
        *,
        trusted_issuers: Mapping[str, Ed25519PublicKey],
        revocation_lookup: RevocationLookup,
    ) -> None:
        if not trusted_issuers:
            raise ValueError("serving disclosure verifier requires trusted issuer keys")
        if not callable(revocation_lookup):
            raise TypeError("serving disclosure verifier requires a revocation lookup")
        keys: dict[str, Ed25519PublicKey] = {}
        for issuer_id, public_key in trusted_issuers.items():
            if not issuer_id.strip() or not isinstance(public_key, Ed25519PublicKey):
                raise TypeError("trusted serving disclosure issuer entry is invalid")
            keys[issuer_id] = public_key
        self._trusted_issuers = MappingProxyType(keys)
        self._revocation_lookup = revocation_lookup

    def verify(
        self,
        grant: ServingDisclosureGrant,
        *,
        expected_binding: ServingDisclosureBinding,
        now: datetime | None = None,
    ) -> ServingDisclosureDecision:
        if not isinstance(grant, ServingDisclosureGrant):
            raise TypeError("serving disclosure verifier requires a signed grant envelope")
        if not isinstance(expected_binding, ServingDisclosureBinding):
            raise TypeError("expected serving context must use the binding contract")

        payload = grant.payload
        public_key = self._trusted_issuers.get(payload.issuer_id)
        if public_key is None:
            raise ValueError("serving disclosure grant issuer is not trusted")
        try:
            padded = grant.signature + "=" * (-len(grant.signature) % 4)
            signature = base64.b64decode(padded, altchars=b"-_", validate=True)
            public_key.verify(
                signature,
                _canonical_json(payload.model_dump(mode="json")),
            )
        except (InvalidSignature, ValueError) as exc:
            raise ValueError("serving disclosure grant signature is invalid") from exc

        verified_at = now or datetime.now(UTC)
        if verified_at.tzinfo is None or verified_at.utcoffset() is None:
            raise ValueError("verification time must include a timezone")
        verified_at = verified_at.astimezone(UTC)
        if verified_at < payload.issued_at:
            raise ValueError("serving disclosure grant is not yet valid")
        if verified_at >= payload.expires_at:
            raise ValueError("serving disclosure grant has expired")

        try:
            revoked = self._revocation_lookup(payload.issuer_id, payload.grant_id)
            if not isinstance(revoked, bool):
                raise ValueError("revocation lookup returned a non-boolean result")
        except Exception as exc:
            raise ValueError("serving disclosure revocation status is unavailable") from exc
        if revoked:
            raise ValueError("serving disclosure grant has been revoked")
        if payload.decision != "allow":
            raise ValueError("serving disclosure grant explicitly denies disclosure")
        if payload.binding != expected_binding:
            raise ValueError("serving disclosure grant does not match the active context")

        return ServingDisclosureDecision(
            issuer_id=payload.issuer_id,
            grant_id=payload.grant_id,
            grant_digest=grant.grant_digest,
            binding=payload.binding,
            verified_at=verified_at,
            _seal=_VERIFIED_DECISION_SEAL,
        )
