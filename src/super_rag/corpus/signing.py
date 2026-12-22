"""Public Ed25519 trust contracts and runtime verification."""

from __future__ import annotations

import base64
import binascii
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    SHA256_DIGEST_PATTERN,
    ContentHash,
    HashDomain,
    canonical_json_bytes,
    hash_content,
)
from super_rag.corpus.contracts import CorpusGenerationManifest

BASE64URL_PATTERN = r"^[A-Za-z0-9_-]+$"


class SignaturePurpose(StrEnum):
    corpus_manifest = "corpus_manifest"
    activation = "activation"
    rollback = "rollback"


class KeyRotationStatus(StrEnum):
    active = "active"
    retired = "retired"
    revoked = "revoked"


class ActivationAction(StrEnum):
    activate = "activate"
    rollback = "rollback"
    withdrawal = "withdrawal"


class SignatureVerificationError(ValueError):
    """Raised when public verification cannot establish authority and integrity."""


class _SigningContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TrustKeyRecord(_SigningContract):
    key_id: str = Field(min_length=1, max_length=300)
    algorithm: Literal["ed25519"] = "ed25519"
    public_key_base64url: str = Field(
        min_length=43, max_length=43, pattern=BASE64URL_PATTERN
    )
    purposes: list[SignaturePurpose] = Field(min_length=1, max_length=3)
    valid_from: str = Field(min_length=1, max_length=100)
    valid_until: str | None = Field(default=None, max_length=100)
    status: KeyRotationStatus

    @model_validator(mode="after")
    def _valid_key_and_window(self) -> TrustKeyRecord:
        _decode_base64url(self.public_key_base64url, expected_length=32)
        start = _parse_time(self.valid_from)
        end = _parse_time(self.valid_until) if self.valid_until else None
        if end is not None and end <= start:
            raise ValueError("key valid_until must be after valid_from")
        if self.status == KeyRotationStatus.retired and end is None:
            raise ValueError("retired keys require a validity end")
        if len(self.purposes) != len(set(self.purposes)):
            raise ValueError("key purposes must be unique")
        return self


class TrustStore(_SigningContract):
    schema_version: Literal["super-rag-trust-store.v1"] = "super-rag-trust-store.v1"
    version: int = Field(ge=1)
    accepted_trust_root_versions: list[int] = Field(default_factory=list, max_length=100)
    keys: list[TrustKeyRecord] = Field(min_length=1, max_length=10_000)

    @model_validator(mode="after")
    def _keys_are_unique(self) -> TrustStore:
        key_ids = [key.key_id for key in self.keys]
        if len(key_ids) != len(set(key_ids)):
            raise ValueError("trust-store key IDs must be unique")
        accepted = self.accepted_trust_root_versions or [self.version]
        if any(item < 1 or item > self.version for item in accepted):
            raise ValueError(
                "accepted trust-root versions must be positive and no newer than the store"
            )
        if len(accepted) != len(set(accepted)):
            raise ValueError("accepted trust-root versions must be unique")
        if self.version not in accepted:
            raise ValueError("the current trust-root version must be accepted")
        if accepted != self.accepted_trust_root_versions:
            object.__setattr__(self, "accepted_trust_root_versions", accepted)
        return self

    def by_id(self, key_id: str) -> TrustKeyRecord:
        for key in self.keys:
            if key.key_id == key_id:
                return key
        raise KeyError(key_id)


class SignatureRecord(_SigningContract):
    key_id: str = Field(min_length=1, max_length=300)
    algorithm: Literal["ed25519"] = "ed25519"
    purpose: SignaturePurpose
    signed_at: str = Field(min_length=1, max_length=100)
    trust_root_version: int = Field(ge=1)
    signature_base64url: str = Field(
        min_length=86, max_length=86, pattern=BASE64URL_PATTERN
    )

    @field_validator("signature_base64url")
    @classmethod
    def _signature_is_64_bytes(cls, value: str) -> str:
        _decode_base64url(value, expected_length=64)
        return value


class SignedManifestEnvelope(_SigningContract):
    schema_version: Literal["super-rag-signed-manifest.v1"] = (
        "super-rag-signed-manifest.v1"
    )
    manifest: CorpusGenerationManifest
    manifest_identity: ContentHash
    signature: SignatureRecord


class ActivationStatement(_SigningContract):
    schema_version: Literal["super-rag-activation-statement.v1"] = (
        "super-rag-activation-statement.v1"
    )
    action: ActivationAction
    from_generation_id: str | None = Field(default=None, max_length=500)
    to_generation_id: str = Field(min_length=1, max_length=500)
    target_manifest_digest: str = Field(pattern=SHA256_DIGEST_PATTERN)
    activation_sequence: int = Field(ge=1)
    reason: str = Field(min_length=1, max_length=8_000)
    authorized_role: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _transition_is_coherent(self) -> ActivationStatement:
        if self.activation_sequence > 1 and self.from_generation_id is None:
            raise ValueError("non-initial activation requires a from generation")
        if self.action in {ActivationAction.rollback, ActivationAction.withdrawal}:
            if self.from_generation_id is None:
                raise ValueError(f"{self.action.value} requires a from generation")
        if self.from_generation_id == self.to_generation_id:
            raise ValueError("activation transition must change generation")
        return self


class SignedActivationEnvelope(_SigningContract):
    schema_version: Literal["super-rag-signed-activation.v1"] = (
        "super-rag-signed-activation.v1"
    )
    statement: ActivationStatement
    statement_identity: ContentHash
    signature: SignatureRecord


def verify_manifest_envelope(
    envelope: SignedManifestEnvelope,
    *,
    trust_store: TrustStore,
    verification_time: datetime,
) -> CorpusGenerationManifest:
    payload = canonical_json_bytes(envelope.manifest)
    actual_identity = hash_content(
        payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )
    if actual_identity != envelope.manifest_identity:
        raise SignatureVerificationError("manifest identity does not match its payload")
    _verify_signature(
        payload,
        signature=envelope.signature,
        expected_purpose=SignaturePurpose.corpus_manifest,
        trust_store=trust_store,
        verification_time=verification_time,
    )
    return envelope.manifest


def verify_activation_envelope(
    envelope: SignedActivationEnvelope,
    *,
    trust_store: TrustStore,
    verification_time: datetime,
) -> ActivationStatement:
    payload = canonical_json_bytes(envelope.statement)
    actual_identity = hash_content(
        payload,
        domain=HashDomain.canonical_json,
        canonicalization_version=CANONICAL_JSON_VERSION,
    )
    if actual_identity != envelope.statement_identity:
        raise SignatureVerificationError("activation identity does not match its payload")
    purpose = (
        SignaturePurpose.rollback
        if envelope.statement.action == ActivationAction.rollback
        else SignaturePurpose.activation
    )
    _verify_signature(
        payload,
        signature=envelope.signature,
        expected_purpose=purpose,
        trust_store=trust_store,
        verification_time=verification_time,
    )
    return envelope.statement


def _verify_signature(
    payload: bytes,
    *,
    signature: SignatureRecord,
    expected_purpose: SignaturePurpose,
    trust_store: TrustStore,
    verification_time: datetime,
) -> None:
    if verification_time.tzinfo is None or verification_time.utcoffset() is None:
        raise SignatureVerificationError("verification time must include a timezone")
    if signature.purpose != expected_purpose:
        raise SignatureVerificationError(
            f"signature purpose {signature.purpose.value!r} does not match "
            f"{expected_purpose.value!r}"
        )
    if signature.trust_root_version not in trust_store.accepted_trust_root_versions:
        raise SignatureVerificationError("signature trust-root version is not accepted")
    try:
        key = trust_store.by_id(signature.key_id)
    except KeyError as exc:
        raise SignatureVerificationError(
            f"unknown signing key {signature.key_id!r}"
        ) from exc
    if expected_purpose not in key.purposes:
        raise SignatureVerificationError("signing key is not authorized for this purpose")
    if key.status == KeyRotationStatus.revoked:
        raise SignatureVerificationError("signing key is revoked")
    signed_at = _parse_time(signature.signed_at)
    if signed_at > verification_time.astimezone(UTC):
        raise SignatureVerificationError("signature time is in the future")
    valid_from = _parse_time(key.valid_from)
    valid_until = _parse_time(key.valid_until) if key.valid_until else None
    if signed_at < valid_from:
        raise SignatureVerificationError("signing key was not valid at signature time")
    if valid_until is not None and signed_at > valid_until:
        raise SignatureVerificationError("signature falls outside the key validity window")
    message = _signature_message(
        payload,
        key_id=signature.key_id,
        purpose=signature.purpose,
        signed_at=signature.signed_at,
        trust_root_version=signature.trust_root_version,
    )
    try:
        public_key = Ed25519PublicKey.from_public_bytes(
            _decode_base64url(key.public_key_base64url, expected_length=32)
        )
        public_key.verify(
            _decode_base64url(signature.signature_base64url, expected_length=64),
            message,
        )
    except (InvalidSignature, ValueError) as exc:
        raise SignatureVerificationError("Ed25519 signature verification failed") from exc


def _signature_message(
    payload: bytes,
    *,
    key_id: str,
    purpose: SignaturePurpose,
    signed_at: str,
    trust_root_version: int,
) -> bytes:
    metadata = (
        f"super-rag-signature-v1\0{key_id}\0{purpose.value}\0{signed_at}\0"
        f"{trust_root_version}\0"
    ).encode()
    return metadata + payload


def _encode_base64url(payload: bytes) -> str:
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def _decode_base64url(value: str, *, expected_length: int) -> bytes:
    try:
        payload = base64.b64decode(
            value + "=" * (-len(value) % 4),
            altchars=b"-_",
            validate=True,
        )
    except (binascii.Error, ValueError) as exc:
        raise ValueError("value is not canonical unpadded base64url") from exc
    if len(payload) != expected_length or _encode_base64url(payload) != value:
        raise ValueError(
            f"base64url value must encode exactly {expected_length} canonical bytes"
        )
    return payload


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("time must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("time must include a timezone")
    return parsed.astimezone(UTC)


__all__ = [
    "ActivationAction",
    "ActivationStatement",
    "KeyRotationStatus",
    "SignaturePurpose",
    "SignatureRecord",
    "SignatureVerificationError",
    "SignedActivationEnvelope",
    "SignedManifestEnvelope",
    "TrustKeyRecord",
    "TrustStore",
    "verify_activation_envelope",
    "verify_manifest_envelope",
]
