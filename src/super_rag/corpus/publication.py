"""Resumable staging, generation health, activation, and rollback."""

from __future__ import annotations

import base64
import hashlib
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from super_rag.corpus.canonical import ContentHash, HashDomain, canonical_json_bytes
from super_rag.corpus.contracts import (
    CorpusGenerationManifest,
    GenerationState,
)
from super_rag.corpus.signing import (
    ActivationAction,
    SignatureVerificationError,
    SignedActivationEnvelope,
    SignedManifestEnvelope,
    TrustStore,
    verify_activation_envelope,
    verify_manifest_envelope,
)
from super_rag.corpus.store import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactStore,
    AtomicStateBackend,
)
from super_rag.corpus.vectors import validate_vector_bytes


class StagingConflictError(ValueError):
    """Raised when an idempotency key is reused for different work."""


class ActivationConflictError(ValueError):
    """Raised on stale, replayed, unrelated, or lost activation updates."""


class GenerationUnavailableError(RuntimeError):
    """Raised when a generation cannot be authenticated and read completely."""


class StagingStatus(StrEnum):
    open = "open"
    finalized = "finalized"


class StagingJob(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "super-rag-staging-job.v1"
    idempotency_key_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    generation_id: str = Field(min_length=1, max_length=500)
    input_identity: ContentHash
    artifacts: dict[str, ContentHash] = Field(default_factory=dict, max_length=10_000_000)
    status: StagingStatus = StagingStatus.open
    signed_manifest_digest: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$"
    )

    @model_validator(mode="after")
    def _finalized_job_has_manifest(self) -> StagingJob:
        if self.status == StagingStatus.finalized and self.signed_manifest_digest is None:
            raise ValueError("finalized staging jobs require a signed manifest digest")
        if self.status == StagingStatus.open and self.signed_manifest_digest is not None:
            raise ValueError("open staging jobs cannot claim a signed manifest")
        if any(not name.strip() or "/" in name or ".." in name for name in self.artifacts):
            raise ValueError("staging artifact names must be confined identifiers")
        return self


class GenerationHealthReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str
    healthy: bool
    manifest_digest: str | None = None
    checked_artifact_count: int = Field(ge=0)
    issues: list[str] = Field(default_factory=list)


class GenerationRepository:
    """Immutable generation views plus one conditionally mutable active pointer."""

    ACTIVE_KEY = "active-generation.json"

    def __init__(self, backend: AtomicStateBackend, *, prefix: str = "") -> None:
        self.backend = backend
        self.prefix = prefix.strip("/")

    def job_key(self, idempotency_key_digest: str) -> str:
        return self._key(f"staging-jobs/{idempotency_key_digest.removeprefix('sha256:')}.json")

    def provisional_key(self, generation_id: str) -> str:
        return self._key(
            f"generations/{_generation_segment(generation_id)}/provisional-manifest.json"
        )

    def signed_manifest_key(self, generation_id: str) -> str:
        return self._key(
            f"generations/{_generation_segment(generation_id)}/signed-manifest.json"
        )

    def event_key(self, envelope: SignedActivationEnvelope) -> str:
        digest = envelope.statement_identity.digest.removeprefix("sha256:")
        return self._key(
            f"events/{envelope.statement.activation_sequence:020d}-{digest}.json"
        )

    def active_key(self) -> str:
        return self._key(self.ACTIVE_KEY)

    def read_job(self, idempotency_key_digest: str) -> tuple[StagingJob, bytes] | None:
        payload = self.backend.get(self.job_key(idempotency_key_digest))
        if payload is None:
            return None
        return StagingJob.model_validate_json(payload), payload

    def put_provisional(self, manifest: CorpusGenerationManifest) -> None:
        if manifest.state != GenerationState.provisional:
            raise ValueError("only provisional manifests can be staged without a signature")
        payload = canonical_json_bytes(manifest)
        key = self.provisional_key(manifest.generation_id)
        if not self.backend.put_if_absent(key, payload):
            existing = self.backend.get(key)
            if existing != payload:
                raise StagingConflictError(
                    f"generation {manifest.generation_id!r} has a conflicting provisional manifest"
                )

    def put_signed_manifest(self, envelope: SignedManifestEnvelope) -> None:
        payload = canonical_json_bytes(envelope)
        key = self.signed_manifest_key(envelope.manifest.generation_id)
        if not self.backend.put_if_absent(key, payload):
            existing = self.backend.get(key)
            if existing != payload:
                raise StagingConflictError(
                    f"generation {envelope.manifest.generation_id!r} has a conflicting signed manifest"
                )

    def read_signed_manifest(self, generation_id: str) -> SignedManifestEnvelope:
        payload = self.backend.get(self.signed_manifest_key(generation_id))
        if payload is None:
            raise GenerationUnavailableError(
                f"signed manifest for generation {generation_id!r} is unavailable"
            )
        return SignedManifestEnvelope.model_validate_json(payload)

    def read_active(self) -> tuple[SignedActivationEnvelope, bytes] | None:
        payload = self.backend.get(self.active_key())
        if payload is None:
            return None
        return SignedActivationEnvelope.model_validate_json(payload), payload

    def list_generation_ids(self) -> list[str]:
        generation_ids: list[str] = []
        for key in self.backend.list_keys(self._key("generations/")):
            if not key.endswith("/signed-manifest.json"):
                continue
            payload = self.backend.get(key)
            if payload is not None:
                generation_ids.append(
                    SignedManifestEnvelope.model_validate_json(payload).manifest.generation_id
                )
        return sorted(generation_ids)

    def _key(self, relative: str) -> str:
        return f"{self.prefix}/{relative}" if self.prefix else relative


class StagingGenerationBuilder:
    def __init__(
        self,
        *,
        repository: GenerationRepository,
        artifact_store: ArtifactStore,
    ) -> None:
        self.repository = repository
        self.artifact_store = artifact_store

    def start(
        self,
        *,
        idempotency_key: str,
        generation_id: str,
        input_identity: ContentHash,
    ) -> StagingJob:
        key_digest = _idempotency_digest(idempotency_key)
        requested = StagingJob(
            idempotency_key_digest=key_digest,
            generation_id=generation_id,
            input_identity=input_identity,
        )
        payload = canonical_json_bytes(requested)
        if self.repository.backend.put_if_absent(self.repository.job_key(key_digest), payload):
            return requested
        existing = self.repository.read_job(key_digest)
        assert existing is not None
        job, _ = existing
        if job.generation_id != generation_id or job.input_identity != input_identity:
            raise StagingConflictError(
                "staging idempotency key was already used for different inputs"
            )
        return job

    def put_artifact(
        self,
        job: StagingJob,
        *,
        artifact_name: str,
        payload: bytes,
        domain: HashDomain,
        canonicalization_version: str,
    ) -> tuple[StagingJob, ContentHash]:
        if not artifact_name.strip() or "/" in artifact_name or ".." in artifact_name:
            raise ValueError("artifact_name must be a confined non-empty identifier")
        identity = self.artifact_store.put(
            payload,
            domain=domain,
            canonicalization_version=canonicalization_version,
        )
        while True:
            current_result = self.repository.read_job(job.idempotency_key_digest)
            if current_result is None:
                raise StagingConflictError("staging checkpoint disappeared")
            current, current_bytes = current_result
            if current.status != StagingStatus.open:
                raise StagingConflictError("finalized staging jobs cannot accept artifacts")
            existing = current.artifacts.get(artifact_name)
            if existing is not None:
                if existing != identity:
                    raise StagingConflictError(
                        f"artifact name {artifact_name!r} was already bound to different bytes"
                    )
                return current, identity
            artifacts = dict(current.artifacts)
            artifacts[artifact_name] = identity
            updated = StagingJob.model_validate(
                {**current.model_dump(mode="json"), "artifacts": artifacts}
            )
            updated_bytes = canonical_json_bytes(updated)
            if self.repository.backend.compare_and_swap(
                self.repository.job_key(job.idempotency_key_digest),
                current_bytes,
                updated_bytes,
            ):
                return updated, identity

    def stage_provisional(
        self,
        job: StagingJob,
        manifest: CorpusGenerationManifest,
    ) -> None:
        self._validate_job_manifest(job, manifest)
        if manifest.state != GenerationState.provisional:
            raise ValueError("staging requires a provisional manifest")
        self._verify_manifest_artifacts(job, manifest)
        self.repository.put_provisional(manifest)

    def finalize(
        self,
        job: StagingJob,
        envelope: SignedManifestEnvelope,
        *,
        trust_store: TrustStore,
        verification_time: datetime,
    ) -> StagingJob:
        manifest = verify_manifest_envelope(
            envelope,
            trust_store=trust_store,
            verification_time=verification_time,
        )
        self._validate_job_manifest(job, manifest)
        self._verify_manifest_artifacts(job, manifest)
        self.repository.put_signed_manifest(envelope)
        while True:
            current_result = self.repository.read_job(job.idempotency_key_digest)
            if current_result is None:
                raise StagingConflictError("staging checkpoint disappeared")
            current, current_bytes = current_result
            if current.status == StagingStatus.finalized:
                if current.signed_manifest_digest != envelope.manifest_identity.digest:
                    raise StagingConflictError("staging job finalized with a different manifest")
                return current
            updated = StagingJob.model_validate(
                {
                    **current.model_dump(mode="json"),
                    "status": StagingStatus.finalized,
                    "signed_manifest_digest": envelope.manifest_identity.digest,
                }
            )
            if self.repository.backend.compare_and_swap(
                self.repository.job_key(job.idempotency_key_digest),
                current_bytes,
                canonical_json_bytes(updated),
            ):
                return updated

    @staticmethod
    def _validate_job_manifest(
        job: StagingJob,
        manifest: CorpusGenerationManifest,
    ) -> None:
        if job.generation_id != manifest.generation_id:
            raise StagingConflictError("staging job and manifest generation IDs differ")

    def _verify_manifest_artifacts(
        self,
        job: StagingJob,
        manifest: CorpusGenerationManifest,
    ) -> None:
        current_result = self.repository.read_job(job.idempotency_key_digest)
        if current_result is None:
            raise StagingConflictError("staging checkpoint disappeared")
        current, _ = current_result
        if (
            current.generation_id != job.generation_id
            or current.input_identity != job.input_identity
        ):
            raise StagingConflictError("staging checkpoint no longer matches the job")
        staged = set(current.artifacts.values())
        missing_from_job = [
            identity.digest
            for identity in manifest.artifact_references()
            if identity not in staged
        ]
        if missing_from_job:
            raise StagingConflictError(
                f"manifest references artifacts absent from its staging job: {missing_from_job}"
            )
        for identity in manifest.artifact_references():
            self.artifact_store.get(identity)


def verify_generation_health(
    *,
    repository: GenerationRepository,
    artifact_store: ArtifactStore,
    generation_id: str,
    trust_store: TrustStore,
    verification_time: datetime,
) -> GenerationHealthReport:
    issues: list[str] = []
    checked = 0
    digest: str | None = None
    try:
        envelope = repository.read_signed_manifest(generation_id)
        manifest = verify_manifest_envelope(
            envelope,
            trust_store=trust_store,
            verification_time=verification_time,
        )
        digest = envelope.manifest_identity.digest
        for identity in manifest.artifact_references():
            artifact_store.get(identity)
            checked += 1
        specifications = {
            record.record_id: record.vector_specification
            for record in manifest.embedding_specifications
        }
        for vector in manifest.vectors:
            payload = artifact_store.get(vector.vector_artifact)
            specification_record = next(
                record
                for record in manifest.embedding_specifications
                if record.record_id == vector.embedding_specification_record_id
            )
            validate_vector_bytes(payload, specifications[specification_record.record_id])
    except (
        ArtifactIntegrityError,
        ArtifactNotFoundError,
        GenerationUnavailableError,
        SignatureVerificationError,
        ValueError,
    ) as exc:
        issues.append(str(exc))
    return GenerationHealthReport(
        generation_id=generation_id,
        healthy=not issues,
        manifest_digest=digest,
        checked_artifact_count=checked,
        issues=issues,
    )


class GenerationPublisher:
    def __init__(
        self,
        *,
        repository: GenerationRepository,
        artifact_store: ArtifactStore,
        trust_store: TrustStore,
    ) -> None:
        self.repository = repository
        self.artifact_store = artifact_store
        self.trust_store = trust_store

    def apply(
        self,
        envelope: SignedActivationEnvelope,
        *,
        verification_time: datetime,
    ) -> None:
        statement = verify_activation_envelope(
            envelope,
            trust_store=self.trust_store,
            verification_time=verification_time,
        )
        active = self.repository.read_active()
        if active is None:
            current_envelope = None
            current_bytes = None
            current_statement = None
            current_manifest = None
        else:
            current_envelope, current_bytes = active
            current_statement = verify_activation_envelope(
                current_envelope,
                trust_store=self.trust_store,
                verification_time=verification_time,
            )
            current_manifest_envelope = self.repository.read_signed_manifest(
                current_statement.to_generation_id
            )
            current_manifest = verify_manifest_envelope(
                current_manifest_envelope,
                trust_store=self.trust_store,
                verification_time=verification_time,
            )
            if (
                current_manifest_envelope.manifest_identity.digest
                != current_statement.target_manifest_digest
            ):
                raise ActivationConflictError(
                    "active pointer no longer matches its authenticated manifest"
                )
        current_generation = (
            current_statement.to_generation_id if current_statement is not None else None
        )
        current_sequence = (
            current_statement.activation_sequence if current_statement is not None else 0
        )
        if statement.from_generation_id != current_generation:
            raise ActivationConflictError(
                "activation predecessor does not match the current active generation"
            )
        if statement.activation_sequence != current_sequence + 1:
            raise ActivationConflictError("activation sequence is stale or non-monotonic")
        target_envelope = self.repository.read_signed_manifest(statement.to_generation_id)
        target_manifest = verify_manifest_envelope(
            target_envelope,
            trust_store=self.trust_store,
            verification_time=verification_time,
        )
        if target_manifest.state != GenerationState.final:
            raise ActivationConflictError("only final v2 generations can become active")
        if target_envelope.manifest_identity.digest != statement.target_manifest_digest:
            raise ActivationConflictError("activation targets the wrong manifest digest")
        health = verify_generation_health(
            repository=self.repository,
            artifact_store=self.artifact_store,
            generation_id=target_manifest.generation_id,
            trust_store=self.trust_store,
            verification_time=verification_time,
        )
        if not health.healthy:
            raise GenerationUnavailableError(
                f"target generation is unhealthy: {health.issues}"
            )
        if statement.action == ActivationAction.rollback:
            if current_generation is None or current_manifest is None:
                raise ActivationConflictError("rollback requires an active generation")
            if current_manifest.predecessor_generation_id != target_manifest.generation_id:
                raise ActivationConflictError("rollback target is not the authenticated predecessor")
        else:
            if target_manifest.predecessor_generation_id != current_generation:
                raise ActivationConflictError(
                    "candidate manifest predecessor does not match active generation"
                )
            if current_generation is None:
                if target_manifest.sequence != 1:
                    raise ActivationConflictError("initial generation sequence must be one")
            else:
                assert current_manifest is not None
                if target_manifest.sequence != current_manifest.sequence + 1:
                    raise ActivationConflictError(
                        "candidate generation sequence is not the predecessor sequence plus one"
                    )
            if (
                statement.action == ActivationAction.withdrawal
                and not target_manifest.withdrawals
            ):
                raise ActivationConflictError(
                    "withdrawal activation requires a manifest withdrawal record"
                )
        new_bytes = canonical_json_bytes(envelope)
        if not self.repository.backend.compare_and_swap(
            self.repository.active_key(),
            current_bytes,
            new_bytes,
        ):
            raise ActivationConflictError("active generation changed during activation")
        self._record_event(envelope, new_bytes)

    def recover_active_event(self, *, verification_time: datetime) -> bool:
        active = self.repository.read_active()
        if active is None:
            return False
        envelope, payload = active
        verify_activation_envelope(
            envelope,
            trust_store=self.trust_store,
            verification_time=verification_time,
        )
        return self._record_event(envelope, payload)

    def _record_event(self, envelope: SignedActivationEnvelope, payload: bytes) -> bool:
        key = self.repository.event_key(envelope)
        if self.repository.backend.put_if_absent(key, payload):
            return True
        existing = self.repository.backend.get(key)
        if existing != payload:
            raise ActivationConflictError("activation event identity collision")
        return False


def _idempotency_digest(value: str) -> str:
    if not value.strip():
        raise ValueError("idempotency key must be non-empty")
    return f"sha256:{hashlib.sha256(value.encode()).hexdigest()}"


def _generation_segment(generation_id: str) -> str:
    return base64.urlsafe_b64encode(generation_id.encode()).decode().rstrip("=")


__all__ = [
    "ActivationConflictError",
    "GenerationHealthReport",
    "GenerationPublisher",
    "GenerationRepository",
    "GenerationUnavailableError",
    "StagingConflictError",
    "StagingGenerationBuilder",
    "StagingJob",
    "StagingStatus",
    "verify_generation_health",
]
