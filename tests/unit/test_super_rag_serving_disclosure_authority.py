from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import ValidationError

from super_rag.semantic.serving_disclosure_authority import (
    ServingDisclosureBinding,
    ServingDisclosureDecision,
    ServingDisclosureGrant,
    ServingDisclosureGrantIssuer,
    ServingDisclosureVerifier,
    is_verified_serving_disclosure_decision,
)

NOW = datetime(2026, 9, 23, 12, 0, tzinfo=UTC)


def _digest(character: str) -> str:
    return "sha256:" + character * 64


def _binding() -> ServingDisclosureBinding:
    return ServingDisclosureBinding.with_limits(
        session_id="session-17",
        session_nonce_digest=_digest("1"),
        active_generation_id="generation-4",
        active_generation_digest=_digest("9"),
        application_id="app-r7",
        application_digest=_digest("2"),
        application_body_digest=_digest("3"),
        feature_id="hierarchy-v1",
        feature_digest=_digest("4"),
        semantic_profile_id="semantic-local-v2",
        semantic_profile_digest=_digest("5"),
        retrieval_profile_id="retrieval-qwen-v6",
        retrieval_profile_digest=_digest("6"),
        provider_id="codex-cli",
        model_id="model-2026-09",
        source_class="evidence_text",
        corpus_digest=_digest("7"),
        access_scope_digest=_digest("8"),
        purpose="answer the current user request",
        limits={"maximum_scopes": 8, "maximum_source_characters": 180_000},
    )


def _issuer(issuer_id: str = "operator-key-1") -> tuple[
    ServingDisclosureGrantIssuer,
    Ed25519PrivateKey,
]:
    private_key = Ed25519PrivateKey.generate()
    return (
        ServingDisclosureGrantIssuer(issuer_id=issuer_id, private_key=private_key),
        private_key,
    )


def _verifier(
    private_key: Ed25519PrivateKey,
    *,
    revoked: bool = False,
    revocation_lookup=None,
) -> ServingDisclosureVerifier:
    return ServingDisclosureVerifier(
        trusted_issuers={"operator-key-1": private_key.public_key()},
        revocation_lookup=revocation_lookup or (lambda _issuer_id, _grant_id: revoked),
    )


def _grant(
    issuer: ServingDisclosureGrantIssuer,
    binding: ServingDisclosureBinding,
    *,
    decision: str = "allow",
    issued_at: datetime = NOW - timedelta(minutes=1),
    expires_at: datetime = NOW + timedelta(minutes=5),
) -> ServingDisclosureGrant:
    return issuer.issue(
        grant_id="grant-204",
        binding=binding,
        decision=decision,  # type: ignore[arg-type]
        issued_at=issued_at,
        expires_at=expires_at,
    )


def test_trusted_signed_grant_returns_content_free_audit_receipt() -> None:
    binding = _binding()
    issuer, private_key = _issuer()
    grant = _grant(issuer, binding)

    decision = _verifier(private_key).verify(
        grant,
        expected_binding=binding,
        now=NOW,
    )

    assert decision.authorized is True
    assert decision.status == "authorized"
    assert decision.grant_id == "grant-204"
    assert decision.issuer_id == "operator-key-1"
    assert decision.grant_digest == grant.grant_digest
    assert decision.binding == binding
    assert decision.binding_digest == binding.binding_digest
    assert decision.decision_digest.startswith("sha256:")
    assert is_verified_serving_disclosure_decision(decision)
    with pytest.raises(FrozenInstanceError):
        decision.grant_id = "changed"  # type: ignore[misc]


def test_callers_cannot_construct_or_replace_an_authorized_receipt() -> None:
    binding = _binding()
    issuer, private_key = _issuer()
    decision = _verifier(private_key).verify(
        _grant(issuer, binding),
        expected_binding=binding,
        now=NOW,
    )

    with pytest.raises(TypeError, match="must come from a verifier"):
        ServingDisclosureDecision(
            issuer_id="operator-key-1",
            grant_id="fake",
            grant_digest=_digest("a"),
            binding=binding,
            verified_at=NOW,
            _seal=object(),
        )
    with pytest.raises(TypeError):
        ServingDisclosureDecision(
            issuer_id="operator-key-1",
            grant_id="fake",
            grant_digest=_digest("a"),
            binding=binding,
            verified_at=NOW,
        )  # type: ignore[call-arg]
    assert is_verified_serving_disclosure_decision(decision)
    object.__setattr__(decision, "decision_digest", _digest("b"))
    assert not is_verified_serving_disclosure_decision(decision)


@pytest.mark.parametrize(
    "field",
    (
        "session_id",
        "session_nonce_digest",
        "active_generation_id",
        "active_generation_digest",
        "application_id",
        "application_digest",
        "application_body_digest",
        "feature_id",
        "feature_digest",
        "semantic_profile_id",
        "semantic_profile_digest",
        "retrieval_profile_id",
        "retrieval_profile_digest",
        "provider_id",
        "model_id",
        "source_class",
        "corpus_digest",
        "access_scope_digest",
        "purpose",
        "limits",
    ),
)
def test_every_live_context_binding_must_match(field: str) -> None:
    binding = _binding()
    issuer, private_key = _issuer()
    grant = _grant(issuer, binding)
    original = getattr(binding, field)
    changed: object
    if field == "limits":
        changed = tuple(
            item.model_copy(update={"value": item.value + 1})
            if item.name == "maximum_scopes"
            else item
            for item in original
        )
    elif field.endswith("digest"):
        changed = _digest("a")
    else:
        changed = f"changed-{original}"
    expected = binding.model_copy(update={field: changed})

    with pytest.raises(ValueError, match="active context"):
        _verifier(private_key).verify(
            grant,
            expected_binding=expected,
            now=NOW,
        )


def test_caller_supplied_authority_strings_do_not_verify_as_a_grant() -> None:
    binding = _binding()
    _, private_key = _issuer()
    verifier = _verifier(private_key)

    with pytest.raises(TypeError, match="signed grant envelope"):
        verifier.verify(
            ("operator-key-1", _digest("a"), binding.session_nonce_digest),  # type: ignore[arg-type]
            expected_binding=binding,
            now=NOW,
        )


def test_forged_or_edited_grant_signature_fails_closed() -> None:
    binding = _binding()
    issuer, private_key = _issuer()
    grant = _grant(issuer, binding)
    edited_payload = grant.payload.model_copy(update={"grant_id": "forged-id"})
    edited_grant = grant.model_copy(update={"payload": edited_payload})

    with pytest.raises(ValueError, match="signature is invalid"):
        _verifier(private_key).verify(
            edited_grant,
            expected_binding=binding,
            now=NOW,
        )


def test_unknown_issuer_and_invalid_signature_fail_closed() -> None:
    binding = _binding()
    other_issuer, _other_key = _issuer("unknown-issuer")
    grant = _grant(other_issuer, binding)
    _trusted_issuer, trusted_key = _issuer()
    verifier = _verifier(trusted_key)

    with pytest.raises(ValueError, match="issuer is not trusted"):
        verifier.verify(grant, expected_binding=binding, now=NOW)

    forged_signature = "A" * 86
    forged = grant.model_copy(update={"signature": forged_signature})
    # The issuer identifier now matches, but its signing key is not trusted.
    trusted_map = ServingDisclosureVerifier(
        trusted_issuers={"unknown-issuer": trusted_key.public_key()},
        revocation_lookup=lambda _issuer_id, _grant_id: False,
    )
    with pytest.raises(ValueError, match="signature is invalid"):
        trusted_map.verify(forged, expected_binding=binding, now=NOW)


def test_expired_and_not_yet_valid_grants_are_rejected() -> None:
    binding = _binding()
    issuer, private_key = _issuer()
    verifier = _verifier(private_key)
    expired = _grant(
        issuer,
        binding,
        issued_at=NOW - timedelta(minutes=10),
        expires_at=NOW - timedelta(seconds=1),
    )
    future = _grant(
        issuer,
        binding,
        issued_at=NOW + timedelta(seconds=1),
        expires_at=NOW + timedelta(minutes=5),
    )

    with pytest.raises(ValueError, match="has expired"):
        verifier.verify(expired, expected_binding=binding, now=NOW)
    with pytest.raises(ValueError, match="not yet valid"):
        verifier.verify(future, expected_binding=binding, now=NOW)


def test_explicit_denial_is_signed_but_never_authorizes_disclosure() -> None:
    binding = _binding()
    issuer, private_key = _issuer()
    denied = _grant(issuer, binding, decision="deny")

    with pytest.raises(ValueError, match="explicitly denies"):
        _verifier(private_key).verify(
            denied,
            expected_binding=binding,
            now=NOW,
        )


def test_revoked_grant_and_unavailable_revocation_state_fail_closed() -> None:
    binding = _binding()
    issuer, private_key = _issuer()
    grant = _grant(issuer, binding)

    with pytest.raises(ValueError, match="has been revoked"):
        _verifier(private_key, revoked=True).verify(
            grant,
            expected_binding=binding,
            now=NOW,
        )

    def unavailable(_issuer_id: str, _grant_id: str) -> bool:
        raise OSError("revocation store unavailable")

    with pytest.raises(ValueError, match="status is unavailable"):
        _verifier(private_key, revocation_lookup=unavailable).verify(
            grant,
            expected_binding=binding,
            now=NOW,
        )
    with pytest.raises(ValueError, match="status is unavailable"):
        _verifier(
            private_key,
            revocation_lookup=lambda _issuer_id, _grant_id: None,
        ).verify(
            grant,
            expected_binding=binding,
            now=NOW,
        )


def test_revocation_is_namespaced_by_issuer_when_grant_ids_collide() -> None:
    binding = _binding()
    issuer_one, key_one = _issuer("operator-key-1")
    issuer_two, key_two = _issuer("operator-key-2")
    grant_one = _grant(issuer_one, binding)
    grant_two = _grant(issuer_two, binding)
    assert grant_one.payload.grant_id == grant_two.payload.grant_id

    checked: list[tuple[str, str]] = []

    def is_revoked(issuer_id: str, grant_id: str) -> bool:
        checked.append((issuer_id, grant_id))
        return issuer_id == "operator-key-1"

    verifier = ServingDisclosureVerifier(
        trusted_issuers={
            "operator-key-1": key_one.public_key(),
            "operator-key-2": key_two.public_key(),
        },
        revocation_lookup=is_revoked,
    )

    with pytest.raises(ValueError, match="has been revoked"):
        verifier.verify(grant_one, expected_binding=binding, now=NOW)
    decision = verifier.verify(grant_two, expected_binding=binding, now=NOW)

    assert decision.issuer_id == "operator-key-2"
    assert checked == [
        ("operator-key-1", "grant-204"),
        ("operator-key-2", "grant-204"),
    ]


def test_naive_timestamps_and_noncanonical_limits_are_rejected() -> None:
    binding = _binding()
    with pytest.raises(ValueError, match="include a timezone"):
        _grant(
            _issuer()[0],
            binding,
            issued_at=datetime(2026, 9, 23, 11, 0),
        )

    data = binding.model_dump()
    data["limits"] = tuple(reversed(data["limits"]))
    with pytest.raises(ValueError, match="unique sorted names"):
        ServingDisclosureBinding.model_validate(data)

    with pytest.raises(ValidationError, match="String should match pattern"):
        ServingDisclosureBinding.with_limits(
            session_id="session-17",
            session_nonce_digest=_digest("1"),
            active_generation_id="generation-4",
            active_generation_digest=_digest("9"),
            application_id="app-r7",
            application_digest="not-a-digest",
            application_body_digest=_digest("3"),
            feature_id="hierarchy-v1",
            feature_digest=_digest("4"),
            semantic_profile_id="semantic-local-v2",
            semantic_profile_digest=_digest("5"),
            retrieval_profile_id="retrieval-qwen-v6",
            retrieval_profile_digest=_digest("6"),
            provider_id="codex-cli",
            model_id="model-2026-09",
            source_class="evidence_text",
            corpus_digest=_digest("7"),
            access_scope_digest=_digest("8"),
            purpose="answer the current user request",
            limits={"maximum_scopes": 8},
        )


def test_verifier_requires_trusted_issuer_and_revocation_lookup() -> None:
    private_key = Ed25519PrivateKey.generate()
    with pytest.raises(ValueError, match="requires trusted issuer keys"):
        ServingDisclosureVerifier(
            trusted_issuers={},
            revocation_lookup=lambda _issuer_id, _grant_id: False,
        )
    with pytest.raises(TypeError, match="requires a revocation lookup"):
        ServingDisclosureVerifier(
            trusted_issuers={"operator-key-1": private_key.public_key()},
            revocation_lookup=None,  # type: ignore[arg-type]
        )
