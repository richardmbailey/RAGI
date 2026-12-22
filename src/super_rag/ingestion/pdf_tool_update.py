"""Recognise installed Homebrew bottles without executing their PDF tools.

Homebrew's receipt and SBOM identify the installed bottle. Its signed formula
metadata can supply a missing checksum and verify a different build of a
dependency at the same release. The bottle must reproduce the installed code
after path relocation. The caller runs the functional tests.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from functools import cache
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    ContentHash,
    HashDomain,
    canonical_json_bytes,
    hash_content,
)
from super_rag.ingestion import components
from super_rag.ingestion.components import ComponentAdmissionError
from super_rag.ingestion.contracts import ComponentCandidate, ComponentDecision, ComponentDependency

_PREFIXES = (Path("/opt/homebrew"), Path("/usr/local"))
_DOWNLOADS = Path.home() / "Library/Caches/Homebrew/downloads"
_POPPLER = {"pdfinfo", "pdftotext", "pdfimages", "pdfdetach", "pdftoppm"}
_HOMEBREW_KEY_HASH = "f73fb42960f2948890dfcc9ff2b964dff5d1771269207ff766f642baabcf0cbb"
# These versions resolve the opt aliases in the two shipped, digest-bound
# registries even after brew cleanup removes the old keg.
_REVIEWED = {
    "fontconfig": "2.17.1",
    "freetype": "2.14.1_1",
    "gettext": "1.0",
    "gpgme": "1.24.2",
    "jpeg-turbo": "3.2.0",
    "libassuan": "3.0.2",
    "libgpg-error": "1.55",
    "libpng": "1.6.58",
    "libtiff": "4.7.0",
    "little-cms2": "2.17",
    "nspr": "4.36",
    "nss": "3.110",
    "openjpeg": "2.5.3",
    "poppler": "25.05.0",
    "xz": "5.8.4",
    "zstd": "1.5.7_1",
}
_VERSIONS = {
    components._CURRENT_REGISTRY_DIGEST: _REVIEWED,
    components._REFERENCE_REGISTRY_DIGEST: {
        **_REVIEWED,
        "gettext": "0.26_1",
        "jpeg-turbo": "3.1.2",
        "xz": "5.8.3",
    },
}


def _reject(reason: str) -> ComponentAdmissionError:
    return ComponentAdmissionError(f"Could not verify the installed PDF tools. {reason}")


def _release(version: str) -> tuple[tuple[int, ...], int]:
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*(?:_[0-9]+)?", version):
        raise _reject(f"Homebrew version {version!r} is unrecognised.")
    upstream, _, revision = version.partition("_")
    numbers = [int(part) for part in upstream.split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers), int(revision or 0)


def _system_tool(tool: str, *args: str | Path) -> str:
    result = subprocess.run(
        [f"/usr/bin/{tool}", *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    )
    return result.stdout


def _same_bottle_code(shipped: bytes, actual: bytes, prefix: Path) -> bool:
    # Work only on private copies. Compare all code, data and loader settings.
    with tempfile.TemporaryDirectory() as directory:
        original = Path(directory) / "bottle"
        local = Path(directory) / "installed"
        original.write_bytes(shipped)
        local.write_bytes(actual)
        _system_tool("codesign", "--verify", "--strict", local)
        if shipped == actual:
            return True
        for copy in (original, local):
            if _system_tool("codesign", "--display", "--entitlements", "-", "--xml", copy).strip():
                return False
            _system_tool("codesign", "--remove-signature", copy)
        replacements: list[str] = []
        command = ""
        for line in _system_tool("otool", "-l", original).splitlines():
            line = line.strip()
            if line.startswith("cmd "):
                command = line[4:]
            match = re.fullmatch(r"(?:name|path) (.+) \(offset \d+\)", line)
            if not match:
                continue
            old = match[1]
            new = old.replace("@@HOMEBREW_PREFIX@@/", f"{prefix}/").replace(
                "@@HOMEBREW_CELLAR@@/", f"{prefix}/Cellar/"
            )
            if old == new:
                continue
            if command == "LC_ID_DYLIB":
                replacements.extend(["-id", new])
            elif command == "LC_RPATH":
                replacements.extend(["-rpath", old, new])
            elif command in {"LC_LOAD_DYLIB", "LC_LOAD_WEAK_DYLIB", "LC_REEXPORT_DYLIB"}:
                replacements.extend(["-change", old, new])
            else:
                return False
        if replacements:
            _system_tool("install_name_tool", *replacements, original)
        return original.read_bytes() == local.read_bytes()


def _read_metadata(keg: Path, filename: str) -> dict:
    path = keg / filename
    if path.resolve(strict=True) != path or path.stat().st_size > 8_000_000:
        raise _reject(f"{path} is not a local package record.")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise _reject(f"{path} is not a valid package record.")
    return data


def _decode_urlsafe(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _signed_formulae(prefix: Path, name: str) -> dict:
    # Homebrew's internal API may supply the checksum without writing a bottle
    # entry to the installed SBOM. Read its signed envelope, not its sidecars.
    path = _DOWNLOADS.parent / "api/internal" / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64_000_000:
        return {}
    brew_repository = (prefix / "bin/brew").resolve(strict=True).parents[1]
    pem = (brew_repository / "Library/Homebrew/api/homebrew-1.pem").read_bytes()
    key = serialization.load_pem_public_key(pem)
    if (
        not isinstance(key, rsa.RSAPublicKey)
        or hashlib.sha256(
            key.public_bytes(
                serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
            )
        ).hexdigest()
        != _HOMEBREW_KEY_HASH
    ):
        raise _reject("The Homebrew API signing key is unrecognised.")
    envelope = json.loads(path.read_bytes())
    payload = envelope["payload"]
    for signature in envelope["signatures"]:
        if signature["header"]["kid"] != "homebrew-1":
            continue
        protected = signature["protected"]
        header = json.loads(_decode_urlsafe(protected))
        if header.get("alg") != "PS512" or header.get("b64") is not False:
            continue
        try:
            key.verify(
                _decode_urlsafe(signature["signature"]),
                f"{protected}.{payload}".encode(),
                padding.PSS(mgf=padding.MGF1(hashes.SHA512()), salt_length=64),
                hashes.SHA512(),
            )
        except InvalidSignature:
            continue
        return json.loads(payload)["formulae"]
    raise _reject("The Homebrew API package record has an invalid signature.")


def _bottle(
    keg: Path, signed_formulae: Callable, require_signed: bool
) -> tuple[Path, str, set[str]]:
    package, version = keg.parent.name, keg.name
    receipt = _read_metadata(keg, "INSTALL_RECEIPT.json")
    source = receipt["source"]
    release = version.split("_")[0]
    if not (
        receipt.get("poured_from_bottle") is True
        and source["tap"] == "homebrew/core"
        and source["spec"] == "stable"
        and source["versions"]["stable"] == release
    ):
        raise _reject(f"{package} {version} has no matching stable Homebrew Core receipt.")
    digests: set[str] = set()
    sbom = _read_metadata(keg, "sbom.spdx.json")
    for item in sbom["packages"]:
        if (
            item["SPDXID"] != f"SPDXRef-Bottle-{package}"
            or item["name"] != package
            or item["versionInfo"] not in {version, release}
        ):
            continue
        for check in item["checksums"]:
            digest = check["checksumValue"]
            if check["algorithm"] != "SHA256" or not re.fullmatch("[0-9a-f]{64}", digest):
                continue
            image = package.replace("@", "/").replace("+", "x")
            location = f"https://ghcr.io/v2/homebrew/core/{image}/blobs/sha256:{digest}"
            if item["downloadLocation"] != location:
                continue
            digests.add(digest)
    if require_signed:
        digests.clear()
    if not digests and receipt.get("loaded_from_internal_api") is True:
        name = Path(source["path"]).name
        if re.fullmatch(r"packages\.[a-z0-9_]+\.jws\.json", name):
            formula = signed_formulae(keg.parents[2], name).get(package, {})
            revision = int(version.partition("_")[2] or 0)
            digest = formula.get("bottle_checksum", "")
            if (
                formula.get("stable_version") == release
                and formula.get("revision", 0) == revision
                and re.fullmatch("[0-9a-f]{64}", digest)
            ):
                digests.add(digest)
    for path in _DOWNLOADS.glob(f"*--{package}--{version}.*.bottle*.tar.gz"):
        if not path.is_symlink() and path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest in digests:
                    return (
                        path,
                        digest,
                        {dep["full_name"] for dep in receipt["runtime_dependencies"]},
                    )
    raise _reject(
        f"The recorded Homebrew bottle for {package} {version} is unavailable. "
        "For current Homebrew versions, brew fetch --deps --force-bottle poppler tesseract "
        "can restore matching downloads."
    )


def _verify_member(
    path: Path, keg: Path, archive: Path, digest: str, prefix: Path, expected: ContentHash
) -> None:
    relative = path.relative_to(keg.parent.parent)
    actual = path.read_bytes()
    if (
        hash_content(actual, domain=HashDomain.raw_bytes, canonicalization_version="raw-bytes.v1")
        != expected
    ):
        raise _reject(f"{path} changed during verification.")
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise _reject(f"The Homebrew bottle for {keg.parent.name} changed during verification.")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r:gz") as bottle:
            member = bottle.getmember(str(relative))
            if not member.isfile() or member.size > 250_000_000:
                raise _reject(f"{relative} is not a regular code file in its bottle.")
            stream = bottle.extractfile(member)
            if stream is None or not _same_bottle_code(stream.read(), actual, prefix):
                raise _reject(f"{relative} differs from the recorded Homebrew bottle.")


def _keg(path: Path, prefix: Path) -> Path:
    parts = path.relative_to(prefix / "Cellar").parts
    if len(parts) < 3 or not re.fullmatch(r"[a-z0-9][a-z0-9@.+-]*", parts[0]):
        raise _reject(f"{path} does not identify an installed Homebrew package.")
    _release(parts[1])
    return prefix / "Cellar" / parts[0] / parts[1]


def _prior_version(
    prefix: Path,
    package: str,
    old: list[ComponentDependency],
    reviewed: dict[str, str],
    *,
    allow_missing: bool,
) -> str | None:
    if package in reviewed:
        return reviewed[package]
    rack = prefix / "Cellar" / package
    alias = prefix / "opt" / package
    for entry in old:
        path = Path(entry.dependency_path)
        if path.is_relative_to(rack):
            return _keg(path, prefix).name
        if path.is_relative_to(alias):
            for keg in rack.glob("*"):
                original = keg / path.relative_to(alias)
                if original.is_file() and components._file_identity(original) == entry.file_hash:
                    return keg.name
            if not allow_missing:
                raise _reject(f"The tested version of {package} could not be established.")
    return None


def _outgoing(entries: list[ComponentDependency]) -> dict[str, set[str]]:
    links: dict[str, set[str]] = {}
    for entry in entries:
        for parent in entry.linked_from_paths:
            links.setdefault(parent, set()).add(entry.dependency_path)
    return links


def discover_verified_update(
    registry: list[ComponentCandidate],
) -> tuple[list[ComponentCandidate], list[str]]:
    """Freeze verified Poppler, Tesseract and linked-library changes."""
    try:
        return _discover(registry)
    except ComponentAdmissionError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
        tarfile.TarError,
    ) as exc:
        raise _reject(str(exc)) from exc


def _selected_keg(prefix: Path, package: str) -> Path:
    opt = prefix / "opt" / package
    if not opt.is_symlink():
        raise _reject(f"Homebrew's selected {package} package is unavailable.")
    selected = opt.resolve(strict=True)
    if selected.parent != prefix / "Cellar" / package:
        raise _reject(f"Homebrew's selected {package} package is outside its Cellar.")
    _release(selected.name)
    return selected


def _discover(registry: list[ComponentCandidate]) -> tuple[list[ComponentCandidate], list[str]]:
    pdfinfo = next((c for c in registry if c.component_id == "poppler-pdfinfo"), None)
    approved = [c for c in registry if c.decision == ComponentDecision.approved]
    path = Path(pdfinfo.executable_path or "") if pdfinfo else Path()
    tested_prefix = next((p for p in _PREFIXES if path.is_relative_to(p / "Cellar/poppler")), None)
    # Linkage is re-read at selection, including when an executable was replaced in place.
    components._direct_linked_libraries.cache_clear()
    if tested_prefix is None or sys.platform != "darwin":
        for component in approved:
            components.validate_component(component, audit_linkage=True)
        return registry, []

    prefix = tested_prefix
    if not (prefix / "opt/poppler").is_symlink():
        prefix = next((p for p in _PREFIXES if (p / "opt/poppler").is_symlink()), prefix)
    poppler = _selected_keg(prefix, "poppler")
    changed: dict[str, str] = {}
    reviewed = _VERSIONS.get(components.registry_identity(registry).digest, {})
    allowed_shared: set[str] = set()
    candidates: dict[str, ComponentCandidate] = {}
    signed_formulae = cache(_signed_formulae)
    bottle = cache(lambda keg, require_signed: _bottle(keg, signed_formulae, require_signed))
    verify_member = cache(_verify_member)
    for component in sorted(approved, key=lambda c: c.component_id == "tesseract-ocr"):
        original = Path(component.executable_path or "")
        command = component.component_id.removeprefix("poppler-")
        is_poppler = command in _POPPLER and component.component_id == f"poppler-{command}"
        if is_poppler:
            selected = poppler
        elif component.component_id == "tesseract-ocr":
            command = "tesseract"
            selected = _selected_keg(prefix, command)
        else:
            components.validate_component(component, audit_linkage=True)
            continue
        executable = selected / "bin" / command
        if executable == original:
            try:
                components.validate_component(component, audit_linkage=True)
                continue
            except ComponentAdmissionError:
                pass
        migrated = executable != original
        if migrated and _release(selected.name) <= _release(original.parent.parent.name):
            raise _reject(f"{component.name} is not newer than the tested release.")
        actual_hash = components._file_identity(executable)
        if executable.resolve(strict=True) != executable or not os.access(executable, os.X_OK):
            raise _reject(f"{executable} is not the expected executable.")
        if not migrated and actual_hash != component.executable_hash:
            raise _reject(f"{command} changed within the tested release.")
        inventory = [
            ComponentDependency.model_validate(item)
            for item in components._dependency_inventory(executable)
        ]
        _check_changes(
            component,
            inventory,
            prefix,
            tested_prefix,
            is_poppler,
            selected.parent.name if migrated else None,
            allowed_shared,
            reviewed,
            changed,
            bottle,
            verify_member,
        )
        values = component.model_dump(mode="json")
        rows = [row.model_dump(mode="json") for row in inventory]
        values.update(
            executable_path=str(executable),
            executable_hash=actual_hash,
            dependency_inventory=rows,
            dependency_inventory_hash=hash_content(
                canonical_json_bytes(rows),
                domain=HashDomain.canonical_json,
                canonicalization_version=CANONICAL_JSON_VERSION,
            ),
        )
        if migrated:
            version = selected.name.split("_")[0]
            values.update(
                version=f"{command} version {version}" if is_poppler else f"{command} {version}",
                source_revision=f"local-binary-sha256:{actual_hash.digest.removeprefix('sha256:')}",
            )
        candidate = ComponentCandidate.model_validate(values)
        components.validate_component(candidate, audit_linkage=True)
        candidates[component.component_id] = candidate

    if not candidates:
        return registry, []
    if not changed:
        raise _reject("No newer package explains the changed files.")
    return [candidates.get(c.component_id, c) for c in registry], sorted(changed.values())


def _check_changes(
    component: ComponentCandidate,
    inventory: list[ComponentDependency],
    prefix: Path,
    tested_prefix: Path,
    is_poppler: bool,
    new_engine: str | None,
    shared: set[str],
    reviewed: dict[str, str],
    changed: dict[str, str],
    bottle: Callable,
    verify_member: Callable,
) -> None:
    old = {row.dependency_path: row for row in component.dependency_inventory}
    old_links = _outgoing(component.dependency_inventory)
    new_links = _outgoing(inventory)
    added: set[str] = set()
    declared: set[str] = set()
    for row in inventory:
        path = Path(row.dependency_path)
        previous = old.get(str(path))
        if previous and previous.file_hash == row.file_hash:
            if old_links.get(str(path)) != new_links.get(str(path)):
                raise _reject(f"The loaded libraries changed for the tested file {path.name}.")
            continue
        if row.resolution_status == "system_provided" and row.file_hash is None:
            if path.is_relative_to("/System") or path.is_relative_to("/usr/lib"):
                continue
        actual = path.resolve(strict=True)
        keg = _keg(actual, prefix)
        package = keg.parent.name
        alias = prefix / "opt" / package
        if not (path.is_relative_to(keg) or path.is_relative_to(alias)):
            raise _reject(f"{path} links to a different package.")
        if not is_poppler and new_engine is None and package not in shared:
            raise _reject(f"{component.name} has an unrelated change to {package}.")
        before = _prior_version(
            tested_prefix,
            package,
            component.dependency_inventory,
            reviewed,
            allow_missing=new_engine is not None,
        )
        same_release = False
        if before is not None:
            installed, tested = _release(keg.name), _release(before)
            same_release = installed == tested
            if installed < tested or (same_release and new_engine is None):
                raise _reject(f"{package} {keg.name} is not newer than the tested {before}.")
        if row.file_hash is None:
            raise _reject(f"No verified code identity is available for {path}.")
        archive, digest, dependencies = bottle(keg, same_release)
        verify_member(actual, keg, archive, digest, prefix, row.file_hash)
        declared.update(dependencies)
        if before is None and package != new_engine:
            added.add(package)
        elif before is not None and keg.name != before:
            changed[package] = f"Homebrew updated {package} from {before} to {keg.name}."
        if is_poppler:
            shared.add(package)
    if added - declared:
        raise _reject(
            "The updated packages do not declare " + ", ".join(sorted(added - declared)) + "."
        )
