"""Package discovery fixtures use temporary kegs and never execute their contents."""

import base64
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from super_rag.corpus.canonical import (
    CANONICAL_JSON_VERSION,
    HashDomain,
    canonical_json_bytes,
    hash_content,
)
from super_rag.ingestion import components
from super_rag.ingestion import pdf_tool_update as updates


@pytest.fixture
def homebrew(tmp_path, monkeypatch):
    prefix = tmp_path / "homebrew"
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (prefix / "opt").mkdir(parents=True)
    monkeypatch.setattr(updates, "_PREFIXES", (prefix,))
    monkeypatch.setattr(updates, "_DOWNLOADS", downloads)
    monkeypatch.setattr(updates.sys, "platform", "darwin")
    monkeypatch.setattr(updates, "_same_bottle_code", lambda shipped, actual, _: shipped == actual)

    def install(name, version, files, dependencies=()):
        keg = prefix / "Cellar" / name / version
        archive = downloads / f"cached--{name}--{version}.arm64_sonoma.bottle.tar.gz"
        with tarfile.open(archive, "w:gz") as bottle:
            for relative, data in files.items():
                target = keg / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                target.chmod(0o755)
                info = tarfile.TarInfo(f"{name}/{version}/{relative}")
                info.size = len(data)
                bottle.addfile(info, io.BytesIO(data))
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        (keg / "INSTALL_RECEIPT.json").write_text(
            json.dumps(
                {
                    "poured_from_bottle": True,
                    "source": {
                        "tap": "homebrew/core",
                        "spec": "stable",
                        "versions": {"stable": version.split("_")[0]},
                    },
                    "runtime_dependencies": [{"full_name": item} for item in dependencies],
                }
            )
        )
        (keg / "sbom.spdx.json").write_text(
            json.dumps(
                {
                    "packages": [
                        {
                            "SPDXID": f"SPDXRef-Bottle-{name}",
                            "name": name,
                            "versionInfo": version,
                            "checksums": [{"algorithm": "SHA256", "checksumValue": digest}],
                            "downloadLocation": f"https://ghcr.io/v2/homebrew/core/{name}/blobs/sha256:{digest}",
                        }
                    ]
                }
            )
        )
        alias = prefix / "opt" / name
        alias.unlink(missing_ok=True)
        alias.symlink_to(keg)
        return keg

    dependency = prefix / "opt/libpng/lib/libpng.dylib"
    install("libpng", "1.0", {"lib/libpng.dylib": b"old library"})
    old = install(
        "poppler",
        "25.05.0",
        {"bin/pdfinfo": b"tested", "bin/pdftotext": b"tested text tool"},
        ("libpng",),
    )
    ocr = install("tesseract", "5.0", {"bin/tesseract": b"tested OCR"}, ("libpng",))

    def inventory(executable):
        return [
            {
                "dependency_path": str(path),
                "linked_from_paths": parents,
                "resolution_status": "resolved",
                "file_hash": components._file_identity(path).model_dump(mode="json"),
            }
            for path, parents in sorted([(executable, []), (dependency, [str(executable)])])
        ]

    monkeypatch.setattr(components, "_dependency_inventory", inventory)

    def record(path, original):
        rows = inventory(path)
        data = original.model_dump(mode="json")
        data.update(
            executable_path=str(path),
            executable_hash=components._file_identity(path),
            dependency_inventory=rows,
            dependency_inventory_hash=hash_content(
                canonical_json_bytes(rows),
                domain=HashDomain.canonical_json,
                canonicalization_version=CANONICAL_JSON_VERSION,
            ),
        )
        return components.ComponentCandidate.model_validate(data)

    base = components.load_ragi_v042_component_registry()
    registry = [
        record(old / "bin/pdfinfo", base[0]),
        record(ocr / "bin/tesseract", base[5]),
        record(old / "bin/pdftotext", base[1]),
    ]
    return prefix, install, registry


def test_detects_selected_new_package_while_tested_keg_remains_available(homebrew):
    _, install, registry = homebrew
    assert updates.discover_verified_update(registry) == (registry, [])
    new = install(
        "poppler", "26.1", {"bin/pdfinfo": b"new", "bin/pdftotext": b"new text tool"}, ("libpng",)
    )
    candidate, changes = updates.discover_verified_update(registry)
    assert changes == ["Homebrew updated poppler from 25.05.0 to 26.1."]
    assert candidate[0].executable_path == str(new / "bin/pdfinfo")
    assert candidate[1] is registry[1]
    assert candidate[2].executable_path == str(new / "bin/pdftotext")
    components.validate_component(registry[0], audit_linkage=True)


def test_verifies_both_selected_packages_after_homebrew_removes_the_tested_kegs(homebrew):
    _, install, registry = homebrew
    for old in {Path(c.executable_path).parent.parent for c in registry}:
        shutil.rmtree(old)
    new_poppler = install(
        "poppler", "26.12.0", {"bin/pdfinfo": b"info", "bin/pdftotext": b"text"}, ("libpng",)
    )
    new_tesseract = install("tesseract", "5.5.5_1", {"bin/tesseract": b"new OCR"}, ("libpng",))
    candidates, changes = updates.discover_verified_update(registry)
    assert candidates[0].executable_path == str(new_poppler / "bin/pdfinfo")
    assert candidates[1].executable_path == str(new_tesseract / "bin/tesseract")
    assert candidates[2].executable_path == str(new_poppler / "bin/pdftotext")
    assert changes == [
        "Homebrew updated poppler from 25.05.0 to 26.12.0.",
        "Homebrew updated tesseract from 5.0 to 5.5.5_1.",
    ]
    (new_tesseract / "bin/tesseract").write_bytes(b"changed OCR")
    with pytest.raises(components.ComponentAdmissionError, match="differs from"):
        updates.discover_verified_update(registry)


def test_rejects_tesseract_downgrade_even_with_a_matching_bottle(homebrew):
    _, install, registry = homebrew
    install("tesseract", "4.0", {"bin/tesseract": b"old OCR"}, ("libpng",))
    with pytest.raises(components.ComponentAdmissionError, match="Tesseract OCR is not newer"):
        updates.discover_verified_update(registry)


def test_verifies_signed_bottle_checksum_when_homebrew_omits_it_from_the_sbom(
    homebrew, monkeypatch
):
    prefix, install, registry = homebrew
    keg = install("tesseract", "5.5.5_1", {"bin/tesseract": b"new OCR"}, ("libpng",))
    archive = next(updates._DOWNLOADS.glob("*--tesseract--5.5.5_1.*"))
    cache = updates._DOWNLOADS.parent / "api/internal"
    cache.mkdir(parents=True)
    envelope_path = cache / "packages.arm64_tahoe.jws.json"
    (keg / "sbom.spdx.json").write_text(json.dumps({"packages": []}))
    receipt_path = keg / "INSTALL_RECEIPT.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["loaded_from_internal_api"] = True
    receipt["source"]["path"] = str(envelope_path)
    receipt_path.write_text(json.dumps(receipt))

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    monkeypatch.setattr(
        updates,
        "_HOMEBREW_KEY_HASH",
        hashlib.sha256(
            public_key.public_bytes(
                serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
            )
        ).hexdigest(),
    )
    (prefix / "bin").mkdir()
    (prefix / "bin/brew").touch()
    pem = prefix / "Library/Homebrew/api/homebrew-1.pem"
    pem.parent.mkdir(parents=True)
    pem.write_bytes(
        public_key.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )

    payload = json.dumps(
        {
            "formulae": {
                "tesseract": {
                    "stable_version": "5.5.5",
                    "revision": 1,
                    "bottle_checksum": hashlib.sha256(archive.read_bytes()).hexdigest(),
                }
            }
        }
    )
    protected = base64.urlsafe_b64encode(b'{"alg":"PS512","b64":false}').decode().rstrip("=")
    signature = private_key.sign(
        f"{protected}.{payload}".encode(),
        padding.PSS(mgf=padding.MGF1(hashes.SHA512()), salt_length=64),
        hashes.SHA512(),
    )
    envelope = {
        "payload": payload,
        "signatures": [
            {
                "header": {"kid": "homebrew-1"},
                "protected": protected,
                "signature": base64.urlsafe_b64encode(signature).decode().rstrip("="),
            }
        ],
    }
    envelope_path.write_text(json.dumps(envelope))
    candidates, _ = updates.discover_verified_update(registry)
    assert candidates[1].executable_path == str(keg / "bin/tesseract")

    envelope["payload"] = payload.replace("5.5.5", "5.5.6")
    envelope_path.write_text(json.dumps(envelope))
    with pytest.raises(components.ComponentAdmissionError, match="invalid signature"):
        updates.discover_verified_update(registry)


@pytest.mark.parametrize("new_version", ["1.1", "1.0_1"])
def test_updates_shared_dependency_without_changing_the_executables(homebrew, new_version):
    _, install, registry = homebrew
    install("libpng", new_version, {"lib/libpng.dylib": b"new library"})
    candidate, changes = updates.discover_verified_update(registry)
    assert changes == [f"Homebrew updated libpng from 1.0 to {new_version}."]
    for old, new in zip(registry, candidate, strict=True):
        assert old.executable_hash == new.executable_hash
        assert old.dependency_inventory_hash != new.dependency_inventory_hash
        components.validate_component(new, audit_linkage=True)


@pytest.mark.parametrize(
    "case",
    [
        "edited",
        "wrong_tap",
        "unknown_bytes",
        "unrelated",
        "escaped",
        "missing_bottle",
        "downgrade",
    ],
)
def test_refuses_unexplained_changes(homebrew, case):
    _, install, registry = homebrew
    if case == "downgrade":
        install("libpng", "0.9", {"lib/libpng.dylib": b"older"})
    elif case == "edited":
        Path(registry[0].executable_path).write_bytes(b"unexpected edit")
    elif case == "unrelated":
        Path(registry[1].executable_path).write_bytes(b"unrelated OCR replacement")
    else:
        new = install("libpng", "1.1", {"lib/libpng.dylib": b"new"})
        if case == "wrong_tap":
            receipt = new / "INSTALL_RECEIPT.json"
            receipt.write_text(receipt.read_text().replace("homebrew/core", "other/tap"))
        elif case == "missing_bottle":
            next(updates._DOWNLOADS.glob("*--libpng--1.1.*")).unlink()
        elif case == "escaped":
            library = new / "lib/libpng.dylib"
            library.unlink()
            library.symlink_to(Path(registry[1].executable_path))
        else:
            (new / "lib/libpng.dylib").write_bytes(b"unexplained")
    with pytest.raises(components.ComponentAdmissionError):
        updates.discover_verified_update(registry)
