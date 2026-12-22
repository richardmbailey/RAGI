from pathlib import Path

import pytest
from fastapi import HTTPException

from super_rag.ragi import reranker_settings
from super_rag.ragi.reranker_server import model_manifest_digest


@pytest.mark.parametrize("valid", [True, False])
def test_download_is_verified_before_publishing(tmp_path, monkeypatch, valid):
    # Supply a small pinned file at the download boundary and exercise the real
    # manifest, staging and promotion logic without fetching the weights.
    sample = tmp_path / "official"
    sample.mkdir()
    (sample / "weights").write_bytes(b"official")
    model = reranker_settings.MODEL.model_copy(
        update={"model_manifest_digest": model_manifest_digest(sample)}
    )
    monkeypatch.setattr(reranker_settings, "MODEL", model)
    setup = reranker_settings.RerankerSetup(tmp_path / "library")
    setup.weights.mkdir(parents=True)
    old = setup.weights / "weights"
    old.write_bytes(b"old")
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["check"]
        if "download" in argv:
            assert argv[argv.index("--revision") + 1] == model.model_revision
            target = Path(argv[-1])
            (target / ".cache").mkdir(parents=True)
            (target / ".cache" / "log").write_bytes(b"download metadata")
            (target / "weights").write_bytes(b"official" if valid else b"damaged")

    monkeypatch.setattr(reranker_settings.shutil, "which", lambda name: "/fixture/uv")
    monkeypatch.setattr(reranker_settings.subprocess, "run", run)
    if valid:
        setup.install()
        assert model_manifest_digest(setup.weights) == model.model_manifest_digest
        assert next(setup.directory.glob("unverified-*/weights")).read_bytes() == b"old"
    else:
        with pytest.raises(HTTPException, match="reranker_download_verification_failed"):
            setup.install()
        assert old.read_bytes() == b"old"
    assert len(calls) == 2
    assert not setup.requested()
