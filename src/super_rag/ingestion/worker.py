"""Credential-free entry point for the contained reconstruction worker."""

from __future__ import annotations

import sys
from pathlib import Path

from super_rag.corpus.canonical import canonical_json_bytes
from super_rag.ingestion.contracts import WorkerRequest, WorkerResult, WorkerStatus
from super_rag.ingestion.progress import AtomicReconstructionProgressWriter
from super_rag.ingestion.worker_core import execute_request


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) not in {3, 4}:
        print("usage: worker REQUEST_JSON RESULT_JSON JOB_ROOT [PROGRESS_JSON]", file=sys.stderr)
        return 2
    request_path, result_path, job_root = map(Path, arguments[:3])
    request: WorkerRequest | None = None
    try:
        request = WorkerRequest.model_validate_json(request_path.read_bytes())
        progress = (
            AtomicReconstructionProgressWriter(
                Path(arguments[3]),
                run_id=request.run_id,
                operation=request.operation,
            ).report
            if len(arguments) == 4
            else None
        )
        result = execute_request(request, job_root=job_root, progress=progress)
    except Exception as exc:
        if request is None:
            print(f"invalid worker request: {type(exc).__name__}", file=sys.stderr)
            return 2
        result = WorkerResult(
            run_id=request.run_id,
            operation=request.operation,
            status=WorkerStatus.failed,
            reason_codes=[type(exc).__name__],
            diagnostic_messages=[str(exc)[:2_000] or type(exc).__name__],
            network_probe_denied=(False if request.operation == "security_probe" else None),
            forbidden_path_probe_denied=(
                False if request.operation == "security_probe" else None
            ),
            input_write_probe_denied=(
                False if request.operation == "security_probe" else None
            ),
            outside_write_probe_denied=(
                False if request.operation == "security_probe" else None
            ),
            credential_probe_denied=(
                False if request.operation == "security_probe" else None
            ),
        )
    result_path.write_bytes(canonical_json_bytes(result))
    return 0 if result.status != WorkerStatus.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
