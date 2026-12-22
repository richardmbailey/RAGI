"""Private loopback sidecar for the admitted Qwen3 reranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROVIDER_ID = "ragi-local-qwen-reranker.v1"
SCORING_CONTRACT_ID = "qwen3-reranker-yes-no-logit.v1"
_MAX_REQUEST_BYTES = 16 * 1024 * 1024


def format_qwen_reranker_prompt(query: str, passage: str) -> str:
    """Return the exact text supplied to Qwen's tokenizer for one candidate."""

    instruction = "Given a question, retrieve passages that answer the question"
    prefix = (
        "<|im_start|>system\nJudge whether the Document meets the requirements "
        "based on the Query and the Instruct provided. Note that the answer can "
        "only be yes or no.<|im_end|>\n<|im_start|>user\n"
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return f"{prefix}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {passage}{suffix}"


def model_manifest_digest(root: Path) -> str:
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.is_symlink():
            raise ValueError("reranker model root contains a symlink")
        relative = path.relative_to(root).as_posix()
        file_hash = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                file_hash.update(chunk)
        digest = file_hash.hexdigest()
        records.append({"path": relative, "bytes": path.stat().st_size, "sha256": digest})
    if not records:
        raise ValueError("reranker model root contains no files")
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


class QwenReranker:
    def __init__(self, root: Path, *, device: str) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install the project nli optional dependency group") from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, padding_side="left"
        )
        # Qwen's reference reranker path uses float16. Apple Metal can produce
        # non-finite final-token logits for this model in bfloat16.
        dtype = torch.float16 if device != "cpu" else torch.float32
        loaded_model: Any = AutoModelForCausalLM.from_pretrained(
            root,
            local_files_only=True,
            dtype=dtype,
        )
        self.model = loaded_model.to(device)
        self.model.eval()
        self.device = device
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")
        if self.yes_id is None or self.no_id is None:
            raise RuntimeError("reranker tokenizer lacks yes/no scoring tokens")

    def score(self, query: str, passages: list[str]) -> list[float]:
        texts = [
            format_qwen_reranker_prompt(query, passage)
            for passage in passages
        ]
        scores: list[float] = []
        # On Apple Metal, mixed-length left-padded Qwen3 batches can produce a
        # non-finite final-token logit for the shorter sequence. Preserve one
        # bounded HTTP batch while evaluating each member without padding.
        for text in texts:
            encoded = self.tokenizer(
                text,
                padding=False,
                truncation=True,
                max_length=32_768,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.no_grad():
                logits = self.model(**encoded).logits[:, -1, [self.no_id, self.yes_id]]
                probability = self.torch.softmax(logits.float(), dim=-1)[0, 1]
            score = float(probability.cpu())
            if not self.torch.isfinite(probability):
                raise RuntimeError("reranker produced a non-finite score")
            scores.append(score)
        return scores


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--model-id", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--expected-manifest-digest", required=True)
    parser.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "::1"))
    parser.add_argument("--port", default=8878, type=int)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--maximum-batch-size", default=32, type=int)
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    root = args.model_root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise SystemExit("model root is not a directory")
    observed_manifest = model_manifest_digest(root)
    if observed_manifest != args.expected_manifest_digest:
        raise SystemExit("model manifest digest does not match the admitted value")
    scorer = QwenReranker(root, device=args.device)
    identity = {
        "ready": True,
        "provider_id": PROVIDER_ID,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "model_manifest_digest": observed_manifest,
        "scoring_contract_id": SCORING_CONTRACT_ID,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *arguments: Any) -> None:
            del format, arguments

        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_error(404)
                return
            self._json(200, identity)

        def do_POST(self) -> None:
            if self.path != "/rerank":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > _MAX_REQUEST_BYTES:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(size))
                request_id = str(payload["request_id"])
                query = str(payload["query"])
                candidates = payload["candidates"]
                if not isinstance(candidates, list) or not 1 <= len(candidates) <= args.maximum_batch_size:
                    raise ValueError("invalid candidate batch")
                aliases = [str(item["alias"]) for item in candidates]
                if len(aliases) != len(set(aliases)):
                    raise ValueError("duplicate candidate alias")
                scores = scorer.score(query, [str(item["passage"]) for item in candidates])
            except Exception:
                self._json(400, {"error": "invalid_reranker_request"})
                return
            self._json(
                200,
                {
                    "request_id": request_id,
                    "scores": [
                        {"candidate_alias": alias, "score": score}
                        for alias, score in zip(aliases, scores, strict=True)
                    ],
                },
            )

        def _json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    os.umask(0o077)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
