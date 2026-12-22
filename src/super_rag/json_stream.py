"""Bounded primitives for authenticated canonical JSON migrations."""

from __future__ import annotations

from typing import BinaryIO


class CanonicalJsonStream:
    """Read one canonical JSON value at a time without loading its containing file."""

    def __init__(self, source: BinaryIO) -> None:
        self.source = source
        self._lookahead: bytes | None = None

    def _read(self) -> bytes:
        if self._lookahead is not None:
            value = self._lookahead
            self._lookahead = None
            return value
        return self.source.read(1)

    def peek(self) -> bytes:
        if self._lookahead is None:
            self._lookahead = self.source.read(1)
        return self._lookahead

    def expect(self, expected: bytes) -> None:
        actual = b"".join(self._read() for _ in expected)
        if actual != expected:
            raise ValueError("input is not canonical JSON")

    def value(self, *, maximum: int) -> bytes:
        first = self._read()
        if not first:
            raise ValueError("canonical JSON ended unexpectedly")
        result = bytearray(first)
        if first == b'"':
            escaped = False
            while True:
                character = self._read()
                if not character:
                    raise ValueError("canonical JSON string is incomplete")
                result.extend(character)
                if character == b'"' and not escaped:
                    break
                escaped = character == b"\\" and not escaped
                if character != b"\\":
                    escaped = False
                if len(result) > maximum:
                    raise ValueError("canonical JSON value is too large")
            return bytes(result)
        if first in (b"{", b"["):
            depth = 1
            in_string = False
            escaped = False
            while depth:
                character = self._read()
                if not character:
                    raise ValueError("canonical JSON value is incomplete")
                result.extend(character)
                if in_string:
                    if character == b'"' and not escaped:
                        in_string = False
                    escaped = character == b"\\" and not escaped
                    if character != b"\\":
                        escaped = False
                elif character == b'"':
                    in_string = True
                elif character in (b"{", b"["):
                    depth += 1
                elif character in (b"}", b"]"):
                    depth -= 1
                if len(result) > maximum:
                    raise ValueError("canonical JSON value is too large")
            return bytes(result)
        while self.peek() not in (b",", b"]", b"}", b""):
            result.extend(self._read())
            if len(result) > maximum:
                raise ValueError("canonical JSON value is too large")
        return bytes(result)


__all__ = ["CanonicalJsonStream"]
