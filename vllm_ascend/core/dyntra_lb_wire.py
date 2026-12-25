# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compact, lossless encoding of a DyntraLB rank's planning snapshot."""

from typing import NamedTuple

_MAGIC = b"LB1"


def encode_snapshot(blocks: list[int], running_count: int, pending_long: bool) -> bytes:
    if not 0 <= running_count <= len(blocks):
        raise ValueError("running count exceeds snapshot length")
    data = bytearray()
    for value in (running_count, int(pending_long), *blocks):
        if value < 0:
            raise ValueError("snapshot values must be nonnegative")
        while value >= 128:
            data.append((value & 127) | 128)
            value >>= 7
        data.append(value)
    return bytes(data)


def decode_snapshot(data: bytes) -> tuple[list[int], int, bool]:
    values: list[int] = []
    value = shift = 0
    for byte in data:
        value |= (byte & 127) << shift
        if byte & 128:
            shift += 7
            if shift > 63:
                raise ValueError("snapshot varint is too large")
        else:
            values.append(value)
            value = shift = 0
    if shift or len(values) < 2 or values[1] not in (0, 1):
        raise ValueError("invalid snapshot")
    running_count, pending_long = values[:2]
    blocks = values[2:]
    if running_count > len(blocks):
        raise ValueError("running count exceeds snapshot length")
    return blocks, running_count, bool(pending_long)


class RankSnapshot(NamedTuple):
    """One DP rank in the LB1 protocol. Request IDs stay on their owner."""

    blocks: list[int]
    running_count: int
    pending_long: bool
    protected: list[int]
    admission: tuple[int, list[int]] | None = None

    def encode(self) -> bytes:
        body = self.blocks
        if self.admission is not None:
            budget, costs = self.admission
            if len(costs) != len(body) - self.running_count:
                raise ValueError("One KV cost is required per waiting candidate")
            body = [len(body), budget, *body, *costs]
        values = [len(self.protected), *self.protected, *body]
        return _MAGIC + encode_snapshot(values, self.running_count, self.pending_long)

    @classmethod
    def decode(cls, payload: bytes, *, has_admission: bool) -> "RankSnapshot":
        # All ranks use the same headroom setting, as in the deployed LB1 format.
        if not payload.startswith(_MAGIC):
            raise ValueError("DyntraLB snapshot version mismatch: update all DP ranks")
        values, split, pending = decode_snapshot(payload[len(_MAGIC) :])
        if not values or values[0] > split:
            raise ValueError("Invalid DyntraLB pause protection count")
        n = values[0]
        locked, body = values[1 : 1 + n], values[1 + n :]
        if len(set(locked)) != n or any(slot >= split for slot in locked) or len(body) < split:
            raise ValueError("Invalid DyntraLB protected slots or truncated snapshot")
        admission = None
        if has_admission:
            if len(body) < 2:
                raise ValueError("Incomplete compact KV admission snapshot")
            count, budget = body[:2]
            if count < split or len(body) != 2 + count + (count - split):
                raise ValueError("Invalid compact KV admission snapshot")
            admission = (budget, body[2 + count :])
            body = body[2 : 2 + count]
        return cls(body, split, pending, locked, admission)
