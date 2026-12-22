"""Raw event bits: bool[rows,192] <-> uint8[rows,24], bit j of byte j//8 holds key j (LSB first).

All operations run on the GPU. Host arrays only appear at file boundaries.
"""
from __future__ import annotations

from .contracts import N_KEYS, ROW_BYTES, ContractError


def _torch():
    import torch
    return torch


def pack_events(events):
    """bool[B,192] (CUDA) -> uint8[B,24], ``(packed[i, j//8] >> (j % 8)) & 1`` is the event of key j."""
    torch = _torch()
    if events.dtype != torch.bool or events.ndim != 2 or events.shape[1] != N_KEYS:
        raise ContractError("events must be bool[B,192]")
    weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int16, device=events.device)
    grouped = events.view(events.shape[0], ROW_BYTES, 8).to(torch.int16)
    return (grouped * weights).sum(dim=2).to(torch.uint8)


def unpack_events(packed):
    """uint8[B,24] (CUDA) -> bool[B,192] (inverse of :func:`pack_events`)."""
    torch = _torch()
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != ROW_BYTES:
        raise ContractError("packed events must be uint8[B,24]")
    shifts = torch.arange(8, dtype=torch.int16, device=packed.device)
    bits = (packed.to(torch.int16).unsqueeze(2) >> shifts) & 1
    return bits.reshape(packed.shape[0], N_KEYS).to(torch.bool)


def key_counts(packed):
    """int64[192] per-key event counts of packed rows, computed exactly with integer arithmetic."""
    return unpack_events(packed).sum(dim=0, dtype=_torch().int64)


def legacy_big_endian_to_little(packed):
    """Convert a big-bit packed row (numpy.packbits default) into the little-bit contract."""
    torch = _torch()
    bits = (packed.to(torch.int16).unsqueeze(2) >> torch.arange(7, -1, -1, dtype=torch.int16, device=packed.device)) & 1
    return pack_events(bits.reshape(packed.shape[0], N_KEYS).to(torch.bool))
