"""Stateless counter-based random numbers on the GPU (SplitMix64 mixing, Box-Muller normals).

Random value ``i`` of a stream depends only on ``(seed words, i)``.  Chunking, batch size, the number of
workers and resumption therefore cannot change a result.  Everything is integer/float64 tensor arithmetic
on the CUDA device; Python integers are used only for the handful of scalar seed words.
"""
from __future__ import annotations

import hashlib

_MASK = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB
_TWO53 = float(1 << 53)


def _signed(value: int) -> int:
    value &= _MASK
    return value - (1 << 64) if value >= (1 << 63) else value


def _scalar_mix(value: int) -> int:
    value &= _MASK
    value = ((value ^ (value >> 30)) * _C1) & _MASK
    value = ((value ^ (value >> 27)) * _C2) & _MASK
    return value ^ (value >> 31)


def seed_word(item) -> int:
    """64-bit seed word from an int or a string (SHA-256, first 8 bytes big-endian)."""
    if isinstance(item, bool):
        raise TypeError("bool is not a seed word")
    if isinstance(item, int):
        if item < 0:
            raise ValueError("negative seed word")
        return item & _MASK if item < (1 << 64) else int.from_bytes(hashlib.sha256(str(item).encode()).digest()[:8], "big")
    return int.from_bytes(hashlib.sha256(str(item).encode("utf-8")).digest()[:8], "big")


def _mix(x):
    """SplitMix64 finalizer on an int64 tensor (wrapping two's-complement arithmetic)."""
    import torch

    def lshr(v, k):
        return (v >> k) & ((1 << (64 - k)) - 1)

    c1, c2 = _signed(_C1), _signed(_C2)
    x = (x ^ lshr(x, 30)) * c1
    x = (x ^ lshr(x, 27)) * c2
    return x ^ lshr(x, 31)


class CounterRng:
    """A reproducible random stream identified by integer/string seed words."""

    def __init__(self, *seed_words):
        if not seed_words:
            raise ValueError("at least one seed word is required")
        key = 0
        for word in seed_words:
            key = _scalar_mix(key + _GAMMA + seed_word(word))
        self.key = key
        self.words = tuple(seed_words)

    def child(self, *words) -> "CounterRng":
        return CounterRng(*self.words, *words)

    def u64(self, counter):
        """Random 64 bits (as int64 two's complement) for each int64 ``counter`` element."""
        import torch
        if counter.dtype != torch.int64:
            counter = counter.to(torch.int64)
        return _mix(counter * _signed(_GAMMA) + _signed(self.key + _GAMMA))

    def uniform(self, counter):
        """float64 uniforms in the open interval (0, 1)."""
        import torch
        bits = (self.u64(counter) >> 11) & ((1 << 53) - 1)
        return (bits.to(torch.float64) + 0.5) / _TWO53

    def normal(self, counter):
        """float64 standard normals (Box-Muller from counters 2c and 2c+1 of the same stream)."""
        import math
        import torch
        counter = counter.to(torch.int64)
        u1 = self.uniform(2 * counter)
        u2 = self.uniform(2 * counter + 1)
        return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)

    def integers(self, counter, high: int):
        """Uniform integers in [0, high) (modulo bias below 2^-33 for high <= 2^30)."""
        import torch
        bits = (self.u64(counter) >> 11) & ((1 << 53) - 1)
        return (bits % high).to(torch.int64)


def reference_u64(words, counter: int) -> int:
    """Pure-Python scalar reference of :meth:`CounterRng.u64` for tests."""
    key = 0
    for word in words:
        key = _scalar_mix(key + _GAMMA + seed_word(word))
    return _scalar_mix(((counter & _MASK) * _GAMMA + (key + _GAMMA)) & _MASK)
