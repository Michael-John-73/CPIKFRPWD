"""Chunked, resumable detector scoring: 512-row logical chunks of packed event bits with immutable receipts.

Used by Y07 (evaluation rosters) and, for events of the calibration images, by Y05.  A chunk is committed by writing the
payload (``NNNNNN_NNNNNN.npz``) and then its receipt (``.json``); a payload without a receipt is quarantined and
recomputed, a receipt whose payload hash or identity differs is an integrity HOLD (evidence preserved).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import contracts as C
from . import gpu
from .bits import pack_events
from .detector import Detector, ImageItem, StrictScorer, extract_rows

CHUNK_SCHEMA = "paper9-h4h5-chunk-v1"


def ordered_input_digest(items: Sequence[ImageItem]) -> str:
    return C.canonical_hash([[item.sample_id, item.sha256, item.size] for item in items])


def chunk_ranges(total: int, chunk: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + chunk)) for start in range(0, total, chunk)]


def chunk_paths(directory: Path, start: int, stop: int) -> tuple[Path, Path]:
    base = directory / f"{start:06d}_{stop:06d}"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def quarantine(directory: Path, *paths: Path) -> None:
    target = directory / "quarantine" / f"{time.time_ns()}"
    target.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            os.replace(path, target / path.name)


def commit_chunk(directory: Path, *, run_id: str, role: str, start: int, stop: int, items: Sequence[ImageItem],
                 packed, features_sha256: str, binding_sha256: str, key_ids_sha256: str, boundary_pairs: int,
                 ties: int) -> dict:
    payload, receipt_path = chunk_paths(directory, start, stop)
    arrays = {"packed": C.to_numpy(packed).astype("u1"), "row_ids": np.array([i.sample_id for i in items]),
              "key_ids": np.arange(C.N_KEYS, dtype="<i8")}
    if arrays["packed"].shape != (stop - start, C.ROW_BYTES):
        raise C.ContractError("chunk payload has the wrong shape")
    archive_sha = C.atomic_write_npz(payload, arrays, immutable=True)
    receipt = {"schema": CHUNK_SCHEMA, "run_id": run_id, "role": role, "start_inclusive": start, "stop_exclusive": stop,
               "encoding": "packed-uint8-[rows,24]", "bitorder": "little", "binding_sha256": binding_sha256,
               "ordered_input_sha256": ordered_input_digest(items), "key_ids_sha256": key_ids_sha256,
               "feature_f32le_sha256": features_sha256, "packed_u8_sha256": C.array_digest(arrays["packed"], "u1"),
               "row_ids_sha256": C.ordered_ids_digest(arrays["row_ids"].tolist()), "archive_sha256": archive_sha,
               "boundary_pairs": int(boundary_pairs), "ties": int(ties)}
    receipt["digest"] = C.canonical_hash(receipt)
    C.atomic_write_json(receipt_path, receipt, immutable=True)
    return receipt


def load_chunk(directory: Path, *, role: str, start: int, stop: int, items: Sequence[ImageItem], binding_sha256: str,
               key_ids_sha256: str, run_id: str) -> tuple[np.ndarray, dict]:
    """Verify a committed chunk against its identity; returns (packed uint8 [rows,24], receipt)."""
    payload, receipt_path = chunk_paths(directory, start, stop)
    receipt = C.read_json(receipt_path)
    digest = receipt.pop("digest", None)
    C.require(digest == C.canonical_hash(receipt), f"chunk receipt digest differs: {receipt_path.name}")
    receipt["digest"] = digest
    expected = {"schema": CHUNK_SCHEMA, "run_id": run_id, "role": role, "start_inclusive": start, "stop_exclusive": stop,
                "binding_sha256": binding_sha256, "ordered_input_sha256": ordered_input_digest(items),
                "key_ids_sha256": key_ids_sha256, "bitorder": "little"}
    for key, value in expected.items():
        C.require(receipt.get(key) == value, f"chunk identity differs ({key}): {receipt_path.name}")
    C.require(C.sha256_file(payload) == receipt["archive_sha256"], f"chunk payload hash differs: {payload.name}")
    data = C.read_npz(payload)
    packed = data["packed"]
    C.require(packed.dtype == np.uint8 and packed.shape == (stop - start, C.ROW_BYTES), f"chunk shape differs: {payload.name}")
    C.require(data["row_ids"].tolist() == [i.sample_id for i in items], f"chunk row IDs differ: {payload.name}")
    C.require(data["key_ids"].tolist() == list(range(C.N_KEYS)), f"chunk key IDs differ: {payload.name}")
    C.require(C.array_digest(packed, "u1") == receipt["packed_u8_sha256"], f"chunk bits differ: {payload.name}")
    return packed, receipt


def restore_or_none(directory: Path, **identity) -> tuple[np.ndarray, dict] | None:
    """A verified committed chunk, or None when it must be (re)computed."""
    payload, receipt_path = chunk_paths(directory, identity["start"], identity["stop"])
    if receipt_path.exists():
        try:
            return load_chunk(directory, **identity)
        except (OSError, ValueError, KeyError, EOFError) as error:
            if isinstance(error, C.ContractError) and not payload.exists():
                raise C.IntegrityHold("CHUNK_PAYLOAD_MISSING", f"{payload.name}: receipt without payload")
            if isinstance(error, C.ContractError):
                raise C.IntegrityHold("CHUNK_EVIDENCE_MISMATCH", f"{payload.name}: {error}") from error
            quarantine(directory, payload)
            return None
    if payload.exists():
        quarantine(directory, payload)
    return None


def score_chunk(detector: Detector, scorer: StrictScorer, items: Sequence[ImageItem], *, workers: int,
                oom: gpu.OomGuard | None = None, on_group: Callable[[int, int], None] | None = None,
                loader=None, group: int = 64):
    """Features (float32 CUDA), packed event bits (uint8 CUDA) and boundary diagnostics of one chunk."""
    features = extract_rows(detector, items, workers=workers, group=group, oom=oom, on_group=on_group, loader=loader)
    events, boundary, ties = scorer.events(features)
    packed = pack_events(events)
    audit_edges(scorer, features, events)
    return features, packed, boundary, ties


def audit_edges(scorer: StrictScorer, features, events) -> None:
    """First and last picture × 192 keys against the vendor scalar arithmetic (spec: Y07 item 7)."""
    rows = sorted({0, int(features.shape[0]) - 1})
    pairs = [(r, k) for r in rows for k in range(C.N_KEYS)]
    scalar = scorer.scalar_events(features, pairs)
    batch = events[[r for r, _ in pairs], [k for _, k in pairs]]
    if not bool((scalar == batch).all()):
        raise C.IntegrityHold("SCALAR_AUDIT_MISMATCH", "chunk edge pictures differ from the official scalar arithmetic")


def features_digest(features) -> str:
    return C.array_digest(features, "<f4")


def load_role_packed(directory: Path, items: Sequence[ImageItem], *, role: str, chunk_rows: int, binding_sha256: str,
                     key_ids_sha256: str, run_id: str, verify_only: bool = False):
    """All verified chunks of a role as one uint8 [N,24] CUDA tensor (rows in physical order)."""
    torch = gpu.require_cuda()
    parts, receipts = [], []
    for start, stop in chunk_ranges(len(items), chunk_rows):
        part_items = items[start:stop]
        loaded = restore_or_none(directory, role=role, start=start, stop=stop, items=part_items,
                                 binding_sha256=binding_sha256, key_ids_sha256=key_ids_sha256, run_id=run_id)
        if loaded is None:
            raise C.IntegrityHold("CHUNK_MISSING", f"{role} rows [{start},{stop}) are not committed")
        packed, receipt = loaded
        receipts.append(receipt)
        if not verify_only:
            parts.append(torch.from_numpy(packed))
    if verify_only:
        return None, receipts
    return torch.cat(parts, dim=0).to("cuda"), receipts


def inherit_chunk(parent_dir: Path, child_dir: Path, *, parent_run_id: str, child_run_id: str, role: str, start: int, stop: int,
                  items: Sequence[ImageItem], binding_sha256: str, key_ids_sha256: str) -> dict | None:
    """Fork reuse: copy a parent chunk whose event bits are provably identical (same keys, detector policy and
    ordered inputs).  The payload is copied byte for byte; the receipt is re-issued for the child run and records
    its origin, so the evaluation-access history stays attributable to the parent."""
    import shutil
    payload, receipt_path = chunk_paths(parent_dir, start, stop)
    if not receipt_path.exists():
        return None
    try:
        _, receipt = load_chunk(parent_dir, role=role, start=start, stop=stop, items=items, binding_sha256=binding_sha256,
                                key_ids_sha256=key_ids_sha256, run_id=parent_run_id)
    except (OSError, ValueError, KeyError, EOFError):
        return None
    child_dir.mkdir(parents=True, exist_ok=True)
    target, child_receipt = chunk_paths(child_dir, start, stop)
    if not target.exists():
        shutil.copy2(payload, target)
    issued = {k: v for k, v in receipt.items() if k != "digest"}
    issued.update(run_id=child_run_id, inherited_from={"run_id": parent_run_id, "receipt_digest": receipt["digest"]})
    issued["digest"] = C.canonical_hash(issued)
    if not child_receipt.exists():
        C.atomic_write_json(child_receipt, issued, immutable=True)
    return issued