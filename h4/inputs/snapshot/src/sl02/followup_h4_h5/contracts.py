"""Shared contracts for the PAPER9 H4/H5 independent experiment (Y00-Y09).

CPU responsibilities in this package are limited to file/network/OS I/O, image decoding,
identifier hashing and JSON/CSV parsing.  Every numerical computation runs on the GPU.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..paths import shared_data_root

PROTOCOL_ID = "PAPER9-H4H5-v1"
SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = shared_data_root(PROJECT_ROOT)
RUNS_ROOT = PROJECT_ROOT / "reports" / "followup_h4_h5" / "runs"

N_KEYS = 192
DIM = 2048
N_BLOCKS = 32
TOP_K = 20
ALPHA = 0.001
ROW_BYTES = N_KEYS // 8
N_FOLDS = 5
MAX_PER_AUTHOR = 10
H4_MARGIN = Fraction(1, 100_000_000)
H5_MARGIN = Fraction(1, 20_000)
H4_N_CANDIDATES = (15_000, 20_000, 25_000, 30_000)
H4_PRECISION_LIMIT = Fraction(1, 100_000_000)
H5_PRECISION_LIMIT = Fraction(5, 100_000)
BOOTSTRAP_REPS = 10_000
SENSITIVITY_REPS = 2_000
# Registered detector acceptance angle (nominal FPR 0.001, d = 2048; reports/external_design_v1/x03_rankings.npz)
FROZEN_ANGLE = 1.498090700038472
FROZEN_TAU = 0.07264158871653113
KEY_SEED_TEXT = f"{PROTOCOL_ID}|uniform-keys"
BOOTSTRAP_SEED = 741205

STAGES = tuple(f"Y{i:02d}" for i in range(10))
MODES = ("Fixture", "Research")
HYPOTHESES = ("H4", "H5")
EXECUTION_STATES = ("READY", "RUNNING", "PAUSED", "STOPPED", "NEEDS_INPUT", "COMPLETE")
SCIENTIFIC_STATES = ("NOT_EVALUATED", "HOLD", "MET", "NOT_MET")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_PREREQUISITE = 3
EXIT_NEEDS_INPUT = 4
EXIT_STOPPED = 5
EXIT_VERIFY_FAILED = 6
EXIT_BUSY = 7

KST = timezone(timedelta(hours=9), "KST")


class ContractError(ValueError):
    """An input, fingerprint or file-contract violation."""


class NeedsInput(RuntimeError):
    """A recoverable failure that requires a user action before resuming."""

    def __init__(self, reason_code: str, message: str, *, affected: str = "", expected: Any = None,
                 observed: Any = None, action: str = ""):
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message
        self.affected = affected
        self.expected = expected
        self.observed = observed
        self.action = action or message


class IntegrityHold(RuntimeError):
    """Data or numerical integrity failed; the affected hypothesis must be HOLD."""

    def __init__(self, reason_code: str, message: str, *, hypotheses: Iterable[str] = HYPOTHESES):
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message
        self.hypotheses = tuple(hypotheses)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


# --------------------------------------------------------------------------- time
def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(moment: datetime | None = None) -> str:
    return (moment or utc_now()).isoformat(timespec="microseconds")


def kst_clock(moment: datetime | float | None = None) -> str:
    if moment is None:
        moment = utc_now()
    elif isinstance(moment, (int, float)):
        moment = datetime.fromtimestamp(moment, timezone.utc)
    return moment.astimezone(KST).strftime("%H:%M:%S")


def kst_stamp(moment: datetime | float | None = None) -> str:
    if moment is None:
        moment = utc_now()
    elif isinstance(moment, (int, float)):
        moment = datetime.fromtimestamp(moment, timezone.utc)
    return moment.astimezone(KST).strftime("%Y-%m-%d %H:%M:%S")


def hms(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "산정 중"
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


# ------------------------------------------------------------------------- hashing
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")


def canonical_json(value: Any) -> bytes:
    """Deterministic UTF-8 serialisation used for every content fingerprint."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                      default=_json_default).encode("utf-8")


def canonical_hash(value: Any) -> str:
    return sha256_bytes(canonical_json(value))


def to_numpy(value: Any) -> np.ndarray:
    """Host copy of a tensor/array: the I/O boundary of the GPU pipeline."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def array_bytes(value: Any, dtype: str | None = None) -> bytes:
    """C-order little-endian bytes (``dtype`` such as '<f8', '<i8', 'u1')."""
    array = to_numpy(value)
    if dtype is not None:
        array = array.astype(np.dtype(dtype), copy=False)
    elif array.dtype.byteorder == ">":
        array = array.astype(array.dtype.newbyteorder("<"))
    return np.ascontiguousarray(array).tobytes(order="C")


def array_digest(value: Any, dtype: str | None = None) -> str:
    """SHA-256 of the raw C-order little-endian content (independent of any container format)."""
    return sha256_bytes(array_bytes(value, dtype))


def array_identity(value: Any, dtype: str | None = None, axes: Iterable[str] | None = None) -> dict:
    array = to_numpy(value)
    if dtype is not None:
        array = array.astype(np.dtype(dtype), copy=False)
    out = {"dtype": np.dtype(array.dtype).str, "shape": list(array.shape), "order": "C",
           "sha256": sha256_bytes(np.ascontiguousarray(array).tobytes(order="C"))}
    if axes is not None:
        out["axes"] = list(axes)
    return out


def ordered_ids_digest(ids: Iterable[str]) -> str:
    """Order-sensitive digest of a sequence of identifiers (NUL separated UTF-8)."""
    digest = hashlib.sha256()
    for item in ids:
        digest.update(str(item).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def hash_order_key(protocol_id: str, namespace: str, normalized_id: str) -> tuple[str, str]:
    """Registered ordering key: SHA-256('protocol|namespace|id') then the id itself."""
    return hashlib.sha256(f"{protocol_id}|{namespace}|{normalized_id}".encode("utf-8")).hexdigest(), normalized_id


# ------------------------------------------------------------------------------ JSON
def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(name: str):
    raise ContractError(f"Non-finite JSON constant: {name}")


def loads_strict(text: str | bytes) -> Any:
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig")
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def sharing_retry(action, attempts: int = 20, delay: float = 0.05):
    """Bounded retry for transient Windows sharing violations."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(delay)


def read_json(path: str | os.PathLike, default: Any = ...) -> Any:
    try:
        return loads_strict(sharing_retry(lambda: Path(path).read_bytes()))
    except FileNotFoundError:
        if default is ...:
            raise
        return default


def atomic_write_bytes(path: str | os.PathLike, payload: bytes, *, immutable: bool = False) -> str:
    """Temp file in the same directory, flush+fsync, atomic rename, reopen and verify."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256_bytes(payload)
    if immutable and path.exists():
        if sha256_file(path) != expected:
            raise ContractError(f"Sealed file already exists with different content: {path}")
        return expected
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with open(temporary, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        sharing_retry(lambda: os.replace(temporary, path))
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    if sha256_file(path) != expected:
        raise ContractError(f"Re-read verification failed: {path}")
    return expected


def atomic_write_json(path: str | os.PathLike, value: Any, *, immutable: bool = False) -> str:
    payload = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False,
                          default=_json_default) + "\n").encode("utf-8")
    return atomic_write_bytes(path, payload, immutable=immutable)


def atomic_write_npz(path: str | os.PathLike, arrays: dict[str, Any], *, immutable: bool = False,
                     compressed: bool = False) -> str:
    buffer = io.BytesIO()
    prepared = {name: to_numpy(value) for name, value in arrays.items()}
    (np.savez_compressed if compressed else np.savez)(buffer, **prepared)
    return atomic_write_bytes(path, buffer.getvalue(), immutable=immutable)


def read_npz(path: str | os.PathLike) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def append_jsonl(path: str | os.PathLike, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n"

    def write():
        with open(path, "a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    sharing_retry(write)


def read_jsonl(path: str | os.PathLike) -> list[Any]:
    rows = []
    with open(path, encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                rows.append(loads_strict(line))
    return rows


# ------------------------------------------------------------------------------ paths
def _canonical_path(path: str | os.PathLike) -> Path:
    """Absolute path with symlinks resolved for the existing part; the Windows extended-length prefix that Python
    3.12.0 may add for partly existing paths is removed so that equal locations always compare equal."""
    absolute = Path(os.path.abspath(path))
    existing, tail = absolute, []
    while not existing.exists() and existing != existing.parent:
        tail.append(existing.name)
        existing = existing.parent
    base = os.path.realpath(existing)
    if base.startswith("\\\\?\\") and not base.startswith("\\\\?\\UNC\\"):
        base = base[4:]
    return Path(base).joinpath(*reversed(tail))


def require_within(path: str | os.PathLike, *roots: str | os.PathLike) -> Path:
    """Resolve ``path`` and require that it lies inside one of ``roots`` (no symlink escape)."""
    resolved = _canonical_path(path)
    for root in roots:
        base = _canonical_path(root)
        if resolved == base or resolved.is_relative_to(base):
            return resolved
    raise ContractError(f"Path escapes the permitted roots: {resolved}")


def valid_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise ContractError("run id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    return run_id


def relpath(path: str | os.PathLike, base: str | os.PathLike) -> str:
    return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()


def file_entry(role: str, path: str | os.PathLike, base: str | os.PathLike, **extra: Any) -> dict:
    path = Path(path)
    return {"role": role, "relpath": relpath(path, base), "sha256": sha256_file(path),
            "bytes": path.stat().st_size, **extra}


def source_fingerprint(project: Path | None = None) -> dict:
    """SHA-256 of every source file that defines the H4/H5 experiment."""
    project = Path(project or PROJECT_ROOT)
    paths = sorted((project / "src" / "sl02" / "followup_h4_h5").glob("*.py"))
    for extra in ("scripts/Invoke-H4H5.ps1", "reproduction/recount_h4_h5.py"):
        if (project / extra).exists():
            paths.append(project / extra)
    files = {p.relative_to(project).as_posix(): sha256_file(p) for p in paths}
    return {"files": files, "sha256": canonical_hash(files)}


# ---------------------------------------------------------------------------- receipts
RECEIPT_KEYS = ("schema_version", "run_id", "mode", "stage", "execution_state", "scientific_state",
                "upstream_receipts", "inputs", "outputs", "config_sha256", "code_sha256")


def make_receipt(*, run_id: str, mode: str, stage: str, scientific_state: dict, upstream_receipts: dict,
                 inputs: list, outputs: list, config_sha256: str, code_sha256: str,
                 execution_state: str = "COMPLETE", extra: dict | None = None) -> dict:
    receipt = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "mode": mode, "stage": stage,
               "execution_state": execution_state, "scientific_state": dict(scientific_state),
               "upstream_receipts": dict(upstream_receipts), "inputs": list(inputs), "outputs": list(outputs),
               "config_sha256": config_sha256, "code_sha256": code_sha256,
               "created_utc": utc_iso()}
    if extra:
        receipt.update(extra)
    return receipt


def validate_receipt(receipt: dict) -> dict:
    require(isinstance(receipt, dict) and all(key in receipt for key in RECEIPT_KEYS), "Incomplete receipt")
    require(receipt["schema_version"] == SCHEMA_VERSION, "Unknown receipt schema")
    require(receipt["mode"] in MODES and receipt["stage"] in STAGES, "Invalid receipt mode/stage")
    require(receipt["execution_state"] in EXECUTION_STATES, "Invalid execution state")
    state = receipt["scientific_state"]
    require(isinstance(state, dict) and set(state) == set(HYPOTHESES)
            and all(v in SCIENTIFIC_STATES for v in state.values()), "Invalid scientific state")
    return receipt


def receipt_digest(receipt: dict) -> str:
    """Fingerprint of a receipt: canonical JSON of every field (receipts never contain their own digest)."""
    return canonical_hash(receipt)
