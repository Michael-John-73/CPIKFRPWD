#!/usr/bin/env python
"""PAPER9 H4/H5 independent GPU recount.

Re-derives the Y08 verdicts of the H4/H5 experiment from the RAW package members (packed event bits,
float64 forecasts as ``float.hex`` text, sealed top-20 ranks, calibration inputs) and compares them with
``primary_results.json``.  It shares NO code with the experiment (no ``sl02`` import).

Run (from the unzipped package, GPU required, no network, no CPU fallback)::

    python -I -B recount_h4_h5.py                       # verdict recount + comparison
    python -I -B recount_h4_h5.py --replay-calibration  # also replay the H4 calibration
    python -I -B recount_h4_h5.py --selftest            # built-in boundary vectors only

Division of labour: the CPU only reads/writes files, parses text and formats numbers.  Every numerical
operation - bit unpacking, per-key counting, exact big-integer H4 arithmetic, H5 integer arithmetic,
rank/tie checks, calibration replay and the KKT optimality checks - runs on the CUDA device with torch
tensors.  Python integers are used only to *parse* decimal text / build constants as limb digits and to
*print* exact results; no decision is taken with them.

Exact H4 arithmetic (a different design from the primary's radix-2^24 fixed point)
-----------------------------------------------------------------------------------
H4 is evaluated with the FACTORED identity  (qB-qC)(qB+qC-2c/n)  per cell (the primary sums squares).
Every float64 is split with ``frexp`` into an integer mantissa M<2^53 and an exponent and written as the
integer Q = q*2^F (F = -lowest set-bit exponent over all values).  With A = QB-QC and
B = n(QB+QC) - 2c*2^F (both integers) the cell value is A*B / (n*2^(2F)).  Integers are *signed-digit limbs of
radix 2^16* (little endian int64 tensors): addition/subtraction/scaling act digit-wise, multiplication is a
digit convolution whose column sums are accumulated over the 192 keys and 32 blocks (|digit| < 2^16 after an
explicit carry pass, so a column sum is below 2^32 * limbs * 6144 << 2^63), and an explicit sequential carry
pass yields the unique normal form (digits in [0,2^16), signed top digit).  The decision
S*10^8 > n*cells*2^(2F) is taken on those digits; the squares form sum (nQ-c2^F)^2 is evaluated as a
self-check and must satisfy  U_B - U_C = n*S  exactly.  Comparison with the primary's fraction strings is
a cross-multiplication in the same limb arithmetic.  H5 uses int64 only (E = max(1000c-n, 0)).

Exit codes: 0 identical/verified | 2 usage | 10 no GPU | 11 package/manifest | 12 format/ID/order |
13 per-key counts differ | 14 H4 differs | 15 H5 differs | 16 calibration replay | 17 self-test |
18 primary_results malformed | 19 GPU memory exhausted | 1 internal error.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np

EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2
EXIT_NO_GPU, EXIT_PACKAGE, EXIT_FORMAT = 10, 11, 12
EXIT_COUNTS, EXIT_H4, EXIT_H5, EXIT_CALIBRATION = 13, 14, 15, 16
EXIT_SELFTEST, EXIT_PRIMARY, EXIT_OOM = 17, 18, 19

N_KEYS, ROW_BYTES, N_BLOCKS, N_FOLDS = 192, 24, 32, 5
MODELS = ("Bingham", "ACG")
CONDS = ("B", "Cplus")
VIEWS = ("V1", "V2")
H5_METHODS = ("candidate", "G240", "G160")
HYPOTHESES = ("H4", "H5")
PRIMARY_SCHEMA = "paper9-h4h5-primary-results-v1"
MANIFEST_SCHEMA = "paper9-h4h5-repro-manifest-v1"
REPORT_NAME = "recount_report.json"
OUTPUT_NAMES = {REPORT_NAME, "recount_log.txt"}
KST = timezone(timedelta(hours=9))
H4_MARGIN = (1, 100_000_000)      # numerator, denominator of 1/10^8 FPR^2
H5_MARGIN_DEN = 20_000            # margin 1/20000 FPR

try:
    import torch
except ImportError as _error:  # pragma: no cover - environment failure
    print(f"[FATAL] PyTorch를 불러올 수 없습니다: {_error}\n[조치] CUDA 빌드 PyTorch가 설치된 환경(.venv)에서 실행하십시오.", flush=True)
    sys.exit(EXIT_NO_GPU)

DEV = None


class Fail(Exception):
    """A verification failure with a distinct exit code and tag."""

    def __init__(self, code, tag, message):
        super().__init__(message)
        self.code, self.tag, self.message = code, tag, message


# ----------------------------------------------------------------------------- console
def kst_clock(moment=None):
    moment = time.time() if moment is None else moment
    return datetime.fromtimestamp(moment, timezone.utc).astimezone(KST).strftime("%H:%M:%S")


def kst_stamp(moment=None):
    moment = time.time() if moment is None else moment
    return datetime.fromtimestamp(moment, timezone.utc).astimezone(KST).strftime("%Y-%m-%d %H:%M:%S")


def hms(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def gpu_text():
    if DEV is None or not torch.cuda.is_available():
        return "GPU 없음"
    free, total = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
    util = "n/a"
    try:
        util = f"{int(torch.cuda.utilization())}%"
    except Exception:
        pass
    return f"GPU {name} {util} | VRAM {(total - free) / 2**30:.1f}/{total / 2**30:.1f} GiB"


class Progress:
    """[ECHO] console lines: KST clock, stage, bar, completed/total, elapsed, ETA, finish time, GPU and VRAM."""

    def __init__(self, total, title="재집계"):
        self.total, self.done, self.title = total, 0, title
        self.start = time.monotonic()

    def line(self, label):
        elapsed = time.monotonic() - self.start
        if self.done > 0:
            remaining = elapsed * (self.total - self.done) / self.done
            remain, finish = hms(remaining), kst_clock(time.time() + remaining) + " KST"
        else:
            remain, finish = "산정 중", "산정 중"
        pct = int(100 * self.done / self.total)
        bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
        print(f"[ECHO] {kst_clock()} KST | {self.title} {label} | [{bar}] {pct}% | {self.done}/{self.total} 단계 | "
              f"경과 {hms(elapsed)} | 남음 {remain} | 완료예정 {finish} | {gpu_text()}", flush=True)

    def step(self, label):
        self.done += 1
        self.line(label)


# ------------------------------------------------------------------------------- GPU
def init_gpu():
    global DEV
    if not torch.cuda.is_available():
        raise Fail(EXIT_NO_GPU, "NO_GPU", "CUDA GPU를 사용할 수 없습니다. 이 재집계는 GPU 전용이며 CPU로 대체하지 않습니다. "
                                         "NVIDIA 드라이버와 CUDA 빌드 PyTorch를 확인하십시오.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    DEV = torch.device("cuda", 0)
    return DEV


def is_oom(error):
    text = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and ("out of memory" in text or "alloc_failed" in text))


def with_oom_retry(function, attempts=6):
    """Run ``function``; on a GPU out-of-memory release the cache, wait and retry (never silently skip)."""
    delay = 0.5
    for attempt in range(attempts):
        try:
            return function()
        except BaseException as error:
            if not is_oom(error):
                raise
            torch.cuda.empty_cache()
            if attempt + 1 == attempts:
                raise Fail(EXIT_OOM, "GPU_OOM", "GPU 메모리가 부족합니다. 다른 GPU 프로그램을 종료한 뒤 같은 명령을 다시 실행하십시오.") from error
            print(f"[ECHO] {kst_clock()} KST | GPU 메모리 부족 - {delay:.1f}초 대기 후 재시도 ({attempt + 1}/{attempts})", flush=True)
            time.sleep(delay)
            delay = min(8.0, delay * 2)


# -------------------------------------------------------------------------------- files
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _constant(name):
    raise ValueError(f"non-finite JSON constant {name}")


def load_json(path, code=EXIT_FORMAT, tag="JSON_INVALID"):
    try:
        with open(path, "rb") as stream:
            return json.loads(stream.read().decode("utf-8-sig"), object_pairs_hook=_pairs, parse_constant=_constant)
    except FileNotFoundError as error:
        raise Fail(code, tag, f"파일이 없습니다: {os.path.basename(path)}") from error
    except (ValueError, UnicodeDecodeError) as error:
        raise Fail(code, tag, f"JSON을 읽을 수 없습니다 {os.path.basename(path)}: {error}") from error


def read_lines(path):
    with open(path, "rb") as stream:
        text = stream.read().decode("utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def ordered_ids_digest(ids):
    digest = hashlib.sha256()
    for item in ids:
        digest.update(item.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def counts_digest(counts):
    """SHA-256 of the int64 little-endian bytes of a per-key counts vector."""
    return hashlib.sha256(counts.detach().cpu().numpy().astype("<i8").tobytes()).hexdigest()


# --------------------------------------------------------------- exact limb arithmetic
BITS = 16
MASK = (1 << BITS) - 1


def float_limbs(x, F, L):
    """Signed-digit limbs (radix 2^16, int64 [..., L]) of the integer x*2^F for a float64 tensor ``x``."""
    mant, expo = torch.frexp(x)
    nz = mant != 0
    mag = (mant.abs() * 9007199254740992.0).to(torch.int64)  # |m|*2^53, exact
    sign = torch.where(mant < 0, -1, 1).to(torch.int64)
    shift = expo.to(torch.int64) - 53 + F
    if bool(((shift < 0) & nz).any()):
        raise Fail(EXIT_ERROR, "LIMB_SCALE", "internal: fixed-point scale too small")
    digits = []
    for i in range(L):
        pos = BITS * i - shift
        right = torch.bitwise_right_shift(mag, pos.clamp(0, 62)) & MASK
        t = (-pos).clamp(0, BITS)
        left = torch.bitwise_left_shift(mag & torch.bitwise_right_shift(torch.full_like(t, MASK), t), t)
        digits.append(torch.where(pos >= 0, right, left) * sign * nz)
    return torch.stack(digits, dim=-1)


def carry(d):
    """Explicit carry pass: digits [0,2^16) except the signed top digit (unique normal form)."""
    d = d.clone()
    for i in range(d.shape[-1] - 1):
        c = d[..., i] >> BITS
        d[..., i] = d[..., i] & MASK
        d[..., i + 1] = d[..., i + 1] + c
    return d


def pad(d, L):
    if d.shape[-1] >= L:
        return d
    extra = torch.zeros(d.shape[:-1] + (L - d.shape[-1],), dtype=d.dtype, device=d.device)
    return torch.cat([d, extra], dim=-1)


def conv(a, b):
    """Column sums of digit products: [..., La] x [..., Lb] -> [..., La+Lb-1] (leading dims broadcast)."""
    La, Lb = a.shape[-1], b.shape[-1]
    lead = torch.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    out = torch.zeros(lead + (La + Lb - 1,), dtype=torch.int64, device=a.device)
    for i in range(La):
        out[..., i:i + Lb] += a[..., i:i + 1] * b
    return out


def digit_sign(d):
    """Sign (-1/0/1) of normalised digits [..., L]."""
    top = d[..., -1]
    lower = (d[..., :-1] != 0).any(dim=-1)
    one = torch.ones_like(top)
    return torch.where(top > 0, one, torch.where(top < 0, -one, torch.where(lower, one, torch.zeros_like(top))))


def digits_to_int(row):
    """Printing helper: Python integer of one normalised digit row (list of ints)."""
    value = 0
    for i, digit in enumerate(row):
        value += int(digit) << (BITS * i)
    return value


def int_to_digits(value, L):
    """Parsing helper: signed-digit list of a Python integer (sign carried by every digit)."""
    sign = -1 if value < 0 else 1
    magnitude, out = abs(value), []
    for _ in range(L):
        out.append(sign * (magnitude & MASK))
        magnitude >>= BITS
    if magnitude:
        raise Fail(EXIT_PRIMARY, "NUMBER_TOO_LARGE", "number does not fit the limb width")
    return out


def const_digits(value, L=None):
    """Constant (parsed decimal / margin / denominator) as a signed-digit tensor on the GPU."""
    width = L if L is not None else max(1, (abs(int(value)).bit_length() + BITS - 1) // BITS)
    return torch.tensor(int_to_digits(int(value), width), dtype=torch.int64, device=DEV)


def reduced(num, den):
    g = math.gcd(abs(num), den) or 1
    return f"{num // g}/{den // g}"


def parse_fraction(text, where):
    try:
        if not isinstance(text, str):
            raise ValueError("not a string")
        if "/" in text:
            p, q = text.split("/")
            p, q = int(p), int(q)
        else:
            p, q = int(text), 1
        if q <= 0:
            raise ValueError("denominator must be positive")
        return p, q
    except ValueError as error:
        raise Fail(EXIT_PRIMARY, "FRACTION_INVALID", f"{where}: 분수 형식이 올바르지 않습니다 ({text!r}): {error}") from error


def cross_equal(num_digits, den_int, p, q):
    """GPU test  num/den == p/q  (num: normalised digit tensor [L]; den, p, q: parsed Python integers)."""
    qd, pd, dd = const_digits(q), const_digits(p), const_digits(den_int)
    width = max(num_digits.shape[-1] + qd.shape[-1], dd.shape[-1] + pd.shape[-1]) + 2
    left = carry(pad(conv(num_digits, qd), width))
    right = carry(pad(conv(dd, pd), width))
    return bool(torch.equal(left, right))


# ---------------------------------------------------------------------------- H4 exact
def h4_exact(qB, qC, counts, n_views, margin=H4_MARGIN):
    """Exact H4 evaluation.  qB,qC float64 [M,NB,NK]; counts int64 [V,NK]; n_views: rows per view.

    Returns normalised limb tensors (GPU) and the bookkeeping needed to print/compare exact fractions.
    delta(m,v) = S / (n_v * NB*NK * 2^(2F)) with S = sum over cells of A*B (factored form).
    """
    M, NB, NK = qB.shape
    V = counts.shape[0]
    cells = NB * NK
    mb, eb = torch.frexp(qB)
    mc, ec = torch.frexp(qC)
    nzb, nzc = mb != 0, mc != 0
    sentinel = 1 << 20
    lowest = int(torch.minimum(torch.where(nzb, eb.to(torch.int64) - 53, sentinel),
                               torch.where(nzc, ec.to(torch.int64) - 53, sentinel)).min())
    F = 0 if lowest >= sentinel else max(0, -lowest)
    top_b = int(eb[nzb].max()) if bool(nzb.any()) else 0
    top_c = int(ec[nzc].max()) if bool(nzc.any()) else 0
    emax = max(top_b, top_c, 0)
    nmax = max(int(x) for x in n_views)
    cmax = int(counts.max())
    if cmax >= 1 << 40 or nmax >= 1 << 40:
        raise Fail(EXIT_FORMAT, "COUNT_RANGE", "행 수 또는 계수가 허용 범위(2^40)를 넘습니다.")
    need = F + emax + 3 + max(nmax.bit_length(), cmax.bit_length() + 1)
    LB = need // BITS + 2
    LA = (F + emax + 2) // BITS + 2
    NC = max(LA + LB - 1, (2 * F) // BITS + 6) + 4
    QB = float_limbs(qB, F, LB)
    QC = float_limbs(qC, F, LB)
    A = (QB - QC)[..., :LA]
    n_t = torch.tensor([int(x) for x in n_views], dtype=torch.int64, device=DEV)
    findex = F // BITS
    two_c = ((2 * counts) << (F % BITS)).view(1, V, 1, NK)
    one_c = (counts << (F % BITS)).view(1, V, 1, NK)
    Bint = ((QB + QC).unsqueeze(1) * n_t.view(1, V, 1, 1, 1)).clone()
    Bint[..., findex] -= two_c
    Bint = carry(Bint)
    XB = (QB.unsqueeze(1) * n_t.view(1, V, 1, 1, 1)).clone()
    XB[..., findex] -= one_c
    XB = carry(XB)
    XC = (QC.unsqueeze(1) * n_t.view(1, V, 1, 1, 1)).clone()
    XC[..., findex] -= one_c
    XC = carry(XC)

    def sums(cols):
        block = cols.sum(dim=3)                       # over keys   -> [M,V,NB,C]
        return carry(pad(block, NC)), carry(pad(block.sum(dim=2), NC))   # per block, total

    S_blk, S_tot = sums(conv(A.unsqueeze(1), Bint))
    UB_blk, UB_tot = sums(conv(XB, XB))
    UC_blk, UC_tot = sums(conv(XC, XC))
    # exact self-check of the two algebraic forms: U_B - U_C == n * S (per block and in total)
    ident_blk = bool(torch.equal(carry(pad(UB_blk - UC_blk, NC)), carry(S_blk * n_t.view(1, V, 1, 1))))
    ident_tot = bool(torch.equal(carry(pad(UB_tot - UC_tot, NC)), carry(S_tot * n_t.view(1, V, 1))))
    # decision: S*margin_den - margin_num*n*cells*2^(2F)  (> 0  <=>  delta > margin)
    T = carry(S_tot * margin[1])
    R = torch.stack([const_digits(margin[0] * int(n) * cells << (2 * F), NC) for n in n_views])   # [V,NC]
    D = carry(T - R.unsqueeze(0))
    return dict(F=F, M=M, V=V, NB=NB, NK=NK, cells=cells, NC=NC, S_tot=S_tot, S_blk=S_blk, UB_tot=UB_tot,
                UC_tot=UC_tot, UB_blk=UB_blk, UC_blk=UC_blk, D=D, sign=digit_sign(D), ident_tot=ident_tot,
                ident_blk=ident_blk, n_views=[int(x) for x in n_views], margin=margin)


def model_name(result, m):
    return MODELS[m] if result["M"] == 2 else str(m)


def view_name(result, v):
    return VIEWS[v] if result["V"] == 2 else str(v)


def h4_format(result):
    """Exact fractions (strings) of an :func:`h4_exact` result; printing/serialisation only."""
    F, cells, NK = result["F"], result["cells"], result["NK"]
    S_tot, D = result["S_tot"].cpu().tolist(), result["D"].cpu().tolist()
    UB, UC = result["UB_tot"].cpu().tolist(), result["UC_tot"].cpu().tolist()
    UB_blk, UC_blk = result["UB_blk"].cpu().tolist(), result["UC_blk"].cpu().tolist()
    S_blk, sign = result["S_blk"].cpu().tolist(), result["sign"].cpu().tolist()
    md = result["margin"]
    out = {}
    for m in range(result["M"]):
        for v in range(result["V"]):
            n = result["n_views"][v]
            den = (n * cells) << (2 * F)
            s_int = digits_to_int(S_tot[m][v])
            block_den = (n * n * NK) << (2 * F)
            out.setdefault(model_name(result, m), {})[view_name(result, v)] = {
                "n": n,
                "delta": reduced(s_int, den),
                "delta_float": s_int / den,
                "distance_to_margin": reduced(digits_to_int(D[m][v]), md[1] * den),
                "greater_than_margin": bool(sign[m][v] > 0),
                "mse_B": reduced(digits_to_int(UB[m][v]), (n * n * cells) << (2 * F)),
                "mse_Cplus": reduced(digits_to_int(UC[m][v]), (n * n * cells) << (2 * F)),
                "block_delta": [reduced(digits_to_int(S_blk[m][v][b]), (n * NK) << (2 * F)) for b in range(result["NB"])],
                "block_mse_B": [reduced(digits_to_int(UB_blk[m][v][b]), block_den) for b in range(result["NB"])],
                "block_mse_Cplus": [reduced(digits_to_int(UC_blk[m][v][b]), block_den) for b in range(result["NB"])],
            }
    return out


# ---------------------------------------------------------------------------- H5 exact
def class_of(net, n):
    """+1 / 0 / -1 by exact integer cross-multiplication: D>1/20000 <=> 20000*N > 1000*20*n."""
    lhs = H5_MARGIN_DEN * net
    rhs = 1000 * 20 * n
    return torch.where(lhs > rhs, 1, torch.where(lhs < -rhs, -1, 0)).to(torch.int64)


def h5_core(counts, n_views, tops):
    """H5 integer recount.  counts int64 [V,192]; n_views list; tops int64 [2,B,20] (candidate, G240)."""
    n_t = torch.tensor([int(x) for x in n_views], dtype=torch.int64, device=DEV)
    excess = (1000 * counts - n_t[:, None]).clamp(min=0)                       # [V,192] scaled by 1000
    captured = torch.stack([excess[:, tops[m]].sum(dim=-1) for m in range(2)])  # [2,V,B]
    net = captured[0] - captured[1]                                            # [V,B]
    cls = class_of(net, n_t[:, None])                                          # [V,B]
    positive = (cls == 1).all(dim=0)
    negative = (cls == -1).all(dim=0)
    block_class = torch.where(positive, 1, torch.where(negative, -1, 0)).to(torch.int64)
    states = torch.tensor([1, 0, -1], dtype=torch.int64, device=DEV)
    one1 = (cls[0][:, None] == states[None, :]).to(torch.int64)                # [B,3]
    one2 = (cls[1][:, None] == states[None, :]).to(torch.int64)
    cross = (one1[:, :, None] * one2[:, None, :]).sum(dim=0)                   # [3,3] rows V1 (+,0,-), cols V2
    n_pos, n_neg = int(positive.sum()), int(negative.sum())
    return dict(excess=excess, captured=captured, net=net, cls=cls, block_class=block_class, crosstab=cross,
                positive=n_pos, negative=n_neg, other=int(block_class.numel()) - n_pos - n_neg,
                met=bool(n_pos >= 4 and n_neg >= 4), n_views=[int(x) for x in n_views])


def h5_aux(core, counts, n_views, tops, g160):
    """Auxiliary integer quantities: G160 effects, signed differences, uniform expectation, overlaps."""
    n_t = torch.tensor([int(x) for x in n_views], dtype=torch.int64, device=DEV)
    signed = 1000 * counts - n_t[:, None]                                       # [V,192] (no positive part)
    out = {}
    if g160 is not None:
        out["g160_net_scaled"] = (core["captured"][0] - core["excess"][:, g160].sum(dim=-1)).T.cpu().tolist()
    out["signed_net_scaled"] = (signed[:, tops[0]].sum(dim=-1) - signed[:, tops[1]].sum(dim=-1)).T.cpu().tolist()
    total = core["excess"].sum(dim=-1)
    out["uniform_expected_scaled"] = [reduced(int(t) * 20, 192) for t in total.cpu().tolist()]
    out["excess_keys"] = (core["excess"] > 0).sum(dim=-1).cpu().tolist()
    overlap = {}
    for name, idx in (("candidate", 0), ("G240", 1)):
        member = torch.zeros((tops.shape[1], N_KEYS), dtype=torch.int64, device=DEV)
        member.scatter_(1, tops[idx], 1)
        inter = (member[:, None, :] * member[None, :, :]).sum(dim=-1)
        values = inter[torch.triu(torch.ones_like(inter, dtype=torch.bool), diagonal=1)]
        overlap[name] = {"pairs": int(values.numel()), "sum": int(values.sum()), "min": int(values.min()),
                         "max": int(values.max())}
    out["overlap"] = overlap
    return out


# ------------------------------------------------------------------------ package I/O
def safe_member(name):
    if (not isinstance(name, str) or not name or name.startswith(("/", "\\")) or ":" in name
            or ".." in name.replace("\\", "/").split("/")):
        raise Fail(EXIT_PACKAGE, "MEMBER_NAME", f"허용되지 않는 구성원 이름: {name!r}")
    return name.replace("\\", "/")


def verify_manifest(pkg, progress):
    path = os.path.join(pkg, "manifest.json")
    if not os.path.isfile(path):
        raise Fail(EXIT_PACKAGE, "MANIFEST_MISSING", f"manifest.json이 없습니다: {pkg}")
    manifest = load_json(path, EXIT_PACKAGE, "MANIFEST_UNREADABLE")
    if (not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA
            or not isinstance(manifest.get("members"), dict)):
        raise Fail(EXIT_PACKAGE, "MANIFEST_SCHEMA", "manifest.json 스키마가 올바르지 않습니다.")
    members = manifest["members"]
    for name, meta in sorted(members.items()):
        rel = safe_member(name)
        target = os.path.join(pkg, *rel.split("/"))
        if not os.path.isfile(target):
            raise Fail(EXIT_PACKAGE, "MEMBER_MISSING", f"구성원이 없습니다: {name}")
        size = os.path.getsize(target)
        if size != meta.get("bytes"):
            raise Fail(EXIT_PACKAGE, "SIZE_MISMATCH", f"크기 불일치 {name}: 매니페스트 {meta.get('bytes')} / 실제 {size}")
        actual = sha256_file(target)
        if actual != meta.get("sha256"):
            raise Fail(EXIT_PACKAGE, "SHA256_MISMATCH", f"SHA-256 불일치 {name}: 매니페스트 {meta.get('sha256')} / 실제 {actual}")
    listed = set(members) | {"manifest.json"}
    for root, _, files in os.walk(pkg):
        for file in files:
            rel = os.path.relpath(os.path.join(root, file), pkg).replace("\\", "/")
            if rel not in listed and rel not in OUTPUT_NAMES and not file.startswith("."):
                raise Fail(EXIT_PACKAGE, "UNLISTED_MEMBER", f"매니페스트에 없는 파일: {rel}")
    progress.step(f"매니페스트 검증: 구성원 {len(members)}개 SHA-256·크기 일치")
    return manifest


def member_path(pkg, manifest, name):
    if name not in manifest["members"]:
        raise Fail(EXIT_FORMAT, "MEMBER_NOT_LISTED", f"필요한 구성원이 매니페스트에 없습니다: {name}")
    return os.path.join(pkg, *name.split("/"))


def read_keys(pkg, manifest):
    keys = load_json(member_path(pkg, manifest, "keys.json"))
    if keys.get("key_ids") != list(range(N_KEYS)):
        raise Fail(EXIT_FORMAT, "KEY_ORDER", "keys.json: 키 ID 열 순서가 0..191과 같지 않습니다 (열 뒤바뀜·누락·중복).")
    if keys.get("block_ids") != list(range(N_BLOCKS)):
        raise Fail(EXIT_FORMAT, "BLOCK_ORDER", "keys.json: 블록 ID 순서가 0..31과 같지 않습니다.")
    return keys


def read_views(pkg, manifest):
    views = load_json(member_path(pkg, manifest, "views.json"))
    if sorted(views.get("views", {})) != list(VIEWS):
        raise Fail(EXIT_FORMAT, "VIEWS", "views.json: V1/V2 명부가 필요합니다.")
    active = manifest.get("active")
    if (not isinstance(active, dict) or set(active) != set(HYPOTHESES)
            or not all(isinstance(v, bool) for v in active.values()) or views.get("active") != active):
        raise Fail(EXIT_FORMAT, "ACTIVE_FLAGS", "활성 가설 표시가 매니페스트와 views.json에서 다르거나 형식이 올바르지 않습니다.")
    info, seen_ids, author_sets = {}, set(), {}
    for view in VIEWS:
        item = views["views"][view]
        ids = read_lines(member_path(pkg, manifest, item["row_ids"]))
        rows = item["physical_rows"]
        if len(ids) != rows or len(set(ids)) != rows or any(not text for text in ids):
            raise Fail(EXIT_FORMAT, "ROW_IDS", f"{view}: 행 ID 개수/중복/빈 값 오류 (선언 {rows}, 실제 {len(ids)}, 고유 {len(set(ids))})")
        if ordered_ids_digest(ids) != item["row_order_sha256"]:
            raise Fail(EXIT_FORMAT, "ROW_ORDER", f"{view}: 행 ID 순서 지문이 views.json과 다릅니다 (행 순서 바뀜).")
        if seen_ids & set(ids):
            raise Fail(EXIT_FORMAT, "ROW_OVERLAP", "V1과 V2가 같은 이미지 행 ID를 공유합니다.")
        seen_ids |= set(ids)
        ev_path = member_path(pkg, manifest, item["events"])
        if os.path.getsize(ev_path) != rows * ROW_BYTES:
            raise Fail(EXIT_FORMAT, "EVENT_LENGTH", f"{view}: events 길이가 행수×24바이트와 다릅니다 "
                                                   f"({os.path.getsize(ev_path)} != {rows * ROW_BYTES}) - 행 누락/잘림.")
        au_path = member_path(pkg, manifest, item["authors"])
        if os.path.getsize(au_path) != rows * 4:
            raise Fail(EXIT_FORMAT, "AUTHOR_LENGTH", f"{view}: authors 길이가 행수×4바이트와 다릅니다.")
        author = torch.from_numpy(np.fromfile(au_path, dtype="<i4").astype(np.int64)).to(DEV)
        if bool((author < 0).any()):
            raise Fail(EXIT_FORMAT, "AUTHOR_INDEX", f"{view}: 익명 작성자 색인에 음수가 있습니다.")
        distinct = int(torch.unique(author).numel())
        if distinct != item.get("authors_distinct"):
            raise Fail(EXIT_FORMAT, "AUTHOR_COUNT", f"{view}: 작성자 수 불일치 (선언 {item.get('authors_distinct')}, 실제 {distinct}).")
        author_sets[view] = author
        prefix = item.get("prefix", {})
        for h in HYPOTHESES:
            value = prefix.get(h)
            if active[h]:
                if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= rows:
                    raise Fail(EXIT_FORMAT, "PREFIX", f"{view}/{h}: 접두 길이 {value!r}가 1..{rows} 범위가 아닙니다.")
            elif value is not None:
                raise Fail(EXIT_FORMAT, "PREFIX", f"{view}/{h}: 비활성 가설에 접두 길이가 있습니다.")
        info[view] = dict(rows=rows, events=ev_path, authors=au_path, prefix=prefix, ids=ids)
    if bool(torch.isin(author_sets["V1"], author_sets["V2"]).any()):
        raise Fail(EXIT_FORMAT, "AUTHOR_OVERLAP", "V1과 V2가 같은 작성자 그룹을 공유합니다 (작성자 분리 위반).")
    combined = torch.cat([author_sets["V1"], author_sets["V2"]])      # dense, first appearance order over V1 then V2
    previous = torch.cat([torch.full((1,), -1, dtype=torch.int64, device=DEV), torch.cummax(combined, 0).values[:-1]])
    if bool((combined > previous + 1).any()):
        raise Fail(EXIT_FORMAT, "AUTHOR_INDEX", "익명 작성자 색인이 '최초 출현 순서의 조밀한 정수'(V1 다음 V2)가 아닙니다.")
    return active, info


def unpack_gpu(rows_u8):
    """uint8 [R,24] -> int64 0/1 [R,192]; key j = (byte j//8 >> (j%8)) & 1 (own implementation)."""
    shifts = torch.arange(8, dtype=torch.int16, device=rows_u8.device)
    bits = (rows_u8.to(torch.int16).unsqueeze(-1) >> shifts) & 1
    return bits.reshape(rows_u8.shape[0], N_KEYS).to(torch.int64)


def count_prefix(array, prefix, chunk=65_536):
    """Per-key int64 counts of the first ``prefix`` rows of a host uint8 [N,24] array, computed on the GPU."""
    total = torch.zeros(N_KEYS, dtype=torch.int64, device=DEV)
    for start in range(0, prefix, chunk):
        stop = min(prefix, start + chunk)

        def work(start=start, stop=stop):
            block = torch.from_numpy(np.ascontiguousarray(array[start:stop])).to(DEV)
            return unpack_gpu(block).sum(dim=0)

        total += with_oom_retry(work)
    return total


def count_events(info, active, progress):
    counts, digests = {}, {}
    for view in VIEWS:
        item = info[view]
        array = np.fromfile(item["events"], dtype=np.uint8).reshape(item["rows"], ROW_BYTES)
        for h in HYPOTHESES:
            if active[h]:
                counts[(h, view)] = count_prefix(array, item["prefix"][h])
                digests[(h, view)] = counts_digest(counts[(h, view)])
    progress.step("이벤트 비트 계수: " + ", ".join(f"{h}/{v} n={info[v]['prefix'][h]}" for (h, v) in counts))
    return counts, digests


def _parse_hex_table(lines, header, axes, what):
    """Parse a hex table whose first columns follow ``axes`` (list of tuples) in canonical order."""
    if not lines or lines[0] != header or len(lines) != len(axes) + 1:
        raise Fail(EXIT_FORMAT, f"{what}_SHAPE", f"{what}: 머리글/행수 오류 (기대 {len(axes) + 1}줄, 실제 {len(lines)}줄)")
    values = np.empty(len(axes), dtype=np.float64)
    for idx, axis in enumerate(axes):
        parts = lines[1 + idx].split("\t")
        if len(parts) != len(axis) + 1 or parts[:len(axis)] != list(axis):
            raise Fail(EXIT_FORMAT, f"{what}_AXES", f"{what} {idx + 2}번째 줄: 축 순서가 계약과 다릅니다 (기대 {','.join(axis)}).")
        try:
            values[idx] = float.fromhex(parts[-1])
        except ValueError as error:
            raise Fail(EXIT_FORMAT, f"{what}_HEX", f"{what} {idx + 2}번째 줄: 부동소수 해석 실패") from error
    return values


def read_forecast(pkg, manifest):
    axes = [(m, c, str(b), str(k)) for m in MODELS for c in CONDS for b in range(N_BLOCKS) for k in range(N_KEYS)]
    values = _parse_hex_table(read_lines(member_path(pkg, manifest, "forecast.hex.tsv")),
                              "model\tcond\tblock\tkey\tvalue_hex", axes, "FORECAST")
    tensor = torch.from_numpy(values).to(DEV).reshape(len(MODELS), len(CONDS), N_BLOCKS, N_KEYS)
    if not bool(torch.isfinite(tensor).all()):
        raise Fail(EXIT_FORMAT, "FORECAST_FINITE", "예측에 유한하지 않은 값이 있습니다.")
    if not bool(((tensor >= 0) & (tensor <= 1)).all()):
        raise Fail(EXIT_FORMAT, "FORECAST_RANGE", "예측이 [0,1] 확률 범위를 벗어났습니다.")
    return tensor


def read_aux(pkg, manifest):
    """forecast_aux.hex.tsv -> dict(p0 [2,B,K], perm_cplus [2,B,K], b0 float)."""
    axes = [(s, m, str(b), str(k)) for s in ("p0", "perm_cplus") for m in MODELS for b in range(N_BLOCKS) for k in range(N_KEYS)]
    axes.append(("b0", "-", "-", "-"))
    values = _parse_hex_table(read_lines(member_path(pkg, manifest, "forecast_aux.hex.tsv")),
                              "series\tmodel\tblock\tkey\tvalue_hex", axes, "AUX")
    per = len(MODELS) * N_BLOCKS * N_KEYS
    shape = (len(MODELS), N_BLOCKS, N_KEYS)
    return {"p0": torch.from_numpy(values[:per]).to(DEV).reshape(shape),
            "perm_cplus": torch.from_numpy(values[per:2 * per]).to(DEV).reshape(shape), "b0": float(values[2 * per])}


def read_ranks(pkg, manifest, methods):
    """h5_ranks.tsv -> (order int64 [Mth,B,192], scores float64 [Mth,B,192] by position), fully validated."""
    lines = read_lines(member_path(pkg, manifest, "h5_ranks.tsv"))
    expected = len(methods) * N_BLOCKS * N_KEYS
    if not lines or lines[0] != "method\tblock\tposition\tkey_id\tscore_hex" or len(lines) != expected + 1:
        raise Fail(EXIT_FORMAT, "RANKS_SHAPE", f"h5_ranks.tsv: 머리글/행수 오류 (기대 {expected + 1}줄, 실제 {len(lines)}줄)")
    order = np.empty(expected, dtype=np.int64)
    score = np.empty(expected, dtype=np.float64)
    idx = 0
    for method in methods:
        for block in range(N_BLOCKS):
            for position in range(N_KEYS):
                parts = lines[1 + idx].split("\t")
                if len(parts) != 5 or parts[:3] != [method, str(block), str(position)]:
                    raise Fail(EXIT_FORMAT, "RANKS_AXES", f"h5_ranks.tsv {idx + 2}번째 줄: 축 순서 오류")
                try:
                    order[idx] = int(parts[3])
                    score[idx] = float.fromhex(parts[4])
                except ValueError as error:
                    raise Fail(EXIT_FORMAT, "RANKS_VALUE", f"h5_ranks.tsv {idx + 2}번째 줄: 값 해석 실패") from error
                idx += 1
    order_t = torch.from_numpy(order).to(DEV).reshape(len(methods), N_BLOCKS, N_KEYS)
    score_t = torch.from_numpy(score).to(DEV).reshape(len(methods), N_BLOCKS, N_KEYS)
    expected_ids = torch.arange(N_KEYS, device=DEV).expand_as(order_t)
    if not bool((torch.sort(order_t, dim=-1).values == expected_ids).all()):
        raise Fail(EXIT_FORMAT, "RANK_PERMUTATION", "h5_ranks.tsv: 전체 192키 순열이 아닌 (방법, 블록)이 있습니다 (누락/중복).")
    if not bool(torch.isfinite(score_t).all()):
        raise Fail(EXIT_FORMAT, "RANK_SCORE", "h5_ranks.tsv: 점수가 유한하지 않습니다.")
    by_key = torch.zeros_like(score_t)
    by_key.scatter_(2, order_t, score_t)
    reference = torch.sort(-by_key, dim=-1, stable=True).indices   # descending score, ties by ascending key ID
    if not bool(torch.equal(reference, order_t)):
        raise Fail(EXIT_FORMAT, "RANK_TIE_RULE", "h5_ranks.tsv: 순위가 '점수 내림차순, 동점은 키 ID 오름차순' 규칙과 다릅니다.")
    return order_t, score_t


# ---------------------------------------------------------------- primary comparison
def load_primary(pkg, manifest, active, info):
    primary = load_json(member_path(pkg, manifest, "primary_results.json"), EXIT_PRIMARY, "PRIMARY_UNREADABLE")
    if not isinstance(primary, dict) or primary.get("schema") != PRIMARY_SCHEMA:
        raise Fail(EXIT_PRIMARY, "PRIMARY_SCHEMA", f"primary_results.json 스키마가 {PRIMARY_SCHEMA}이 아닙니다.")
    if primary.get("active") != active:
        raise Fail(EXIT_PRIMARY, "PRIMARY_ACTIVE", "primary_results.json의 활성 가설이 패키지와 다릅니다.")
    for h in HYPOTHESES:
        if active[h]:
            if primary.get("n", {}).get(h) != {v: info[v]["prefix"][h] for v in VIEWS}:
                raise Fail(EXIT_PRIMARY, "PRIMARY_N", f"primary_results.json의 {h} 접두 길이가 views.json과 다릅니다.")
            if not isinstance(primary.get(h.lower()), dict):
                raise Fail(EXIT_PRIMARY, f"PRIMARY_{h}_MISSING", f"primary_results.json에 {h.lower()} 판정이 없습니다.")
    return primary


def compare_counts(primary, digests):
    problems = []
    for (h, view), digest in sorted(digests.items()):
        recorded = primary.get("counts_sha256", {}).get(h, {}).get(view)
        if recorded != digest:
            problems.append(f"{h}/{view}: 키별 계수 지문 불일치 (재집계 {digest[:16]}… / 주계산 {str(recorded)[:16]}…)")
    return problems


def compare_h4(primary, formatted, result):
    problems = []
    h4 = primary["h4"]
    F, cells, NK, NC = result["F"], result["cells"], result["NK"], result["NC"]
    md = result["margin"]
    for mi, model in enumerate(MODELS):
        for vi, view in enumerate(VIEWS):
            mine = formatted[model][view]
            theirs = h4.get("cells", {}).get(model, {}).get(view)
            where = f"H4 {model}/{view}"
            if not isinstance(theirs, dict):
                problems.append(f"{where}: 주계산 결과가 없습니다")
                continue
            n = result["n_views"][vi]
            checks = [("delta", result["S_tot"][mi, vi], (n * cells) << (2 * F), 1),
                      ("mse_B", result["UB_tot"][mi, vi], (n * n * cells) << (2 * F), 1),
                      ("mse_Cplus", result["UC_tot"][mi, vi], (n * n * cells) << (2 * F), 1),
                      ("distance_to_margin", result["D"][mi, vi], (md[1] * n * cells) << (2 * F), 1)]
            for field, digits, den, _ in checks:
                if field in theirs:
                    p, q = parse_fraction(theirs[field], f"{where} {field}")
                    if not cross_equal(digits, den, p, q):
                        problems.append(f"{where}: {field} 불일치 (재집계 {mine[field][:70]} / 주계산 {str(theirs[field])[:70]})")
                elif field == "delta":
                    problems.append(f"{where}: delta가 주계산 결과에 없습니다")
            if theirs.get("greater_than_margin") != mine["greater_than_margin"]:
                problems.append(f"{where}: 마진 초과 판정 불일치 (재집계 {mine['greater_than_margin']} / 주계산 {theirs.get('greater_than_margin')})")
            blocks = h4.get("block_delta", {}).get(model, {}).get(view)
            if blocks is not None:
                if not isinstance(blocks, list) or len(blocks) != result["NB"]:
                    problems.append(f"{where}: 블록별 Δ 목록 형식 오류")
                else:
                    for b, text in enumerate(blocks):
                        p, q = parse_fraction(text, f"{where} block {b}")
                        if not cross_equal(result["S_blk"][mi, vi, b], (n * NK) << (2 * F), p, q):
                            problems.append(f"{where}: 블록 {b} Δ 불일치")
                            break
            for field, key in (("block_mse_B", "UB_blk"), ("block_mse_Cplus", "UC_blk")):
                blocks = h4.get(field, {}).get(model, {}).get(view)
                if blocks is not None:
                    if not isinstance(blocks, list) or len(blocks) != result["NB"]:
                        problems.append(f"{where}: {field} 목록 형식 오류")
                        continue
                    for b, text in enumerate(blocks):
                        p, q = parse_fraction(text, f"{where} {field} {b}")
                        if not cross_equal(result[key][mi, vi, b], (n * n * NK) << (2 * F), p, q):
                            problems.append(f"{where}: {field}[{b}] 불일치")
                            break
    mine_met = all(formatted[m][v]["greater_than_margin"] for m in MODELS for v in VIEWS)
    if h4.get("met") != mine_met:
        problems.append(f"H4: 충족 판정 불일치 (재집계 {mine_met} / 주계산 {h4.get('met')})")
    return problems


def compare_h5(primary, core, aux):
    problems = []
    h5 = primary["h5"]
    n_views = core["n_views"]
    net = core["net"].T.cpu().tolist()                  # [B][V]
    if h5.get("net_scaled") != net:
        problems.append("H5: 32×2 순초과(net_scaled) 표 불일치")
    if h5.get("classes") != core["cls"].T.cpu().tolist():
        problems.append("H5: 32×2 등급표 불일치")
    if h5.get("block_class") != core["block_class"].cpu().tolist():
        problems.append("H5: 블록 분류(양/음/기타) 불일치")
    for key, mine in (("positive_blocks", core["positive"]), ("negative_blocks", core["negative"]), ("other_blocks", core["other"])):
        if h5.get(key) != mine:
            problems.append(f"H5: {key} 불일치 (재집계 {mine} / 주계산 {h5.get(key)})")
    if h5.get("crosstab") != core["crosstab"].cpu().tolist():
        problems.append("H5: 3×3 교차표 불일치")
    if h5.get("met") != core["met"]:
        problems.append(f"H5: 충족 판정 불일치 (재집계 {core['met']} / 주계산 {h5.get('met')})")
    if "D" in h5:
        theirs = h5["D"]
        if not isinstance(theirs, list) or len(theirs) != N_BLOCKS:
            problems.append("H5: D 표 형식 오류")
        else:
            bad = False
            for b in range(N_BLOCKS):
                for v in range(2):
                    p, q = parse_fraction(theirs[b][v], f"H5 D[{b}][{v}]")
                    lhs = torch.tensor(net[b][v], dtype=torch.int64, device=DEV) * q            # D = net/(20000*n)
                    rhs = torch.tensor(p, dtype=torch.int64, device=DEV) * (H5_MARGIN_DEN * n_views[v])
                    bad = bad or not bool(lhs == rhs)
            if bad:
                problems.append("H5: D 분수 표 불일치")
    if aux is not None and isinstance(h5.get("aux"), dict):
        for key, mine in aux.items():
            if key in h5["aux"] and h5["aux"][key] != mine:
                problems.append(f"H5 보조값 {key} 불일치")
    return problems


# ------------------------------------------------------------------- calibration replay
def _read_array(pkg, manifest, meta, name):
    item = meta["arrays"][name]
    path = member_path(pkg, manifest, item["file"])
    dtype = np.dtype(item["dtype"])
    array = np.fromfile(path, dtype=dtype)
    shape = tuple(item["shape"])
    if array.size != int(np.prod(shape)):
        raise Fail(EXIT_FORMAT, "CAL_SHAPE", f"calibration 배열 {name}의 크기가 선언 {shape}와 다릅니다.")
    return torch.from_numpy(array.reshape(shape).astype(dtype.newbyteorder("="), copy=False)).to(DEV)


def predict_ordered(columns, weights):
    """q = ((x0*w0 + x1*w1) + x2*w2) + x3*w3, float64, separate operations in exactly this order."""
    total = columns[0] * weights[0]
    for i in range(1, len(columns)):
        total = total + columns[i] * weights[i]
    return total


def ieee_div(a, b):
    """Correctly rounded float64 division on the GPU.

    ``tensor / python_scalar`` is executed by PyTorch as a multiplication by the reciprocal (1 ulp off in ~30% of
    the cases); dividing by a tensor uses the true IEEE division kernel.
    """
    return a / torch.as_tensor(b, dtype=a.dtype, device=a.device)


def kkt_check(X, y, omega2, w, rel_tol=1e-9, *, quadratic=None):
    """Independent optimality check of simplex weights (no enumeration of supports).

    X [P,F,192,p] design per problem, y [F,192] targets, omega2 [F] fold weights, w [P,p].
    J(w) = sum_f omega2_f ||X_f w - y_f||^2 ; minimiser over {w>=0, sum w = 1}  <=>  KKT conditions.
    """
    G = torch.einsum("f,pfkc,pfkd->pcd", omega2, X, X)
    c = torch.einsum("f,pfkc,fk->pc", omega2, X, y)
    if quadratic is not None:
        gram, rhs = quadratic
        G, c = G + gram, c + rhs
    Gw = torch.einsum("pcd,pd->pc", G, w)
    r = Gw - c
    scale = torch.maximum(c.abs().max(dim=-1).values, Gw.abs().max(dim=-1).values).clamp(min=1e-300)
    support = w > 1e-12
    mu = (r * support).sum(dim=-1) / support.sum(dim=-1).clamp(min=1)
    stationarity = ((r - mu[:, None]).abs() * support).max(dim=-1).values / scale
    gap = torch.where(~support, r - mu[:, None], torch.full_like(r, float("inf"))).min(dim=-1).values / scale
    minimizer = ((stationarity <= rel_tol) & (gap >= -rel_tol) & ((w.sum(dim=-1) - 1).abs() <= 1e-12)
                 & (w >= 0).all(dim=-1))
    lam_max = torch.linalg.eigvalsh(G).max(dim=-1).values
    big = (lam_max * 1e6).clamp(min=1e-300)
    mask2 = support[:, :, None] & support[:, None, :]
    GS = torch.where(mask2, G, torch.zeros_like(G)) + torch.diag_embed(
        torch.where(support, torch.zeros_like(w), big[:, None].expand_as(w)))
    smallest = torch.linalg.eigvalsh(GS)[:, 0]
    full_rank = smallest > 1e-12 * lam_max
    strict = gap > rel_tol
    return dict(G=G, stationarity=stationarity, gap=gap, minimizer=minimizer, support=support, full_rank=full_rank,
                strict=strict, unique=minimizer & full_rank & strict, smallest=smallest, lam_max=lam_max)


def min_norm_certificate(G, support, w, rel=1e-12, tol=1e-8):
    """KKT certificate of minimum norm for a rank-deficient (tied) problem with strict complementarity.

    The flat directions are the null space Z of G restricted to the support, intersected with 1'd = 0.  The point
    is the minimum-norm minimiser iff w_S is orthogonal to that space: Z'w_S is parallel to u = Z'1.
    """
    idx = support.nonzero().flatten()
    if idx.numel() == 0:
        return False
    GS = G[idx][:, idx]
    values, vectors = torch.linalg.eigh(GS)
    Z = vectors[:, values <= rel * G.abs().max().clamp(min=1e-300)]
    if Z.shape[1] == 0:
        return True
    ws = w[idx]
    a = Z.T @ ws
    u = Z.T @ torch.ones_like(ws)
    uu = (u * u).sum()
    residual = a if float(uu) <= 1e-24 else a - (u * a).sum() / uu * u
    return bool(residual.abs().max() <= tol * ws.abs().max().clamp(min=1e-300))


def replay_calibration(pkg, manifest, forecast, aux, progress):
    if "calibration.json" not in manifest["members"]:
        raise Fail(EXIT_CALIBRATION, "CAL_NOT_PROVIDED", "패키지에 교정 입력(calibration.json)이 없어 H4 교정 재생을 할 수 없습니다.")
    meta = load_json(os.path.join(pkg, "calibration.json"), EXIT_CALIBRATION, "CAL_META")
    counts = _read_array(pkg, manifest, meta, "fold_counts").to(torch.int64)           # [5,192]
    sizes = _read_array(pkg, manifest, meta, "fold_sizes").to(torch.int64)             # [5]
    fold_cols = _read_array(pkg, manifest, meta, "fold_columns")                       # [5,3,192] e,g,t (training folds)
    fold_targets = _read_array(pkg, manifest, meta, "fold_targets")                    # [5,192]
    final_cols = _read_array(pkg, manifest, meta, "final_columns")                     # [3,192]
    weights = _read_array(pkg, manifest, meta, "weights")                              # [2 model, 2 cond, 32, 4]
    weights_perm = _read_array(pkg, manifest, meta, "weights_perm")                    # [2,32,4]
    report = {"t_recomputed": False, "t_note": "t needs the continuous projections of the calibration images"}
    N = int(sizes.sum())
    # e, g and the held-out targets are functions of the integer counts: recompute them bit for bit
    total = counts.sum(dim=0)
    n_train = (N - sizes).to(torch.float64)
    train = total[None, :] - counts
    e_f = ieee_div(train.to(torch.float64), n_train[:, None])
    g_f = ieee_div((train.sum(dim=1, keepdim=True) - train).to(torch.float64), (191.0 * n_train)[:, None])
    y_f = ieee_div(counts.to(torch.float64), sizes.to(torch.float64)[:, None])
    e_all = ieee_div(total.to(torch.float64), float(N))
    g_all = ieee_div((total.sum() - total).to(torch.float64), 191.0 * N)
    if not (torch.equal(e_f, fold_cols[:, 0]) and torch.equal(g_f, fold_cols[:, 1]) and torch.equal(y_f, fold_targets)
            and torch.equal(e_all, final_cols[0]) and torch.equal(g_all, final_cols[1])):
        raise Fail(EXIT_CALIBRATION, "CAL_COLUMNS", "교정 입력 열(관측률 e, 타 키 평균 g, 보류 폴드 목표 y)이 정수 계수에서 재계산한 값과 비트 단위로 다릅니다.")
    report["binary_columns_recomputed"] = True
    # replay the stored forecasts bit for bit
    p0 = aux["p0"]
    t_final = final_cols[2]
    t_shift = torch.roll(t_final, shifts=1, dims=-1)       # t_shift[k] = t[(k-1) mod 192]
    if bool((weights[:, 0, :, 3] != 0).any()):
        raise Fail(EXIT_CALIBRATION, "CAL_B_WEIGHT_T", "B 조건의 t 가중치가 0이 아닙니다.")
    mismatches = []
    for mi in range(2):
        for b in range(N_BLOCKS):
            qB = predict_ordered([p0[mi, b], final_cols[0], final_cols[1]], [weights[mi, 0, b, k] for k in range(3)])
            qC = predict_ordered([p0[mi, b], final_cols[0], final_cols[1], t_final], [weights[mi, 1, b, k] for k in range(4)])
            qP = predict_ordered([p0[mi, b], final_cols[0], final_cols[1], t_shift], [weights_perm[mi, b, k] for k in range(4)])
            for tag, mine, stored in (("B", qB, forecast[mi, 0, b]), ("Cplus", qC, forecast[mi, 1, b]),
                                      ("치환 C+", qP, aux["perm_cplus"][mi, b])):
                if not torch.equal(mine, stored):
                    mismatches.append(f"{tag} {MODELS[mi]} 블록 {b}")
    if mismatches:
        raise Fail(EXIT_CALIBRATION, "CAL_FORECAST_BITS", f"봉인 예측이 교정 열·가중치 재생값과 비트 단위로 다릅니다: "
                                                          f"{', '.join(mismatches[:6])}{' …' if len(mismatches) > 6 else ''} (총 {len(mismatches)}건)")
    report["forecast_bitwise_equal"] = True
    # optimality of the weights for the fold objective  sum_f n_f/(N*192) ||X_f w - y_f||^2
    omega2 = sizes.to(torch.float64) / (float(N) * N_KEYS)
    penalty = meta.get("author_variance_penalty")
    if penalty != manifest.get("protocol", {}).get("author_variance_penalty"):
        raise Fail(EXIT_CALIBRATION, "CAL_POLICY", "재현 매니페스트와 교정 자료의 작성자 분산 벌점이 다릅니다.")
    if penalty is not None:
        lam, alpha = penalty["lambda"], penalty["alpha"]
        image_counts = _read_array(pkg, manifest, meta, "author_image_counts")
        author_counts = _read_array(pkg, manifest, meta, "author_event_counts")
        if (not np.isfinite(lam) or lam <= 0 or alpha != 0.001 or image_counts.ndim != 1
                or author_counts.shape != (len(image_counts), N_KEYS) or image_counts.dtype != torch.int64
                or author_counts.dtype != torch.int64 or not bool(((image_counts > 0) & (image_counts <= 10)).all())
                or int(image_counts.sum()) != N or not bool(((author_counts >= 0) & (author_counts <= image_counts[:, None])).all())
                or not torch.equal(author_counts.sum(0), total)):
            raise Fail(EXIT_CALIBRATION, "CAL_AUTHOR_COUNTS", "작성자별 사진 수와 오탐 건수가 봉인 교정 계수와 일치하지 않습니다.")
        residual = -(2.0 / N_KEYS) * (author_counts.double() - image_counts[:, None] * e_all)
        baseline = forecast[:, 0].reshape(2 * N_BLOCKS, N_KEYS)
        penalty_target = baseline @ residual.T
        penalty_scale = lam / (N * alpha ** 2)
        report["author_variance_penalty"] = penalty

    def design(extra):
        shape = (2, N_BLOCKS, N_FOLDS, N_KEYS)
        base = [p0[:, :, None, :].expand(shape), fold_cols[:, 0][None, None].expand(shape),
                fold_cols[:, 1][None, None].expand(shape)]
        if extra is not None:
            base.append(extra[None, None].expand(shape))
        return torch.stack(base, dim=-1).reshape(2 * N_BLOCKS, N_FOLDS, N_KEYS, len(base))

    summary = {}
    for cond, extra, w_all in (("B", None, weights[:, 0, :, :3]), ("Cplus", fold_cols[:, 2], weights[:, 1]),
                               ("perm", torch.roll(fold_cols[:, 2], shifts=1, dims=-1), weights_perm)):
        X = design(extra)
        w = w_all.reshape(2 * N_BLOCKS, -1)
        quadratic = None
        if penalty is not None and cond != "B":
            tail = t_final if cond == "Cplus" else t_shift
            columns = torch.stack((p0, e_all.expand_as(p0), g_all.expand_as(p0), tail.expand_as(p0)), dim=-1)
            design_rows = torch.einsum("gk,pki->pgi", residual, columns.reshape(2 * N_BLOCKS, N_KEYS, 4))
            quadratic = (penalty_scale * torch.einsum("pgi,pgj->pij", design_rows, design_rows),
                         penalty_scale * torch.einsum("pgi,pg->pi", design_rows, penalty_target))
        result = kkt_check(X, fold_targets, omega2, w, quadratic=quadratic)
        ok = result["minimizer"].clone()
        ties = result["minimizer"] & ~result["unique"]
        certified = 0
        for i in ties.nonzero().flatten().tolist():
            if result["strict"][i] and min_norm_certificate(result["G"][i], result["support"][i], w[i]):
                certified += 1
            else:
                ok[i] = False
        summary[cond] = {"problems": int(ok.numel()), "optimal": int(ok.sum()), "unique": int(result["unique"].sum()),
                         "ties_certified_min_norm": certified, "ties": int(ties.sum()),
                         "max_stationarity": float(result["stationarity"].max()),
                         "min_complementarity_gap": float(result["gap"][torch.isfinite(result["gap"])].min())
                         if bool(torch.isfinite(result["gap"]).any()) else None,
                         "min_support_eigenvalue_ratio": float((result["smallest"] / result["lam_max"]).min())}
        if not bool(ok.all()):
            bad = (~ok).nonzero().flatten().tolist()
            names = [f"{MODELS[i // N_BLOCKS]} 블록 {i % N_BLOCKS}" for i in bad[:4]]
            raise Fail(EXIT_CALIBRATION, "CAL_KKT",
                       f"{cond}: 가중치가 폴드 목적함수의 단체 제약 (최소 노름) 최적해가 아닙니다 ({', '.join(names)}"
                       f"{' …' if len(bad) > 4 else ''}; 정류 잔차 {float(result['stationarity'][bad[0]]):.3e}, "
                       f"상보성 {float(result['gap'][bad[0]]):.3e}, 총 {len(bad)}건).")
    report["optimality"] = summary
    progress.step("H4 교정 재생: 열·예측 비트 일치, KKT 확인 (" + ", ".join(f"{k} {v['optimal']}/{v['problems']}" for k, v in summary.items()) + ")")
    return report


# --------------------------------------------------------------------------- main run
def run(args):
    pkg = os.path.abspath(args.package or os.path.dirname(os.path.abspath(__file__)))
    progress = Progress(7 + (1 if args.replay_calibration else 0))
    started = time.time()
    init_gpu()
    print(f"[ECHO] 시작 {kst_stamp(started)} KST | 패키지 {pkg} | {gpu_text()} | 모든 수치 계산은 GPU", flush=True)
    progress.line("준비")
    manifest = verify_manifest(pkg, progress)
    read_keys(pkg, manifest)
    active, info = read_views(pkg, manifest)
    progress.step("키·블록·명부 ID/행 순서/길이/작성자 분리 검증")
    counts, digests = count_events(info, active, progress)
    primary = load_primary(pkg, manifest, active, info)
    problems = {EXIT_COUNTS: compare_counts(primary, digests), EXIT_H4: [], EXIT_H5: []}
    report = {"schema": "paper9-h4h5-recount-report-v1", "package": pkg, "started_kst": kst_stamp(started),
              "gpu": torch.cuda.get_device_name(0), "active": active,
              "counts_sha256": {f"{h}/{v}": d for (h, v), d in sorted(digests.items())}}
    forecast = None
    if active["H4"]:
        forecast = read_forecast(pkg, manifest)
        c4 = torch.stack([counts[("H4", v)] for v in VIEWS])
        n4 = [info[v]["prefix"]["H4"] for v in VIEWS]
        result = with_oom_retry(lambda: h4_exact(forecast[:, 0], forecast[:, 1], c4, n4))
        formatted = h4_format(result)
        if not (result["ident_tot"] and result["ident_blk"]):
            raise Fail(EXIT_ERROR, "H4_IDENTITY", "내부 자체검사 실패: 인수분해식과 제곱합식의 정확한 항등식 U_B-U_C=n*S가 성립하지 않습니다.")
        met = all(formatted[m][v]["greater_than_margin"] for m in MODELS for v in VIEWS)
        for m in MODELS:
            for v in VIEWS:
                e = formatted[m][v]
                print(f"[H4] {m:8s} {v} n={e['n']} Δ={e['delta_float']:.6e} (마진 1.000000e-08) → "
                      f"{'> 마진' if e['greater_than_margin'] else '≤ 마진'}", flush=True)
        print(f"[H4] 네 값 모두 마진 초과: {met} | 자체검사(제곱합식 = 인수분해식, 정확 일치): True", flush=True)
        problems[EXIT_H4] = compare_h4(primary, formatted, result)
        report["h4"] = {"met": met, "F_bits": result["F"], "cells": formatted, "identity_check": True}
        progress.step(f"H4 정확 유리수 재계산 (F={result['F']}비트 고정소수, 16비트 limb {result['NC']}개)")
    else:
        progress.step("H4 비활성 - 건너뜀")
    if active["H5"]:
        methods = tuple(manifest.get("h5_methods", H5_METHODS[:2]))
        if methods[:2] != H5_METHODS[:2] or not set(methods) <= set(H5_METHODS):
            raise Fail(EXIT_FORMAT, "H5_METHODS", "매니페스트의 h5_methods가 candidate, G240[, G160] 순서가 아닙니다.")
        order, _ = read_ranks(pkg, manifest, methods)
        tops = order[:2, :, :20]
        c5 = torch.stack([counts[("H5", v)] for v in VIEWS])
        n5 = [info[v]["prefix"]["H5"] for v in VIEWS]
        core = h5_core(c5, n5, tops)
        aux5 = h5_aux(core, c5, n5, tops, order[2, :, :20] if "G160" in methods else None)
        problems[EXIT_H5] = compare_h5(primary, core, aux5)
        print(f"[H5] 양 {core['positive']} · 음 {core['negative']} · 기타 {core['other']} | 충족: {core['met']} | "
              f"3×3 교차표 {core['crosstab'].cpu().tolist()}", flush=True)
        report["h5"] = {"met": core["met"], "positive_blocks": core["positive"], "negative_blocks": core["negative"],
                        "other_blocks": core["other"], "net_scaled": core["net"].T.cpu().tolist(),
                        "classes": core["cls"].T.cpu().tolist(), "block_class": core["block_class"].cpu().tolist(),
                        "crosstab": core["crosstab"].cpu().tolist(), "aux": aux5}
        progress.step("H5 정수 재집계: 32×2 순초과·등급·교차표")
    else:
        progress.step("H5 비활성 - 건너뜀")
    code = next((c for c in (EXIT_COUNTS, EXIT_H4, EXIT_H5) if problems[c]), EXIT_OK)
    report["differences"] = {str(k): v for k, v in problems.items() if v}
    progress.step("주계산 결과(primary_results.json)와 비교: " + ("전부 일치" if code == EXIT_OK else "불일치 있음"))
    calibration_error = None
    if args.replay_calibration:
        try:
            if not active["H4"]:
                raise Fail(EXIT_CALIBRATION, "CAL_H4_INACTIVE", "H4가 비활성이라 교정 재생을 할 수 없습니다.")
            report["calibration_replay"] = replay_calibration(pkg, manifest, forecast, read_aux(pkg, manifest), progress)
        except Fail as error:
            calibration_error = error
            report["calibration_replay"] = {"failed": error.tag, "message": error.message}
    finished = time.time()
    final_code = code or (calibration_error.code if calibration_error else EXIT_OK)
    report.update(finished_kst=kst_stamp(finished), elapsed_seconds=round(finished - started, 3), exit_code=final_code,
                  verdict="IDENTICAL" if final_code == EXIT_OK else "DIFFERENT")
    try:
        tmp = os.path.join(pkg, f".{REPORT_NAME}.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        os.replace(tmp, os.path.join(pkg, REPORT_NAME))
    except OSError as error:
        print(f"[ECHO] 보고서를 저장하지 못했습니다(읽기 전용 폴더?): {error}", flush=True)
    progress.step("보고서 저장")
    for tag, rows in problems.items():
        for row in rows:
            print(f"[DIFF {tag}] {row}", flush=True)
    if calibration_error:
        print(f"[FAIL {calibration_error.tag}] {calibration_error.message}", flush=True)
    print(f"[ECHO] 완료 {kst_stamp(finished)} KST | 총 소요 {hms(finished - started)} | 결과 "
          f"{'IDENTICAL' if final_code == EXIT_OK else 'DIFFERENT'} (종료 코드 {final_code}) | {gpu_text()}", flush=True)
    return final_code


# ----------------------------------------------------------------------------- selftest
def _pack_row(keys):
    row = [0] * ROW_BYTES
    for j in keys:
        row[j // 8] |= 1 << (j % 8)
    return row


def selftest():
    """Built-in boundary vectors of specs/h4_h5/수치계산과_독립판정.md §4 (all computed on the GPU)."""
    init_gpu()
    results = []

    def check(name, condition):
        results.append((name, bool(condition)))
        print(f"[SELFTEST] {'PASS' if condition else 'FAIL'} {name}", flush=True)

    def f64(x):
        return torch.tensor(x, dtype=torch.float64, device=DEV)

    def cell(result, m=0, v=0):
        return h4_format(result)[model_name(result, m)][view_name(result, v)]

    # H4 toy: y=0, qB=1/1024, qC=0 in every cell -> delta = 1/1,048,576
    qB = torch.full((2, 4, 6), 1 / 1024, dtype=torch.float64, device=DEV)
    qC = torch.zeros_like(qB)
    zero = torch.zeros((1, 6), dtype=torch.int64, device=DEV)
    r = h4_exact(qB, qC, zero, [1000])
    check("H4 toy: delta = 1/1048576 in both groups, met", cell(r)["delta"] == "1/1048576" and cell(r, 1)["delta"] == "1/1048576"
          and bool((digit_sign(r["D"]) > 0).all()))
    qB2, qC2 = qB.clone(), qC.clone()
    qB2[1], qC2[1] = qC[1], qB[1]
    r2 = h4_exact(qB2, qC2, zero, [1000])
    check("H4 toy: swapping B and C in one group -> that group is not met", bool(digit_sign(r2["D"])[1, 0] < 0)
          and bool(digit_sign(r2["D"])[0, 0] > 0))
    # exact rational boundary 1/10^8: n=5^8, c=195312, qB-qC=2^-8, qB+qC=1
    n = 390625
    qb = torch.full((1, 2, 3), 0.5 + 2.0 ** -9, dtype=torch.float64, device=DEV)
    qc = torch.full((1, 2, 3), 0.5 - 2.0 ** -9, dtype=torch.float64, device=DEV)
    cnt = torch.full((1, 3), 195312, dtype=torch.int64, device=DEV)
    rb = h4_exact(qb, qc, cnt, [n])
    check("H4 exact rational boundary delta == 1/100000000 is NOT met (strict inequality)",
          cell(rb)["delta"] == "1/100000000" and not cell(rb)["greater_than_margin"])
    up = qb.clone()
    up[0, 0, 0] = torch.nextafter(up[0, 0, 0], torch.tensor(2.0, dtype=torch.float64, device=DEV))
    check("H4 one ulp above the boundary is met", cell(h4_exact(up, qc, cnt, [n]))["greater_than_margin"])
    down = qb.clone()
    down[0, 0, 0] = torch.nextafter(down[0, 0, 0], torch.tensor(0.0, dtype=torch.float64, device=DEV))
    check("H4 one ulp below the boundary is not met", not cell(h4_exact(down, qc, cnt, [n]))["greater_than_margin"])
    # cell-wise mean: 1/1048576, whereas averaging predictions first gives 0
    qB3, qC3 = f64([[[0.0], [1 / 512]]]), f64([[[1 / 1024], [1 / 1024]]])
    c3 = torch.tensor([[1]], dtype=torch.int64, device=DEV)
    first_avg = h4_exact(qB3.mean(dim=1, keepdim=True), qC3.mean(dim=1, keepdim=True), c3, [1024])
    check("H4 one key, two blocks: delta = 1/1048576 (averaging predictions first would give 0)",
          cell(h4_exact(qB3, qC3, c3, [1024]))["delta"] == "1/1048576" and cell(first_avg)["delta"] == "0/1")
    check("H4 exact identity U_B-U_C = n*S (squares form == factored form)", r["ident_tot"] and r["ident_blk"]
          and rb["ident_tot"] and rb["ident_blk"])
    # H5, n=25,000: candidate-only c=51, G240-only c=25, shared keys cancel
    n5 = 25_000
    counts = torch.full((2, N_KEYS), 25, dtype=torch.int64, device=DEV)
    counts[:, 100] = 51
    counts[:, 101] = 25
    counts[:, 102] = 50
    fill = list(range(19))

    def single(cand, ref):
        core = h5_core(counts, [n5, n5], torch.tensor([[fill + [cand]], [fill + [ref]]], dtype=torch.int64, device=DEV))
        return int(core["net"][0, 0]), int(core["cls"][0, 0])

    check("H5 n=25000: c=51 vs c=25 -> +26000 scaled (+26 events) = positive", single(100, 101) == (26_000, 1))
    check("H5 n=25000: c=50 vs c=25 -> +25000 scaled (+25 events) is the boundary, not positive", single(102, 101) == (25_000, 0))
    check("H5 swapping the exclusive keys -> -26 events = negative", single(101, 100) == (-26_000, -1))

    def pattern(positive, negative):
        cand, ref = [], []
        for b in range(N_BLOCKS):
            a, c = (100, 101) if b in positive else (101, 100) if b in negative else (101, 101)
            cand.append(fill + [a])
            ref.append(fill + [c])
        return torch.tensor([cand, ref], dtype=torch.int64, device=DEV)

    core = h5_core(counts, [n5, n5], pattern(range(4), range(4, 8)))
    check("H5 4 positive + 4 negative + 24 other blocks -> met", (core["positive"], core["negative"], core["other"], core["met"]) == (4, 4, 24, True))
    counts_v2 = counts.clone()
    counts_v2[1, 100] = 50
    core = h5_core(counts_v2, [n5, n5], pattern(range(4), range(4, 8)))
    check("H5 V2 only +25 events -> blocks are not positive in both rosters -> not met", not core["met"] and core["positive"] == 0)
    core = h5_core(counts, [n5, n5], pattern(range(3), range(4, 8)))
    check("H5 three positive blocks -> not met", core["positive"] == 3 and not core["met"])
    row = torch.tensor([_pack_row([0, 7, 8, 191])], dtype=torch.uint8, device=DEV)
    ones = unpack_gpu(row)[0].nonzero().flatten().tolist()
    check("event bytes 0x81,0x01,...,0x80 <-> keys 0,7,8,191", int(row[0, 0]) == 0x81 and int(row[0, 1]) == 0x01
          and int(row[0, 23]) == 0x80 and ones == [0, 7, 8, 191])
    # tiny/denormal magnitudes stay exact (limb width adapts)
    tiny = torch.tensor([[[5e-324, 2.0 ** -1000]]], dtype=torch.float64, device=DEV)
    rt = h4_exact(tiny, torch.zeros_like(tiny), torch.zeros((1, 2), dtype=torch.int64, device=DEV), [1])
    check("H4 exact arithmetic for denormal/very small values (identity holds)", rt["ident_tot"] and rt["ident_blk"])
    bad = [name for name, ok in results if not ok]
    print(f"[SELFTEST] {len(results) - len(bad)}/{len(results)} 통과", flush=True)
    return EXIT_OK if not bad else EXIT_SELFTEST


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="PAPER9 H4/H5 independent GPU recount")
    parser.add_argument("--package", help="package folder (default: the folder of this script)")
    parser.add_argument("--replay-calibration", action="store_true", help="also replay the H4 calibration inputs")
    parser.add_argument("--selftest", action="store_true", help="run the built-in boundary vectors only")
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        return EXIT_USAGE if error.code else 0
    try:
        return selftest() if args.selftest else run(args)
    except Fail as error:
        print(f"[FAIL {error.tag}] {error.message}", flush=True)
        print(f"[ECHO] {kst_clock()} KST | 실패 (종료 코드 {error.code})", flush=True)
        return error.code
    except KeyboardInterrupt:
        print("[FAIL INTERRUPTED] 사용자 중단", flush=True)
        return EXIT_ERROR
    except BaseException as error:  # pragma: no cover - last resort with a structured message
        if is_oom(error):
            print("[FAIL GPU_OOM] GPU 메모리가 부족합니다. 다른 GPU 프로그램을 종료한 뒤 다시 실행하십시오.", flush=True)
            return EXIT_OOM
        print(f"[FAIL INTERNAL] {type(error).__name__}: {error}", flush=True)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
